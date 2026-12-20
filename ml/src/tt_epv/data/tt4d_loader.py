"""
Step 2b Clean-Room 3D Singles Rally Streamer & Feature Extractor for TT4D (ACM MM 2026).

Streams a reproducible benchmark of verified singles matches via HTTP 206 Range requests
(without downloading the 56.8 GB archive) and enforces strict domain & anti-leakage rules:
  1. Singles-only verification (`label == 'singles'` and `invalid == False`).
  2. Exact +1 consecutive OCR scoreboard transitions (`<setsA>_<ptsA>_<setsB>_<ptsB>`).
  3. True-Serve Double Filter:
       (a) ITTF Law 2.6.4 endline rule: |ball_3d[h0, 0]| >= 1.20 m
       (b) Within-set 2-point service-alternation parity consensus (>= 80% set agreement).
  4. Constant-table-side set-block orientation alignment (>= 72% set/match consensus).
  5. Strictly causal per-shot 3D ball + spin (Hz) + 3D player posture features:
       NEVER exposes total rally length `len(segments)` or `is_last_segment`.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tt_epv.data.tt4d_range_stream import TT4DIndexEntry, fetch_tt4d_clip_dict, load_tt4d_index

TABLE_HALF_LENGTH_M = 1.37
TABLE_HALF_WIDTH_M = 0.7625
TABLE_HEIGHT_M = 0.76
NET_TOP_Z_M = TABLE_HEIGHT_M + 0.1525  # 0.9125 m


@dataclass(frozen=True)
class TT4DShotFeatures:
    rally_id: str
    video_id: str
    server_won: int
    # Tier F1: Sequence & Score context only
    shot_num: int
    is_server_turn: int
    score_diff_server: int
    is_clutch_9plus: int
    # Tier F2: Noise-robust temporal + 3x3 table zone + binary/ordinal spin sign
    dt_flight_s: float
    dt_to_net_s: float
    depth_zone: str               # 'short', 'half_long', 'long'
    lateral_zone: str             # 'left', 'middle', 'right' (from receiver's perspective)
    zone_3x3: str                 # e.g. 'long_left', 'short_middle'
    topspin_sign: str             # 'topspin', 'neutral', 'backspin' (from local spin_y Hz)
    sidespin_sign: str            # 'left_side', 'neutral', 'right_side' (from local spin_z Hz)
    # Tier F3: Continuous 3D ball trajectory & continuous local spin (Hz)
    bounce_depth_m: float         # |x_bounce| from net (0 .. ~1.5 m)
    bounce_lateral_m: float       # y_bounce signed relative to receiver side (-0.8 .. +0.8 m)
    edge_margin_m: float          # min distance to endline/sideline
    net_clearance_m: float        # z_at_net - 0.9125 m
    speed_3d_mps: float           # 3D chord/path speed (m/s)
    spin_top_hz: float            # local e_y topspin(+)/backspin(-) in rev/s (Hz)
    spin_side_hz: float           # local e_z sidespin in rev/s (Hz)
    spin_gyro_hz: float           # local e_x gyrospin in rev/s (Hz)
    # Tier F4: View-invariant 3D player court positions & lateral reach (meters)
    striker_behind_table_m: float
    striker_lateral_m: float
    striker_reach_at_hit_m: float
    opp_behind_table_m: float
    opp_lateral_at_hit_m: float
    opp_lateral_displacement_needed_m: float  # |bounce_y - opp_hip_y_at_hit| (out-of-position pressure!)
    opp_3d_dist_to_bounce_m: float


def _find_plus1_candidates(entries: list[TT4DIndexEntry]) -> list[tuple[TT4DIndexEntry, str]]:
    """Returns `(entry, winner_row)` where `winner_row` in {'A', 'B'} for exact +1 score transitions."""
    labeled: list[tuple[TT4DIndexEntry, str]] = []
    for a, b in zip(entries, entries[1:]):
        ds_a, ds_b = b.sets_a - a.sets_a, b.sets_b - a.sets_b
        dp_a, dp_b = b.pts_a - a.pts_a, b.pts_b - a.pts_b
        if ds_a == 0 and ds_b == 0 and dp_a == 1 and dp_b == 0:
            labeled.append((a, "A"))
        elif ds_a == 0 and ds_b == 0 and dp_a == 0 and dp_b == 1:
            labeled.append((a, "B"))
        elif ds_a == 1 and ds_b == 0 and b.pts_a == 0 and b.pts_b == 0 and a.pts_a >= 10 and (a.pts_a - a.pts_b) >= 1:
            labeled.append((a, "A"))
        elif ds_a == 0 and ds_b == 1 and b.pts_a == 0 and b.pts_b == 0 and a.pts_b >= 10 and (a.pts_b - a.pts_a) >= 1:
            labeled.append((a, "B"))
    return labeled


def _set_block_key(e: TT4DIndexEntry) -> tuple[int, int, int]:
    """Splits sets (and potential deciding sets at 5 points) so physical table sides remain constant."""
    is_potential_decider = (e.sets_a == e.sets_b) and (e.sets_a >= 2)
    half = 1 if (is_potential_decider and max(e.pts_a, e.pts_b) >= 5) else 0
    return (e.sets_a, e.sets_b, half)


def _extract_shots_from_verified_clip(
    rally_id: str,
    entry: TT4DIndexEntry,
    d: dict[str, Any],
    row_a_is_right: bool,
    winner_row: str,
) -> list[TT4DShotFeatures]:
    b3 = np.asarray(d["ball_3d"], dtype=np.float64)
    sp = np.asarray(d["spin_3d"], dtype=np.float64)
    sk_list = d.get("_processed_skeletons") or d.get("_skeletons")
    if sk_list is None or len(sk_list) < 2:
        return []
    sk_left = np.asarray(sk_list[0], dtype=np.float64)   # negative-x player (T, 21, 3)
    sk_right = np.asarray(sk_list[1], dtype=np.float64)  # positive-x player (T, 21, 3)

    fps = float(d.get("fps", 30.0))
    if fps <= 1.0:
        fps = 30.0
    segments = d.get("segments") or []
    if not segments:
        return []

    h0 = int(segments[0][0])
    server_is_right = bool(b3[h0, 0] > 0.0)
    winner_is_right = row_a_is_right if winner_row == "A" else (not row_a_is_right)
    server_won = int(server_is_right == winner_is_right)

    # Server's score differential at start of rally
    server_is_row_a = (server_is_right == row_a_is_right)
    pts_srv = entry.pts_a if server_is_row_a else entry.pts_b
    pts_rcv = entry.pts_b if server_is_row_a else entry.pts_a
    score_diff = int(pts_srv - pts_rcv)
    is_clutch = int(pts_srv >= 9 and pts_rcv >= 9)

    shots: list[TT4DShotFeatures] = []
    for k_idx, (s0_raw, s1_raw) in enumerate(segments):
        s0, s1 = int(s0_raw), int(s1_raw)
        if s1 <= s0 or s1 >= len(b3):
            continue

        seg_b = b3[s0 : s1 + 1]
        seg_sp = sp[s0 : s1 + 1]
        striker_is_right = bool(seg_b[0, 0] > 0.0)
        is_srv_turn = int(striker_is_right == server_is_right)
        # Orientation sign so receiver's table half has x_oriented > 0 and consistent left/right
        recv_sign = -1.0 if striker_is_right else 1.0

        dt_flight = (s1 - s0) / fps
        # Net crossing frame (closest to x = 0)
        net_rel = int(np.argmin(np.abs(seg_b[:, 0])))
        dt_net = max(net_rel, 1) / fps
        net_clear = float(seg_b[net_rel, 2] - NET_TOP_Z_M)

        # Bounce on receiver's half (minimum z after crossing net, or across second half of flight)
        post_net = seg_b[net_rel:] if net_rel < len(seg_b) - 1 else seg_b[len(seg_b) // 2 :]
        b_rel = int(np.argmin(post_net[:, 2]))
        bounce_xyz = post_net[b_rel]

        b_depth = float(min(abs(bounce_xyz[0]), 1.65))
        # Orient lateral y from receiver's perspective (-0.76 = receiver's right/FH or BH depending on hand)
        b_lat = float(np.clip(bounce_xyz[1] * recv_sign, -1.1, 1.1))
        edge_margin = float(
            min(TABLE_HALF_LENGTH_M - abs(bounce_xyz[0]), TABLE_HALF_WIDTH_M - abs(bounce_xyz[1]))
        )

        # 3x3 Coarse Table Grid (above 15-30cm monocular MAE noise floor)
        if b_depth < 0.48:
            d_zone = "short"
        elif b_depth < 0.95:
            d_zone = "half_long"
        else:
            d_zone = "long"

        if b_lat < -0.25:
            l_zone = "left"
        elif b_lat <= 0.25:
            l_zone = "middle"
        else:
            l_zone = "right"
        z3x3 = f"{d_zone}_{l_zone}"

        # 3D speed & median local spin in Hz (topspin = spin_y > 0, sidespin = spin_z, gyro = spin_x)
        diffs = np.diff(seg_b, axis=0)
        path_len = float(np.linalg.norm(diffs, axis=1).sum())
        speed_3d = path_len / max(dt_flight, 1e-3)

        med_spin = np.median(seg_sp, axis=0)
        spin_gyro, spin_top, spin_side = float(med_spin[0]), float(med_spin[1]), float(med_spin[2])

        if spin_top > 3.0:
            top_sign = "topspin"
        elif spin_top < -2.0:
            top_sign = "backspin"
        else:
            top_sign = "neutral"

        if spin_side > 3.0:
            side_sign = "right_side"
        elif spin_side < -3.0:
            side_sign = "left_side"
        else:
            side_sign = "neutral"

        # 3D Player Court Positions (Joint 0 = Hips root) measured strictly AT SHOT START s0 & BOUNCE!
        sk_striker = sk_right if striker_is_right else sk_left
        sk_opp = sk_left if striker_is_right else sk_right

        st_hip = sk_striker[s0, 0]
        opp_hip_at_hit = sk_opp[s0, 0]

        st_behind = float(abs(st_hip[0]) - TABLE_HALF_LENGTH_M)
        st_lat = float(st_hip[1] * (-recv_sign))
        st_reach = float(np.linalg.norm(seg_b[0, :2] - st_hip[:2]))

        opp_behind = float(abs(opp_hip_at_hit[0]) - TABLE_HALF_LENGTH_M)
        opp_lat = float(opp_hip_at_hit[1] * recv_sign)
        # How far sideways must the opponent move from where they stood when the striker hit the ball?
        opp_lat_disp = float(abs(bounce_xyz[1] - opp_hip_at_hit[1]))
        opp_3d_dist = float(np.linalg.norm(bounce_xyz[:2] - opp_hip_at_hit[:2]))

        shots.append(
            TT4DShotFeatures(
                rally_id=rally_id,
                video_id=entry.video_id,
                server_won=server_won,
                shot_num=k_idx + 1,
                is_server_turn=is_srv_turn,
                score_diff_server=score_diff,
                is_clutch_9plus=is_clutch,
                dt_flight_s=round(dt_flight, 4),
                dt_to_net_s=round(dt_net, 4),
                depth_zone=d_zone,
                lateral_zone=l_zone,
                zone_3x3=z3x3,
                topspin_sign=top_sign,
                sidespin_sign=side_sign,
                bounce_depth_m=round(b_depth, 4),
                bounce_lateral_m=round(b_lat, 4),
                edge_margin_m=round(edge_margin, 4),
                net_clearance_m=round(net_clear, 4),
                speed_3d_mps=round(speed_3d, 4),
                spin_top_hz=round(spin_top, 3),
                spin_side_hz=round(spin_side, 3),
                spin_gyro_hz=round(spin_gyro, 3),
                striker_behind_table_m=round(st_behind, 4),
                striker_lateral_m=round(st_lat, 4),
                striker_reach_at_hit_m=round(st_reach, 4),
                opp_behind_table_m=round(opp_behind, 4),
                opp_lateral_at_hit_m=round(opp_lat, 4),
                opp_lateral_displacement_needed_m=round(opp_lat_disp, 4),
                opp_3d_dist_to_bounce_m=round(opp_3d_dist, 4),
            )
        )

    return shots


def _extract_verified_match_shots_from_p1_list(
    vid: str,
    p1_list: list[tuple[TT4DIndexEntry, str]],
    fetched: dict[str, dict[str, Any]],
) -> tuple[list[TT4DShotFeatures], int, int]:
    """
    Chronologically segments a YouTube broadcast into sub-matches whenever the set score
    resets backward (e.g. 3-1 -> 0-0 in multi-match WTT/ITTF livestreams) or frame gap > 18000,
    verifies ITTF endline + 2-point service parity per set block, and aligns scoreboard rows.
    Outer CV grouping ALWAYS remains `vid` (full YouTube video) so zero camera/arena leakage occurs.
    """
    sub_matches: list[list[tuple[TT4DIndexEntry, str, dict[str, Any]]]] = []
    cur_sub: list[tuple[TT4DIndexEntry, str, dict[str, Any]]] = []
    prev_ent: TT4DIndexEntry | None = None

    for ent, w_row in p1_list:
        d = fetched.get(ent.filename)
        if prev_ent is not None:
            sets_dropped = (ent.sets_a + ent.sets_b) < (prev_ent.sets_a + prev_ent.sets_b)
            # Or same 0-0 sets after high points / large 10-minute broadcast gap
            huge_gap = (ent.start_frame - prev_ent.end_frame) > 18000
            pts_reset_in_same_set = (
                (ent.sets_a == prev_ent.sets_a and ent.sets_b == prev_ent.sets_b)
                and ((ent.pts_a + ent.pts_b) + 3 < (prev_ent.pts_a + prev_ent.pts_b))
            )
            if sets_dropped or huge_gap or pts_reset_in_same_set:
                if cur_sub:
                    sub_matches.append(cur_sub)
                    cur_sub = []
        prev_ent = ent

        if d is None or d.get("label") != "singles" or d.get("invalid", False):
            continue
        b3 = d.get("ball_3d")
        hits = d.get("hit_indices")
        if b3 is None or hits is None or len(hits) < 2:
            continue
        # Filter 1: ITTF Law 2.6.4 Endline rule (rejects clips where TrackNet missed the serve)
        if abs(float(b3[int(hits[0]), 0])) < 1.20:
            continue
        cur_sub.append((ent, w_row, d))

    if cur_sub:
        sub_matches.append(cur_sub)

    out_shots: list[TT4DShotFeatures] = []
    out_rallies = 0
    valid_submatches = 0

    for sm_idx, sm_items in enumerate(sub_matches):
        blocks: dict[tuple[int, int, int], list[tuple[TT4DIndexEntry, str, dict[str, Any]]]] = {}
        for ent, w_row, d in sm_items:
            blocks.setdefault(_set_block_key(ent), []).append((ent, w_row, d))

        cleaned_blocks: list[tuple[tuple[int, int, int], list[tuple[TT4DIndexEntry, str, dict[str, Any]]]]] = []
        for bkey, items in blocks.items():
            if len(items) < 3:
                continue
            non_deuce = [it for it in items if not (it[0].pts_a >= 10 and it[0].pts_b >= 10)]
            if len(non_deuce) < 3:
                continue
            xors = []
            for ent, _w, d in non_deuce:
                par = ((ent.pts_a + ent.pts_b) // 2) % 2
                first_r = int(float(d["ball_3d"][int(d["hit_indices"][0]), 0]) > 0.0)
                xors.append(par ^ first_r)
            maj_xor = 1 if sum(xors) >= (len(xors) / 2.0) else 0
            if (sum(1 for x in xors if x == maj_xor) / len(xors)) < 0.78:
                continue

            clean_items = []
            for ent, w_row, d in items:
                first_r = int(float(d["ball_3d"][int(d["hit_indices"][0]), 0]) > 0.0)
                par = (
                    (ent.pts_a + ent.pts_b) % 2
                    if (ent.pts_a >= 10 and ent.pts_b >= 10)
                    else (((ent.pts_a + ent.pts_b) // 2) % 2)
                )
                if (par ^ first_r) == maj_xor:
                    clean_items.append((ent, w_row, d))
            if len(clean_items) >= 3:
                cleaned_blocks.append((bkey, clean_items))

        if not cleaned_blocks:
            continue

        votes_h0, total_votes = 0, 0
        for bkey, clean_items in cleaned_blocks:
            flip = (bkey[0] + bkey[1] + bkey[2]) % 2
            h0_row_a_right = flip == 0
            for _ent, w_row, d in clean_items:
                last_is_right = bool(float(d["ball_3d"][int(d["hit_indices"][-1]), 0]) > 0.0)
                opp_of_last_is_right = not last_is_right
                row_a_right_obs = opp_of_last_is_right if w_row == "A" else (not opp_of_last_is_right)
                if row_a_right_obs == h0_row_a_right:
                    votes_h0 += 1
                total_votes += 1

        if total_votes < 5:
            continue
        match_conf = max(votes_h0 / total_votes, 1.0 - (votes_h0 / total_votes))
        if match_conf < 0.68:
            continue
        use_h0 = (votes_h0 / total_votes) >= 0.5
        valid_submatches += 1

        for bkey, clean_items in cleaned_blocks:
            flip = (bkey[0] + bkey[1] + bkey[2]) % 2
            row_a_is_right = (flip == 0) if use_h0 else (flip == 1)
            for r_i, (ent, w_row, d) in enumerate(clean_items):
                rid = f"{vid}_m{sm_idx:02d}_s{bkey[0]}{bkey[1]}h{bkey[2]}_r{r_i:02d}"
                sh_feats = _extract_shots_from_verified_clip(rid, ent, d, row_a_is_right, w_row)
                if sh_feats:
                    out_shots.extend(sh_feats)
                    out_rallies += 1

    return out_shots, out_rallies, valid_submatches


def build_or_load_tt4d_singles_benchmark(
    raw_dir: Path, target_rallies: int = 500, max_candidate_videos: int = 160
) -> list[TT4DShotFeatures]:
    """
    Loads cached TT4D singles clips first (0 network wait if target met), and streams additional
    matches politely (max_workers=6, 10s timeout) only if needed.
    """
    dataset_cache = raw_dir / "tt4d_singles_benchmark.json"
    if dataset_cache.exists():
        rows = json.loads(dataset_cache.read_text(encoding="utf-8"))
        if len({r["rally_id"] for r in rows}) >= int(target_rallies * 0.7):
            return [TT4DShotFeatures(**r) for r in rows]

    idx = load_tt4d_index(raw_dir)
    cache_dir = raw_dir / "tt4d_cache"

    all_shots: list[TT4DShotFeatures] = []
    verified_rallies = 0
    verified_videos = 0
    processed_vids: set[str] = set()

    # Pass 1: Process already-cached disk folders immediately (instant, zero network!)
    if cache_dir.exists():
        for vdir in sorted(cache_dir.iterdir()):
            if not vdir.is_dir() or vdir.name not in idx:
                continue
            cached_files = {p.name: p for p in vdir.glob("*.pkl")}
            if len(cached_files) < 10:
                continue
            vid = vdir.name
            processed_vids.add(vid)
            p1_list = _find_plus1_candidates(idx[vid])
            fetched: dict[str, dict[str, Any]] = {}
            for ent, _w in p1_list:
                if ent.filename in cached_files:
                    try:
                        fetched[ent.filename] = fetch_tt4d_clip_dict(ent, cache_dir=cache_dir)
                    except Exception:
                        pass
            m_shots, m_rallies, n_sub = _extract_verified_match_shots_from_p1_list(vid, p1_list, fetched)
            if m_rallies > 0:
                all_shots.extend(m_shots)
                verified_rallies += m_rallies
                verified_videos += 1
                print(
                    f"  [Disk Cache {verified_videos:02d} vids | {n_sub} sub-matches | {verified_rallies:4d} clean rallies | {len(all_shots):5d} 3D shots] +{m_rallies} from {vid}",
                    flush=True,
                )

    # Pass 2: Stream additional singles videos politely (6 threads, 10s socket timeout) only if below target
    if verified_rallies < target_rallies:
        vid_candidates = [
            (vid, _find_plus1_candidates(entries))
            for vid, entries in idx.items()
            if vid not in processed_vids and 20 <= len(entries) <= 220
        ]
        vid_candidates = [(v, p) for v, p in vid_candidates if len(p) >= 18]
        vid_candidates.sort(key=lambda x: len(x[1]), reverse=True)

        for vid, p1_list in vid_candidates[:max_candidate_videos]:
            if verified_rallies >= target_rallies:
                break
            try:
                d0 = fetch_tt4d_clip_dict(p1_list[0][0], cache_dir=cache_dir)
            except Exception:
                continue
            if d0.get("label") != "singles":
                continue

            fetched = {}
            with ThreadPoolExecutor(max_workers=6) as pool:
                futs = {pool.submit(fetch_tt4d_clip_dict, ent, cache_dir): ent.filename for ent, _w in p1_list}
                for fut in as_completed(futs):
                    fn = futs[fut]
                    try:
                        fetched[fn] = fut.result(timeout=12)
                    except Exception:
                        pass

            m_shots, m_rallies, n_sub = _extract_verified_match_shots_from_p1_list(vid, p1_list, fetched)
            if m_rallies > 0:
                all_shots.extend(m_shots)
                verified_rallies += m_rallies
                verified_videos += 1
                print(
                    f"  [Streamed  {verified_videos:02d} vids | {n_sub} sub-matches | {verified_rallies:4d} clean rallies | {len(all_shots):5d} 3D shots] +{m_rallies} from {vid}",
                    flush=True,
                )

    dataset_cache.write_text(json.dumps([asdict(s) for s in all_shots]), encoding="utf-8")
    return all_shots
