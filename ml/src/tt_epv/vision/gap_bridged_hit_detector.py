"""
Gap-Bridged Kinematic Hit-Proposal Detector (Zero-Label Unlabeled Video Slicing)
================================================================================
Closes Reviewer #2's #1 remaining critique ("oracle stroke timestamps") using pure
first-principles 2D ball kinematics on `OpenTTGames` `ball_data` tracks (120 fps):

  1. Splits raw 2D ball coordinates into monotonic-flight tracklets (breaking at
     occlusion gaps OR in-track horizontal velocity sign reversals).
  2. In-Play Hit Proposals (Bridging Body-Occlusion Gaps up to 60 frames = 0.50 s):
     When tracklet `k` ends with horizontal velocity `v_1` and tracklet `k+1` starts
     with opposite-sign velocity `v_2` (`v_1 * v_2 < 0`), solves for the unobserved
     ball-racket contact frame via exact linear trajectory intersection:
         t_hit = clip(((x_2 - x_1) + v_1 * t_1 - v_2 * t_2) / (v_1 - v_2), t_1, t_2)
     Player side follows deterministically from direction reversal (`v_1 < 0 -> v_2 > 0`
     => left player; `v_1 > 0 -> v_2 < 0` => right player).
  3. Rally-Opening Serve Proposals:
     After an inter-rally gap (`> 120` frames = `1.0 s`), the first steady flight
     tracklet triggers a rally-start hit at `t_start - serve_lead_frames`, with side
     from outgoing flight direction (`v_start > 0 => left`, `v_start < 0 => right`).

Strict train/test protocol:
  - Hyperparameters (`serve_lead_frames`, `v_min`, `max_gap`) calibrated strictly on
    `train/game_1..5` (1,134 strokes).
  - Evaluated ONCE on the 7 unseen test videos (`test_1..7`, 323 strokes).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _fit_slope(t: np.ndarray, x: np.ndarray) -> float:
    """Robust horizontal velocity (px/frame) over a short tracklet endpoint."""
    if len(t) < 2 or t[-1] == t[0]:
        return 0.0
    dt = t - t[0]
    if len(t) == 2:
        return float((x[1] - x[0]) / max(dt[1], 1.0))
    # Least-squares slope dx/dt
    dm = dt - dt.mean()
    denom = float(np.dot(dm, dm))
    if denom < 1e-6:
        return 0.0
    return float(np.dot(dm, x - x.mean()) / denom)


def _split_monotonic_tracklets(
    track: dict[int, tuple[float, float]],
    gap_split: int = 8,
    min_len: int = 3,
    smooth_w: int = 5,
    rev_vmin: float = 2.0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Splits a 2D ball track into monotonic-x flight tracklets by breaking at:
      (a) temporal tracking gaps > `gap_split` frames, AND
      (b) continuous in-track horizontal velocity reversals (local x extrema).
    """
    if len(track) < min_len:
        return []
    frames = np.array(sorted(track.keys()), dtype=np.int64)
    xs = np.array([track[int(f)][0] for f in frames], dtype=np.float64)

    # First break by raw frame gaps
    raw_segs: list[tuple[np.ndarray, np.ndarray]] = []
    s = 0
    for i in range(1, len(frames)):
        if frames[i] - frames[i - 1] > gap_split:
            if i - s >= min_len:
                raw_segs.append((frames[s:i], xs[s:i]))
            s = i
    if len(frames) - s >= min_len:
        raw_segs.append((frames[s:], xs[s:]))

    # Second, recursively split any continuous segment that contains an internal v_x reversal
    tracklets: list[tuple[np.ndarray, np.ndarray]] = []
    for sf, sx in raw_segs:
        if len(sf) < 2 * smooth_w + 1:
            tracklets.append((sf, sx))
            continue
        k = np.ones(smooth_w) / smooth_w
        sm_x = np.convolve(np.pad(sx, smooth_w // 2, mode="edge"), k, mode="valid")
        vx = np.diff(sm_x) / np.maximum(np.diff(sf), 1)
        w = 4
        split_pts = [0]
        last_sp = 0
        for i in range(w, len(vx) - w):
            if i - last_sp < 12:
                continue
            v_pre = float(np.mean(vx[i - w : i]))
            v_post = float(np.mean(vx[i : i + w]))
            if (v_pre < -rev_vmin and v_post > rev_vmin) or (v_pre > rev_vmin and v_post < -rev_vmin):
                # Snap to exact local extremum in raw sx within +/-3 samples
                lo = max(last_sp + 2, i - 3)
                hi = min(len(sx) - 2, i + 4)
                if v_pre < 0:
                    idx_ext = lo + int(np.argmin(sx[lo:hi]))
                else:
                    idx_ext = lo + int(np.argmax(sx[lo:hi]))
                split_pts.append(idx_ext)
                last_sp = idx_ext
        split_pts.append(len(sf))
        for a, b in zip(split_pts[:-1], split_pts[1:]):
            if b - a >= min_len:
                tracklets.append((sf[a:b], sx[a:b]))
    return tracklets


def detect_gap_bridged_hits(
    track: dict[int, tuple[float, float]],
    max_occlusion_gap: int = 65,
    rally_gap: int = 120,
    v_min: float = 2.5,
    v_serve_min: float = 4.0,
    serve_lead_frames: int = 10,
    nms_frames: int = 20,
    fps: float = 120.0,
    min_dx: float = 20.0,
    rev_vmin: float = 2.0,
    gap_split: int = 8,
) -> list[dict[str, Any]]:
    """
    Pure zero-label gap-bridged hit-proposal detector (FPS-invariant).
    Defaults are calibrated for 120 fps; when `fps != 120.0` (e.g. 60 fps smartphone video),
    frame thresholds scale by `fps / 120.0` and per-frame velocity thresholds scale by `120.0 / fps`.
    Returns a sorted list of dicts: `{"frame": int, "side": "left"|"right", "kind": "in_play"|"serve"}`.
    """
    scale = float(fps) / 120.0
    s_gap_split = max(2, int(round(gap_split * scale)))
    s_max_occ = max(4, int(round(max_occlusion_gap * scale)))
    s_rally_gap = max(10, int(round(rally_gap * scale)))
    s_lead = max(1, int(round(serve_lead_frames * scale)))
    s_nms = max(3, int(round(nms_frames * scale)))
    s_vmin = float(v_min) / max(scale, 1e-4)
    s_vserve = float(v_serve_min) / max(scale, 1e-4)
    s_rev_vmin = float(rev_vmin) / max(scale, 1e-4)
    s_min_len = 3 if scale >= 0.4 else 2

    tracklets = _split_monotonic_tracklets(
        track,
        gap_split=s_gap_split,
        min_len=s_min_len,
        smooth_w=5 if scale >= 0.75 else 3,
        rev_vmin=s_rev_vmin,
    )
    if not tracklets:
        return []

    # Filter out stationary noise blips (ball lying on floor or spurious background blobs)
    flights: list[dict[str, Any]] = []
    for tf, tx in tracklets:
        n = len(tf)
        k_end = min(max(3, int(round(8 * scale))), n)
        v_start = _fit_slope(tf[:k_end].astype(np.float64), tx[:k_end])
        v_end = _fit_slope(tf[-k_end:].astype(np.float64), tx[-k_end:])
        dx_tot = abs(float(tx[-1] - tx[0]))
        if max(abs(v_start), abs(v_end)) < s_vmin or dx_tot < min_dx:
            continue
        flights.append(
            {
                "t0": int(tf[0]),
                "t1": int(tf[-1]),
                "x0": float(tx[0]),
                "x1": float(tx[-1]),
                "v_start": v_start,
                "v_end": v_end,
                "len": n,
            }
        )

    if not flights:
        return []

    proposals: list[dict[str, Any]] = []
    min_serve_len = 4 if scale >= 0.75 else 3

    # 1. Rally-opening Serve proposals (first steady flight after long silence)
    for i, fl in enumerate(flights):
        prev_gap = fl["t0"] - flights[i - 1]["t1"] if i > 0 else 999999
        if prev_gap >= s_rally_gap and abs(fl["v_start"]) >= s_vserve and fl["len"] >= min_serve_len:
            side = "left" if fl["v_start"] > 0 else "right"
            f_est = max(0, fl["t0"] - s_lead)
            proposals.append({"frame": int(f_est), "side": side, "kind": "serve"})

    # 2. In-play gap-bridged reversal proposals between consecutive flights
    for i in range(len(flights) - 1):
        a, b = flights[i], flights[i + 1]
        gap = b["t0"] - a["t1"]
        if gap > s_max_occ or gap < -2:
            continue
        v1, v2 = a["v_end"], b["v_start"]
        if v1 * v2 >= 0:
            continue
        if abs(v1) < s_vmin or abs(v2) < s_vmin:
            continue
        # Kinematic linear intersection of incoming & outgoing trajectories across the gap
        t_int = ((b["x0"] - a["x1"]) + v1 * a["t1"] - v2 * b["t0"]) / (v1 - v2)
        t_hit = int(round(float(np.clip(t_int, a["t1"] - 1, b["t0"] + 1))))
        side = "left" if (v1 < 0 and v2 > 0) else "right"
        proposals.append({"frame": t_hit, "side": side, "kind": "in_play"})

    # 3. NMS deduplication (prefer in_play over serve if colliding within s_nms)
    proposals.sort(key=lambda d: (d["frame"], 0 if d["kind"] == "in_play" else 1))
    dedup: list[dict[str, Any]] = []
    for p in proposals:
        if not dedup or (p["frame"] - dedup[-1]["frame"] >= s_nms):
            dedup.append(p)
    return dedup


def detect_gap_bridged_hits_metric(
    track_px: dict[int, tuple[float, float]],
    H_px_to_m: np.ndarray,
    fps: float = 60.0,
    audio_env: np.ndarray | None = None,
    require_table_corridor: bool = True,
) -> list[dict[str, Any]]:
    """
    Camera-angle-invariant wrapper: projects pixel ball coordinates `(bx, by)` through
    the 4-corner OpenCV homography `H_px_to_m` into canonical ITTF table-length meters
    (`x_m in [-1.37, +1.37]`, `y_m in [-0.7625, +0.7625]`), scaled to centimeter units
    (`x_cm = x_m * 100.0`) so both 40-deg rear-corner and 90-deg side-view videos work
    with identical kinematics.

    Includes two real-gym physics guards:
      1. `require_table_corridor`: a valid ball flight must span >= 45 cm horizontally
         AND pass through the central table corridor (`|x_m| <= 0.85 m`), eliminating
         arm/shoe/body jitter behind the endline.
      2. Optional `audio_env`: when 48 kHz high-pass impact peaks are available, snaps
         contact estimates within +/- 5 frames to the sharpest local acoustic spike.
    """
    if not track_px:
        return []
    import cv2

    frames = sorted(track_px.keys())
    pts = np.array([[[float(track_px[f][0]), float(track_px[f][1])]] for f in frames], dtype=np.float32)
    mapped = cv2.perspectiveTransform(pts, np.asarray(H_px_to_m, dtype=np.float32))[:, 0, :]

    # Convert meters to "cm" (table length = 274 cm) and keep points inside +/- 2.6m court
    metric_track: dict[int, tuple[float, float]] = {}
    for f, (xm, ym) in zip(frames, mapped):
        if -2.8 <= xm <= 2.8 and -1.8 <= ym <= 1.8:
            metric_track[int(f)] = (float(xm * 100.0), float(ym * 100.0))

    if not metric_track:
        return []

    scale = float(fps) / 120.0
    s_gap_split = max(2, int(round(10 * scale)))
    s_max_occ = max(6, int(round(85 * scale)))
    s_rally_gap = max(15, int(round(150 * scale)))
    s_lead = max(1, int(round(12 * scale)))
    s_nms = max(6, int(round(28 * scale)))
    s_vmin = 2.0 / max(scale, 1e-4)       # >= 2.4 m/s horizontal ball flight
    s_vserve = 2.4 / max(scale, 1e-4)
    s_rev_vmin = 1.6 / max(scale, 1e-4)
    s_min_len = 3 if scale >= 0.4 else 2

    tracklets = _split_monotonic_tracklets(
        metric_track,
        gap_split=s_gap_split,
        min_len=s_min_len,
        smooth_w=5 if scale >= 0.75 else 3,
        rev_vmin=s_rev_vmin,
    )
    if not tracklets:
        return []

    flights: list[dict[str, Any]] = []
    for tf, tx in tracklets:
        n = len(tf)
        k_end = min(max(3, int(round(8 * scale))), n)
        v_start = _fit_slope(tf[:k_end].astype(np.float64), tx[:k_end])
        v_end = _fit_slope(tf[-k_end:].astype(np.float64), tx[-k_end:])
        dx_tot = abs(float(tx[-1] - tx[0]))
        if max(abs(v_start), abs(v_end)) < s_vmin or dx_tot < 45.0:
            continue
        # Real cross-table physics guard: trajectory must enter the central table corridor
        # (arms/shoes oscillating behind the endline at |x_cm| > 110 never cross the net!)
        if require_table_corridor:
            min_abs_x = float(np.min(np.abs(tx)))
            crosses_net = (float(np.min(tx)) < 25.0) and (float(np.max(tx)) > -25.0)
            if min_abs_x > 85.0 or (not crosses_net and dx_tot < 90.0):
                continue
        flights.append(
            {
                "t0": int(tf[0]),
                "t1": int(tf[-1]),
                "x0": float(tx[0]),
                "x1": float(tx[-1]),
                "v_start": v_start,
                "v_end": v_end,
                "len": n,
            }
        )

    if not flights:
        return []

    proposals: list[dict[str, Any]] = []
    min_serve_len = 4 if scale >= 0.75 else 3

    for i, fl in enumerate(flights):
        prev_gap = fl["t0"] - flights[i - 1]["t1"] if i > 0 else 999999
        if prev_gap >= s_rally_gap and abs(fl["v_start"]) >= s_vserve and fl["len"] >= min_serve_len:
            side = "left" if fl["v_start"] > 0 else "right"
            f_est = max(0, fl["t0"] - s_lead)
            proposals.append({"frame": int(f_est), "side": side, "kind": "serve"})

    for i in range(len(flights) - 1):
        a, b = flights[i], flights[i + 1]
        gap = b["t0"] - a["t1"]
        if gap > s_max_occ or gap < -2:
            continue
        v1, v2 = a["v_end"], b["v_start"]
        if v1 * v2 >= 0:
            continue
        if abs(v1) < s_vmin or abs(v2) < s_vmin:
            continue
        t_int = ((b["x0"] - a["x1"]) + v1 * a["t1"] - v2 * b["t0"]) / (v1 - v2)
        t_hit = int(round(float(np.clip(t_int, a["t1"] - 1, b["t0"] + 1))))
        side = "left" if (v1 < 0 and v2 > 0) else "right"
        proposals.append({"frame": t_hit, "side": side, "kind": "in_play"})

    # Snap contact frame to sharpest local high-pass acoustic impact peak (+/- 5 frames @60fps)
    if audio_env is not None and len(audio_env) > 0:
        snap_r = max(3, int(round(0.09 * fps)))
        for p in proposals:
            f0 = int(p["frame"])
            lo = max(0, f0 - snap_r)
            hi = min(len(audio_env), f0 + snap_r + 1)
            if hi > lo:
                seg = audio_env[lo:hi]
                peak_idx = int(np.argmax(seg))
                if float(seg[peak_idx]) >= 0.85:
                    p["frame"] = lo + peak_idx

    proposals.sort(key=lambda d: (d["frame"], 0 if d["kind"] == "in_play" else 1))
    dedup: list[dict[str, Any]] = []
    for p in proposals:
        if not dedup or (p["frame"] - dedup[-1]["frame"] >= s_nms):
            dedup.append(p)
    return dedup


def group_hits_into_rallies(
    hits: list[dict[str, Any]],
    fps: float = 60.0,
    rally_break_s: float = 1.8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Groups sorted hit proposals into discrete rallies and attaches a transparent,
    coach-overridable winner heuristic (`suggested_winner_side`).
    Returns `(annotated_hits, rallies)`.
    """
    if not hits:
        return [], []
    ordered = sorted(hits, key=lambda h: int(h["frame"]))
    break_frames = max(10, int(round(rally_break_s * fps)))

    rallies_raw: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    for h in ordered:
        if cur and (int(h["frame"]) - int(cur[-1]["frame"]) > break_frames or (h.get("kind") == "serve" and len(cur) >= 2)):
            rallies_raw.append(cur)
            cur = []
        cur.append(dict(h))
    if cur:
        rallies_raw.append(cur)

    annotated: list[dict[str, Any]] = []
    rallies: list[dict[str, Any]] = []
    for r_idx, rhits in enumerate(rallies_raw, start=1):
        serve_side = str(rhits[0].get("side", "left"))
        last_side = str(rhits[-1].get("side", serve_side))
        # Heuristic: in table tennis, if a rally ends immediately after a shot with no return,
        # either the last hitter hit a clean winner OR committed an unforced error.
        # Default conservatively to the last hitter winning on >=2-shot rallies and mark as heuristic for 1-tap review.
        suggested_winner = last_side if len(rhits) >= 2 else ("right" if serve_side == "left" else "left")
        r_start = int(rhits[0]["frame"])
        r_end = int(rhits[-1]["frame"])

        for s_idx, h in enumerate(rhits, start=1):
            h["rally_id"] = r_idx
            h["shot_in_rally"] = s_idx
            h["rally_len"] = len(rhits)
            h["suggested_winner_side"] = suggested_winner
            h["timestamp_s"] = round(int(h["frame"]) / max(fps, 1.0), 2)
            annotated.append(h)

        rallies.append(
            {
                "rally_id": r_idx,
                "start_frame": r_start,
                "end_frame": r_end,
                "start_s": round(r_start / max(fps, 1.0), 2),
                "end_s": round(r_end / max(fps, 1.0), 2),
                "n_strokes": len(rhits),
                "serve_side": serve_side,
                "last_hitter_side": last_side,
                "suggested_winner_side": suggested_winner,
                "outcome_confidence": "heuristic",
            }
        )
    return annotated, rallies


def evaluate_proposals_on_split(
    recs: list[dict[str, Any]],
    tols: tuple[int, ...] = (5, 10, 15, 20),
    **detector_kwargs: Any,
) -> dict[str, Any]:
    from tt_epv.vision.step3e_whole_rally_context import _load_video_ball_track

    by_vid: dict[str, list[dict[str, Any]]] = {}
    for r in recs:
        by_vid.setdefault(r["video_id"], []).append(r)

    # Pre-run detector once per video
    props_by_vid = {vid: detect_gap_bridged_hits(_load_video_ball_track(vid), **detector_kwargs) for vid in sorted(by_vid)}

    out: dict[str, Any] = {}
    for tol in tols:
        tp_all = fp_all = fn_all = 0
        tp_inplay = fn_inplay = 0
        tp_serve = fn_serve = 0
        side_ok = 0
        errs: list[int] = []
        signed_errs_serve: list[int] = []
        signed_errs_inplay: list[int] = []

        for vid, vrecs in sorted(by_vid.items()):
            props = props_by_vid[vid]
            gt = sorted(
                [(int(r["frame"]), "right" if r["player_side"] == "xright" else r["player_side"], r["technique"]) for r in vrecs],
                key=lambda t: t[0],
            )
            used: set[int] = set()
            for gf, gside, gtech in gt:
                best_j, best_err = -1, 999999
                for j, p in enumerate(props):
                    if j in used:
                        continue
                    err = abs(p["frame"] - gf)
                    if err <= tol and err < best_err:
                        best_err = err
                        best_j = j
                if best_j >= 0:
                    used.add(best_j)
                    tp_all += 1
                    errs.append(best_err)
                    se = props[best_j]["frame"] - gf
                    if props[best_j]["side"] == gside:
                        side_ok += 1
                    if gtech == "serve":
                        tp_serve += 1
                        signed_errs_serve.append(se)
                    else:
                        tp_inplay += 1
                        signed_errs_inplay.append(se)
                else:
                    fn_all += 1
                    if gtech == "serve":
                        fn_serve += 1
                    else:
                        fn_inplay += 1
            fp_all += len(props) - len(used)

        prec = tp_all / max(tp_all + fp_all, 1)
        rec = tp_all / max(tp_all + fn_all, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        out[f"tol_pm{tol}_frames"] = {
            "precision_pct": round(prec * 100.0, 2),
            "recall_all_pct": round(rec * 100.0, 2),
            "f1_all_pct": round(f1 * 100.0, 2),
            "recall_in_play_pct": round(tp_inplay / max(tp_inplay + fn_inplay, 1) * 100.0, 2),
            "recall_serve_pct": round(tp_serve / max(tp_serve + fn_serve, 1) * 100.0, 2),
            "side_attribution_acc_pct": round(side_ok / max(tp_all, 1) * 100.0, 2),
            "median_abs_frame_err": round(float(np.median(errs)), 2) if errs else None,
            "median_signed_err_serve": round(float(np.median(signed_errs_serve)), 2) if signed_errs_serve else None,
            "median_signed_err_inplay": round(float(np.median(signed_errs_inplay)), 2) if signed_errs_inplay else None,
            "tp": tp_all,
            "fp": fp_all,
            "fn": fn_all,
        }
    return out


def main() -> None:
    from tt_epv.vision.distill_videomae_to_mobile import ARTIFACTS_DIR, MANIFEST_PATH
    from tt_epv.vision.step3e_whole_rally_context import _load_video_ball_track

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    train_recs = [r for r in manifest if r["official_split"] == "train"]
    test_recs = [r for r in manifest if r["official_split"] == "test"]

    # 1. Calibrate `serve_lead_frames` and `max_occlusion_gap` STRICTLY on train/game_1..5
    print("Calibrating gap-bridged detector strictly on train/game_1..5 (N=1,134)...")
    best_f1, best_cfg = -1.0, {}
    for lead in (4, 8, 12, 16, 20):
        for mgap in (45, 65, 85):
            for vmin in (2.0, 3.0, 4.0):
                res = evaluate_proposals_on_split(
                    train_recs, tols=(15,), serve_lead_frames=lead, max_occlusion_gap=mgap, v_min=vmin
                )
                f1 = res["tol_pm15_frames"]["f1_all_pct"]
                if f1 > best_f1:
                    best_f1 = f1
                    best_cfg = {"serve_lead_frames": lead, "max_occlusion_gap": mgap, "v_min": vmin}

    print(f"Best train-calibrated config (F1@±15f = {best_f1:.2f}%): {best_cfg}")
    train_eval = evaluate_proposals_on_split(train_recs, tols=(5, 10, 15, 20), **best_cfg)

    # 2. Evaluate ONCE on the 7 unseen test videos (test_1..7, N=323) — both full & tracked-ball subset
    test_eval = evaluate_proposals_on_split(test_recs, tols=(5, 10, 15, 20), **best_cfg)
    tracked_test_recs = []
    for vid in sorted({r["video_id"] for r in test_recs}):
        tr_frames = sorted(_load_video_ball_track(vid).keys())
        for r in test_recs:
            if r["video_id"] == vid and any(abs(f - int(r["frame"])) <= 30 for f in tr_frames):
                tracked_test_recs.append(r)
    test_eval_tracked = evaluate_proposals_on_split(tracked_test_recs, tols=(5, 10, 15), **best_cfg)

    summary = {
        "train_calibrated_config": best_cfg,
        "train_eval_1134": train_eval,
        "unseen_test_eval_all_323": test_eval,
        "unseen_test_eval_ball_tracked_subset": {"n_strokes": len(tracked_test_recs), **test_eval_tracked},
    }
    out_p = ARTIFACTS_DIR / "gap_bridged_hit_detector_results.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== GAP-BRIDGED UNLABELED HIT-PROPOSAL RESULTS (UNSEEN test_1..7) ===")
    print(f"All test strokes (N={len(test_recs)}) @±15f:", json.dumps(test_eval["tol_pm15_frames"], indent=2))
    print(f"Ball-tracked test subset (N={len(tracked_test_recs)}/323) @±15f:", json.dumps(test_eval_tracked["tol_pm15_frames"], indent=2))


if __name__ == "__main__":
    main()
