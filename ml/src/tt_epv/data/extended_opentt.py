"""
Clean-room loader & leak-free feature extractor for Extended OpenTTGames
(moamal01/table_tennis_data, arXiv:2512.19327, CC BY-NC-SA 4.0).

Key data-hygiene & anti-leakage protections built from our Stage 1/2 byte audit:
  1. Sorts frame keys numerically (upstream JSONs store unsorted string keys).
  2. Normalizes upstream label typos (e.g. 'back_heavyn' -> 'back_heavy').
  3. Distinguishes net-crossing events ('net') from terminal net errors ('left_net'/'right_net').
  4. Prevents L2 target leakage (Kapoor & Narayanan 2023): post-contact flight/bounce
     features of shot k are ONLY populated for shots that remain LIVE IN PLAY
     (i.e. before the terminal point-ending stroke), or evaluated strictly at
     live post-bounce states.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

FPS = 120.0
ATTACK_TECHNIQUES = {"loop", "flick", "smash"}
CONTROL_DEF_TECHNIQUES = {"push", "block", "chop", "lob"}
STROKE_TECHNIQUES = {"serve"} | ATTACK_TECHNIQUES | CONTROL_DEF_TECHNIQUES
ENDING_TYPES = ("net", "out", "winner", "not_hitting_ball", "double_bounce", "miss_on_own_side")

TYPO_FIXES = {
    "back_heavyn": "back_heavy",
}


@dataclass(frozen=True)
class ShotRecord:
    shot_num: int                 # 1 = serve, 2 = receive, 3 = 3rd ball, ...
    frame: int
    player: str                   # 'left' or 'right'
    wing: str                     # 'forehand' or 'backhand'
    technique: str                # 'serve', 'push', 'flick', 'loop', 'block', 'chop', 'lob', 'smash'
    lean: str                     # 'neutral', 'back_heavy', 'front_heavy', 'left_leaning', 'right_leaning', 'unknown'
    feet: str                     # 'both_feet_planted', 'left_foot_lifted', 'right_foot_lifted', 'both_feet_lifted', 'unknown'
    dt_since_prev_hit_s: float    # Frame-accurate inter-hit pace (0.0 for serve)
    dt_off_bounce_s: float        # Early/late ball-taking timing since incoming bounce (NaN on serve)
    # In-play flight features AFTER contact (ONLY valid if this shot landed in play and rally continued!)
    landed_in_play: bool
    dt_to_net_s: float            # Time-to-net (Mlakar & Kovalchik 2020), NaN if terminal error
    net_clearance_norm: float     # Normalized height above table net line, NaN if terminal
    bounce_depth_norm: float      # 0 = at net, ~1 = endline, NaN if terminal
    depth_zone: str               # 'short', 'half_long', 'long', or 'terminal'


@dataclass(frozen=True)
class RallyRecord:
    rally_id: str
    video_id: str                 # Group key for match-level CV (never split across train/test!)
    official_split: str           # 'train' (5 videos) or 'test' (7 videos)
    server: str                   # 'left' or 'right'
    winner: str                   # 'left' or 'right'
    server_won: int               # 1 if server == winner else 0
    ending_player: str            # Who triggered the ending tag
    ending_type: str              # 'winner', 'net', 'out', etc.
    shots: tuple[ShotRecord, ...]


def _winner_from_ending(ending_player: str, ending_type: str) -> str:
    other = "right" if ending_player == "left" else "left"
    if ending_type == "winner":
        return ending_player
    # 'net', 'out', 'not_hitting_ball', 'double_bounce', 'miss_on_own_side' are losses by ending_player
    return other


def _estimate_camera_table_geometry(
    events: list[tuple[int, str]], ball_frames: dict[int, dict[str, float]]
) -> tuple[float, float, float]:
    """
    Estimates static camera table geometry (net_x_px, net_table_y_px, half_table_width_px)
    from unlabeled geometric bounce & net-crossing pixel coordinates (zero outcome labels used).
    """
    net_xs, net_ys, bounce_xs = [], [], []
    for f, lbl in events:
        xy = ball_frames.get(f) or ball_frames.get(f - 1) or ball_frames.get(f + 1)
        if not xy:
            continue
        if lbl == "net":
            net_xs.append(float(xy["x"]))
            net_ys.append(float(xy["y"]))
        elif lbl == "bounce":
            bounce_xs.append(float(xy["x"]))

    net_x = float(np.median(net_xs)) if net_xs else 960.0
    # Lower 85th percentile of image y at net approximates the top of the net/table plane (image y grows downward)
    net_y_ref = float(np.percentile(net_ys, 85)) if net_ys else 510.0
    if bounce_xs:
        dists = [abs(x - net_x) for x in bounce_xs]
        half_len = float(np.percentile(dists, 95)) if dists else 420.0
    else:
        half_len = 420.0
    return net_x, net_y_ref, max(half_len, 100.0)


import urllib.request

EXT_OPENTT_BASE = "https://raw.githubusercontent.com/moamal01/table_tennis_data/main/data/raw"


def _read_or_fetch_json(url: str, local_path: Path) -> dict[str, Any]:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    if not local_path.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "tt-epv-step2a"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            local_path.write_bytes(resp.read())
    return json.loads(local_path.read_text(encoding="utf-8"))


def load_extended_openttgames(raw_dir: Path) -> list[RallyRecord]:
    """Loads all 12 videos from cached raw_samples/ext_opentt into clean RallyRecord objects."""
    splits = [("train", f"game_{i}", f"train_{i}") for i in range(1, 6)] + [
        ("test", f"test_{i}", f"test_{i}") for i in range(1, 8)
    ]

    rallies: list[RallyRecord] = []
    for split, game_name, ball_name in splits:
        g_url = f"{EXT_OPENTT_BASE}/game_data/{split}/{game_name}.json"
        b_url = f"{EXT_OPENTT_BASE}/ball_data/{split}/{ball_name}.json"
        game_data = _read_or_fetch_json(g_url, raw_dir / "ext_opentt" / "game_data" / split / f"{game_name}.json")
        ball_data = _read_or_fetch_json(b_url, raw_dir / "ext_opentt" / "ball_data" / split / f"{ball_name}.json")

        events = sorted(((int(k), str(v).strip()) for k, v in game_data.items()), key=lambda x: x[0])
        ball_frames = {int(k): v for k, v in ball_data.items() if isinstance(v, dict) and "x" in v and "y" in v}
        net_x, net_y_ref, half_len = _estimate_camera_table_geometry(events, ball_frames)

        # Segment chronological events into candidate rallies
        cur_events: list[tuple[int, str]] = []
        raw_segments: list[tuple[list[tuple[int, str]], tuple[int, str, str]]] = []

        for f, lbl in events:
            head = lbl.split()[0]
            is_ending = False
            end_player, end_type = "", ""
            for p in ("left", "right"):
                for et in ENDING_TYPES:
                    if head == f"{p}_{et}":
                        is_ending = True
                        end_player, end_type = p, et
                        break

            is_serve = head.endswith("_serve") and ("_forehand_" in head or "_backhand_" in head)
            if is_serve and any(
                e[1].split()[0].endswith(tuple(f"_{t}" for t in STROKE_TECHNIQUES)) for e in cur_events
            ):
                # Previous segment lacked an ending; discard incomplete segment cleanly
                cur_events = []

            if is_ending:
                raw_segments.append((cur_events, (f, end_player, end_type)))
                cur_events = []
            else:
                cur_events.append((f, lbl))

        # Parse strokes & between-stroke flight physics for clean rallies starting with a serve
        for r_idx, (seg_events, (_end_f, end_player, end_type)) in enumerate(raw_segments):
            stroke_indices = []
            for idx, (f, lbl) in enumerate(seg_events):
                head = lbl.split()[0]
                if ("_forehand_" in head or "_backhand_" in head) and any(
                    head.endswith(f"_{t}") for t in STROKE_TECHNIQUES
                ):
                    stroke_indices.append(idx)

            if not stroke_indices:
                continue
            first_head = seg_events[stroke_indices[0]][1].split()[0]
            if not first_head.endswith("_serve"):
                continue

            shots: list[ShotRecord] = []
            prev_hit_f: int | None = None
            last_incoming_bounce_f: int | None = None

            for s_pos, ev_i in enumerate(stroke_indices):
                f_hit, lbl = seg_events[ev_i]
                parts = lbl.split()
                head = parts[0]
                h_tokens = head.split("_")
                player, wing, tech = h_tokens[0], h_tokens[1], "_".join(h_tokens[2:])
                lean = TYPO_FIXES.get(parts[1], parts[1]) if len(parts) > 1 else "unknown"
                feet = TYPO_FIXES.get(parts[2], parts[2]) if len(parts) > 2 else "unknown"

                dt_prev = (f_hit - prev_hit_f) / FPS if prev_hit_f is not None else 0.0
                dt_off_b = (
                    (f_hit - last_incoming_bounce_f) / FPS
                    if (s_pos > 0 and last_incoming_bounce_f is not None and f_hit >= last_incoming_bounce_f)
                    else float("nan")
                )

                # Inspect events strictly between THIS stroke and the NEXT stroke (if a next stroke exists!)
                is_non_terminal = s_pos < (len(stroke_indices) - 1)
                next_ev_i = stroke_indices[s_pos + 1] if is_non_terminal else len(seg_events)
                inter_events = seg_events[ev_i + 1 : next_ev_i]

                net_f = None
                net_xy = None
                opp_bounce_f = None
                opp_bounce_xy = None

                for sub_f, sub_lbl in inter_events:
                    xy = ball_frames.get(sub_f) or ball_frames.get(sub_f - 1) or ball_frames.get(sub_f + 1)
                    if sub_lbl == "net" and net_f is None:
                        net_f = sub_f
                        net_xy = xy
                    elif sub_lbl == "bounce":
                        # On serve, 1st bounce is server's side (before net), 2nd bounce is opponent's side (after net)
                        if net_f is not None or s_pos > 0:
                            opp_bounce_f = sub_f
                            opp_bounce_xy = xy

                # ANTI-LEAKAGE RULE: Only expose post-contact flight/bounce features if rally stayed LIVE
                # (i.e., opponent actually made a next stroke, OR we explicitly query live post-bounce states).
                if is_non_terminal:
                    dt_net = (net_f - f_hit) / FPS if net_f is not None else float("nan")
                    net_clear = (
                        (net_y_ref - float(net_xy["y"])) / half_len if net_xy is not None else float("nan")
                    )
                    b_depth = (
                        abs(float(opp_bounce_xy["x"]) - net_x) / half_len
                        if opp_bounce_xy is not None
                        else float("nan")
                    )
                    if np.isnan(b_depth):
                        d_zone = "unknown"
                    elif b_depth < 0.45:
                        d_zone = "short"
                    elif b_depth < 0.72:
                        d_zone = "half_long"
                    else:
                        d_zone = "long"
                else:
                    dt_net = float("nan")
                    net_clear = float("nan")
                    b_depth = float("nan")
                    d_zone = "terminal"

                shots.append(
                    ShotRecord(
                        shot_num=s_pos + 1,
                        frame=f_hit,
                        player=player,
                        wing=wing,
                        technique=tech,
                        lean=lean,
                        feet=feet,
                        dt_since_prev_hit_s=dt_prev,
                        dt_off_bounce_s=dt_off_b,
                        landed_in_play=is_non_terminal,
                        dt_to_net_s=dt_net,
                        net_clearance_norm=net_clear,
                        bounce_depth_norm=b_depth,
                        depth_zone=d_zone,
                    )
                )

                prev_hit_f = f_hit
                last_incoming_bounce_f = opp_bounce_f

            server = shots[0].player
            winner = _winner_from_ending(end_player, end_type)
            rallies.append(
                RallyRecord(
                    rally_id=f"{split}_{game_name}_r{r_idx:03d}",
                    video_id=f"{split}/{game_name}",
                    official_split=split,
                    server=server,
                    winner=winner,
                    server_won=1 if server == winner else 0,
                    ending_player=end_player,
                    ending_type=end_type,
                    shots=tuple(shots),
                )
            )

    return rallies
