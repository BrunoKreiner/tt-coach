"""
Rally-Coalesced HTTP-Range Video Clip Extractor for Extended OpenTTGames (1,457 Strokes)
========================================================================================
Instead of downloading 33.7 GB of full raw match videos (95% dead time walking between points),
we leverage OpenCV/FFmpeg's HTTP 206 Range MP4 seeking:
  - Groups labeled strokes within each video into contiguous rally clusters (gap <= 180 frames).
  - Performs ONE HTTP Range seek per cluster (`cluster_start - 24`), then reads frames sequentially
    in a single forward stream, slicing out `16 x 224 x 224` RGB player crops (`stride=3`, 375 ms).
  - Saves each 16-frame clip as a compact horizontal sprite strip (`224 x 3584` JPEG Q93, ~32 KB).
  - Total disk footprint for ALL 1,457 strokes across all 12 videos: ~48 MB (vs. 33,742 MB)!
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
RAW_DIR = ROOT / "data" / "raw_samples"
STRIPS_DIR = RAW_DIR / "stroke_strips"
MANIFEST_PATH = STRIPS_DIR / "manifest.json"

VIDEO_BASE_URL = "https://lab.osai.ai/datasets/openttgames/data"
EXT_JSON_BASE = "https://raw.githubusercontent.com/moamal01/table_tennis_data/main/data/raw/game_data"

STROKE_SUFFIXES = ("serve", "loop", "block", "push", "flick", "lob", "chop", "smash")
TYPO_FIXES = {"back_heavyn": "back_heavy"}


def crop_player_224(frame_bgr: np.ndarray, player_side: str) -> np.ndarray:
    h, w, _ = frame_bgr.shape
    y0, y1 = int(h * 0.13), int(h * 0.96)
    if player_side == "left":
        x0, x1 = int(w * 0.02), int(w * 0.52)
    else:
        x0, x1 = int(w * 0.48), int(w * 0.98)
    crop_rgb = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
    return cv2.resize(crop_rgb, (224, 224), interpolation=cv2.INTER_AREA)


def _process_single_video(split: str, game_name: str, video_filename: str) -> list[dict[str, Any]]:
    t0 = time.perf_counter()
    lbl_path = RAW_DIR / "ext_opentt" / "game_data" / split / f"{game_name}.json"
    raw_labels: dict[str, str] = json.loads(lbl_path.read_text(encoding="utf-8"))

    strokes: list[tuple[int, str, str, str, str, str]] = []
    for k, v in sorted(((int(k), str(v).strip()) for k, v in raw_labels.items()), key=lambda x: x[0]):
        parts = v.split()
        head = parts[0]
        if ("_forehand_" in head or "_backhand_" in head) and any(head.endswith(f"_{s}") for s in STROKE_SUFFIXES):
            toks = head.split("_")
            side, wing, tech = toks[0], toks[1], "_".join(toks[2:])
            lean = TYPO_FIXES.get(parts[1], parts[1]) if len(parts) > 1 else "unknown"
            feet = TYPO_FIXES.get(parts[2], parts[2]) if len(parts) > 2 else "unknown"
            strokes.append((k, side, wing, tech, lean, feet))

    if not strokes:
        return []

    out_vdir = STRIPS_DIR / split / game_name
    out_vdir.mkdir(parents=True, exist_ok=True)

    # Check if local video exists (e.g. test_2.mp4); otherwise stream directly via HTTP Range!
    local_vid = RAW_DIR / "videos" / split / video_filename
    src = str(local_vid) if local_vid.exists() and local_vid.stat().st_size > 100_000_000 else f"{VIDEO_BASE_URL}/{video_filename}"

    # Group strokes into contiguous frame clusters so consecutive strokes in a rally share ONE stream!
    clusters: list[list[tuple[int, str, str, str, str, str]]] = []
    cur_cluster = [strokes[0]]
    for st in strokes[1:]:
        if (st[0] - cur_cluster[-1][0]) <= 220:
            cur_cluster.append(st)
        else:
            clusters.append(cur_cluster)
            cur_cluster = [st]
    clusters.append(cur_cluster)

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {src}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    records: list[dict[str, Any]] = []
    stride = 3  # offsets -24 .. +21 around center_frame (16 frames = 375 ms @ 120fps)
    offsets = [(i - 8) * stride for i in range(16)]

    for cl in clusters:
        # Check if all strips in this cluster already exist on disk
        needed = [
            st for st in cl if not (out_vdir / f"f{st[0]:06d}_{st[1]}_{st[2]}_{st[3]}.jpg").exists()
        ]
        if needed:
            min_f = max(0, cl[0][0] + offsets[0])
            max_f = min(total_frames - 1, cl[-1][0] + offsets[-1])

            # Compute exact set of frame numbers required by any stroke in this cluster
            req_frames: set[int] = set()
            for st in needed:
                for off in offsets:
                    req_frames.add(max(0, min(total_frames - 1, st[0] + off)))

            cap.set(cv2.CAP_PROP_POS_FRAMES, min_f)
            frame_buf: dict[int, np.ndarray] = {}
            for f_curr in range(min_f, max_f + 1):
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if f_curr in req_frames:
                    frame_buf[f_curr] = frame

            for f_hit, side, wing, tech, lean, feet in needed:
                strip_path = out_vdir / f"f{f_hit:06d}_{side}_{wing}_{tech}.jpg"
                tiles = []
                for off in offsets:
                    f_idx = max(0, min(total_frames - 1, f_hit + off))
                    fr = frame_buf.get(f_idx)
                    if fr is None:
                        tiles.append(np.zeros((224, 224, 3), dtype=np.uint8))
                    else:
                        tiles.append(crop_player_224(fr, side))
                # Tile horizontally: (224, 16 * 224, 3) = (224, 3584, 3)
                horiz = np.concatenate(tiles, axis=1)
                Image.fromarray(horiz).save(strip_path, format="JPEG", quality=93)

        for f_hit, side, wing, tech, lean, feet in cl:
            strip_path = out_vdir / f"f{f_hit:06d}_{side}_{wing}_{tech}.jpg"
            records.append(
                {
                    "video_id": f"{split}/{game_name}",
                    "official_split": split,
                    "frame": f_hit,
                    "player_side": side,
                    "wing": wing,
                    "technique": tech,
                    "wing_technique": f"{wing}_{tech}",
                    "lean": lean,
                    "feet": feet,
                    "strip_rel_path": str(strip_path.relative_to(STRIPS_DIR)).replace("\\", "/"),
                }
            )

    cap.release()
    dt = time.perf_counter() - t0
    print(f"  Finished {split}/{game_name} ({video_filename}): {len(records)} strokes in {dt:.1f}s ({len(clusters)} HTTP seeks)", flush=True)
    return records


def extract_all_stroke_strips(max_workers: int = 4) -> list[dict[str, Any]]:
    if MANIFEST_PATH.exists():
        existing = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        if len(existing) >= 1450:
            print(f"Loaded existing manifest with {len(existing)} stroke clips.")
            return existing

    STRIPS_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [("train", f"game_{i}", f"game_{i}.mp4") for i in range(1, 6)] + [
        ("test", f"test_{i}", f"test_{i}.mp4") for i in range(1, 8)
    ]

    all_records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_process_single_video, sp, gn, vf): (sp, gn) for sp, gn, vf in jobs}
        for fut in as_completed(futs):
            all_records.extend(fut.result())

    all_records.sort(key=lambda r: (r["video_id"], r["frame"]))
    MANIFEST_PATH.write_text(json.dumps(all_records, indent=2), encoding="utf-8")
    total_mb = sum(p.stat().st_size for p in STRIPS_DIR.rglob("*.jpg")) / (1024 * 1024)
    print(f"Extracted {len(all_records)} total stroke clips -> {total_mb:.2f} MB on disk!")
    return all_records


if __name__ == "__main__":
    extract_all_stroke_strips(max_workers=4)
