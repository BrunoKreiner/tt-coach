"""
Step 3g-1: Clean-Room SOTA 2D Skeleton Extraction (`ViTPose-Base`, Apache-2.0)
=============================================================================
Extracts 17 COCO 2D human keypoints `(1457, 16, 17, 3)` across all 23,312 frames of
`Extended OpenTTGames` using:
  1. `FasterRCNN-MobileNetV3-Large-FPN` (torchvision, BSD-3) on 3 anchor frames (0, 8, 15)
     per clip to locate the foreground active player box (filtering out small background umpires),
     padded 18% and linearly interpolated across all 16 frames.
  2. Batched `usyd-community/vitpose-base-simple` (Apache-2.0) in FP16 on CUDA for crisp
     17-joint localization (nose, shoulders, elbows, wrists, hips, knees, ankles).
  3. Saves compressed `data/raw_samples/pose_cache/opentt_vitpose_17kpts.npz` (~5 MB)
     plus a visual 6-clip skeleton audit sheet to verify active-player lock-on.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)
from transformers import AutoProcessor, VitPoseForPoseEstimation

from tt_epv.vision.distill_videomae_to_mobile import MANIFEST_PATH, RAW_DIR, STRIPS_DIR

POSE_DIR = RAW_DIR / "pose_cache"
POSE_NPZ = POSE_DIR / "opentt_vitpose_17kpts.npz"

COCO_EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),   # arms & shoulders
    (5, 11), (6, 12), (11, 12),                # torso
    (11, 13), (13, 15), (12, 14), (14, 16),    # legs
]


def _pick_active_player_box(
    boxes_xyxy: np.ndarray, scores: np.ndarray, labels: np.ndarray, side: str
) -> np.ndarray:
    """Picks foreground active table tennis player box in 224x224 crop (returns [x, y, w, h])."""
    best_box = np.array([12.0, 12.0, 200.0, 204.0], dtype=np.float32)  # fallback full player area
    best_rank = -1.0

    for b, sc, lbl in zip(boxes_xyxy, scores, labels):
        if int(lbl) != 1 or float(sc) < 0.35:
            continue
        x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
        area = bw * bh
        if bh < 45.0:  # ignore tiny distant spectators
            continue
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        # Active player stands closer to their outer side and lower/mid-frame (umpire sits small near net top)
        side_bonus = 1.25 if ((side == "left" and cx < 135.0) or (side != "left" and cx > 90.0)) else 0.75
        low_bonus = 1.15 if cy > 85.0 else 0.75
        rank = area * float(sc) * side_bonus * low_bonus
        if rank > best_rank:
            best_rank = rank
            # Pad 18% around bbox so outstretched racket hand is never clipped
            pad_x = 0.18 * bw
            pad_y = 0.14 * bh
            nx1 = max(0.0, x1 - pad_x)
            ny1 = max(0.0, y1 - pad_y)
            nx2 = min(224.0, x2 + pad_x)
            ny2 = min(224.0, y2 + pad_y)
            best_box = np.array([nx1, ny1, max(nx2 - nx1, 16.0), max(ny2 - ny1, 16.0)], dtype=np.float32)
    return best_box


def _save_visual_audit(manifest: list[dict[str, Any]], kpts_all: np.ndarray, boxes_all: np.ndarray) -> None:
    """Draws 6 test clips (contact frame 8) with 17-joint ViTPose skeleton overlays for human verification."""
    test_idxs = [i for i, r in enumerate(manifest) if r["official_split"] == "test"]
    chosen = [test_idxs[0], test_idxs[25], test_idxs[60], test_idxs[120], test_idxs[210], test_idxs[280]]
    tiles = []
    for idx in chosen:
        rec = manifest[idx]
        img = np.asarray(Image.open(STRIPS_DIR / rec["strip_rel_path"]).convert("RGB"))
        frame = img[:, 8 * 224 : 9 * 224, :].copy()
        x, y, w, h = boxes_all[idx, 8]
        cv2.rectangle(frame, (int(x), int(y)), (int(x + w), int(y + h)), (255, 210, 0), 1)
        kp = kpts_all[idx, 8]  # (17, 3)
        for a, b in COCO_EDGES:
            if kp[a, 2] > 0.25 and kp[b, 2] > 0.25:
                color = (0, 255, 140) if a in (5, 7) or b in (7, 9) else (255, 90, 60)
                cv2.line(frame, (int(kp[a, 0]), int(kp[a, 1])), (int(kp[b, 0]), int(kp[b, 1])), color, 2)
        for j in range(17):
            if kp[j, 2] > 0.25:
                c = (0, 255, 255) if j in (9, 10) else (255, 255, 255)  # highlight wrists cyan!
                cv2.circle(frame, (int(kp[j, 0]), int(kp[j, 1])), 3 if j in (9, 10) else 2, c, -1)
        lbl = f"{rec['video_id'].split('/')[-1]} {rec['wing'][:2].upper()}_{rec['technique']}"
        cv2.putText(frame, lbl, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(frame)

    grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    out_png = POSE_DIR / "vitpose_audit_preview.png"
    Image.fromarray(grid).save(out_png)
    print(f"Saved visual skeleton audit sheet -> {out_png}", flush=True)


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    POSE_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Extracting ViTPose-Base 17-joint 2D skeletons on: {device}", flush=True)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    n_clips = len(manifest)

    boxes_cache = POSE_DIR / "player_boxes_1457x16.npy"
    if boxes_cache.exists():
        boxes_all = np.load(boxes_cache)
        print(f"Loaded cached Stage 1 player boxes from {boxes_cache.name}", flush=True)
    else:
        # Stage 1: Detect foreground player bbox on anchor frames (0, 8, 15) for each clip
        det = fasterrcnn_mobilenet_v3_large_fpn(
            weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
        ).to(device).eval()

        boxes_all = np.zeros((n_clips, 16, 4), dtype=np.float32)
        anchor_frames = (0, 8, 15)
        t_det0 = time.perf_counter()

        batch_imgs: list[torch.Tensor] = []
        batch_meta: list[tuple[int, int, str]] = []

        def flush_det() -> None:
            if not batch_imgs:
                return
            preds = det([im.to(device) for im in batch_imgs])
            for pred, (ci, ai, side) in zip(preds, batch_meta):
                b = _pick_active_player_box(
                    pred["boxes"].cpu().numpy(),
                    pred["scores"].cpu().numpy(),
                    pred["labels"].cpu().numpy(),
                    side,
                )
                boxes_all[ci, ai] = b
            batch_imgs.clear()
            batch_meta.clear()

        for ci, rec in enumerate(manifest):
            side = "right" if rec.get("player_side") == "xright" else rec["player_side"]
            with Image.open(STRIPS_DIR / rec["strip_rel_path"]) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
            for af in anchor_frames:
                fr = arr[:, af * 224 : (af + 1) * 224, :]
                ten = torch.from_numpy(fr.transpose(2, 0, 1).copy()).float() / 255.0
                batch_imgs.append(ten)
                batch_meta.append((ci, af, side))
            if len(batch_imgs) >= 48:
                flush_det()
        flush_det()

        # Linearly interpolate player bbox between anchor frames 0 -> 8 -> 15
        for ci in range(n_clips):
            for f in range(1, 8):
                a = f / 8.0
                boxes_all[ci, f] = (1.0 - a) * boxes_all[ci, 0] + a * boxes_all[ci, 8]
            for f in range(9, 15):
                a = (f - 8) / 7.0
                boxes_all[ci, f] = (1.0 - a) * boxes_all[ci, 8] + a * boxes_all[ci, 15]

        np.save(boxes_cache, boxes_all)
        del det
        torch.cuda.empty_cache()
        print(f"Stage 1 player boxes extracted for {n_clips} clips in {time.perf_counter() - t_det0:.1f}s", flush=True)

    # Stage 2: Batched ViTPose-Base (FP16) over all 1,457 x 16 = 23,312 frames
    t_pose0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained("usyd-community/vitpose-base-simple")
    pose_model = VitPoseForPoseEstimation.from_pretrained("usyd-community/vitpose-base-simple").to(device).eval()

    kpts_all = np.zeros((n_clips, 16, 17, 3), dtype=np.float32)

    clip_batch_size = 8  # 8 clips x 16 frames = 128 frames per GPU batch
    for start in range(0, n_clips, clip_batch_size):
        end = min(start + clip_batch_size, n_clips)
        pil_list: list[Image.Image] = []
        box_list: list[list[list[float]]] = []
        for ci in range(start, end):
            with Image.open(STRIPS_DIR / manifest[ci]["strip_rel_path"]) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
            for f in range(16):
                fr = arr[:, f * 224 : (f + 1) * 224, :]
                pil_list.append(Image.fromarray(fr))
                box_list.append([boxes_all[ci, f].tolist()])

        inputs = processor(pil_list, boxes=box_list, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            outputs = pose_model(**inputs)
        # Cast heatmaps to float32 before scipy gaussian_filter in DARK post-processing
        outputs.heatmaps = outputs.heatmaps.float()
        results = processor.post_process_pose_estimation(outputs, boxes=box_list)

        ptr = 0
        for ci in range(start, end):
            for f in range(16):
                item = results[ptr][0]
                xy = item["keypoints"].cpu().numpy()   # (17, 2)
                sc = item["scores"].cpu().numpy()      # (17,)
                kpts_all[ci, f, :, :2] = xy
                kpts_all[ci, f, :, 2] = sc
                ptr += 1

        if (start // clip_batch_size) % 50 == 0 or end == n_clips:
            print(f"  ViTPose progress: {end}/{n_clips} clips ({time.perf_counter() - t_pose0:.1f}s)", flush=True)

    mean_conf = kpts_all[:, :, :, 2].mean(axis=(1, 2))
    wrist_conf = kpts_all[:, :, [9, 10], 2].mean()
    np.savez_compressed(
        POSE_NPZ,
        keypoints=kpts_all,
        boxes=boxes_all,
        mean_conf=mean_conf,
    )
    print(
        f"Saved {POSE_NPZ} ({POSE_NPZ.stat().st_size / 1e6:.2f} MB) in {time.perf_counter() - t0:.1f}s | "
        f"Mean keypoint conf={mean_conf.mean():.3f} | Mean wrist conf={wrist_conf:.3f}",
        flush=True,
    )
    _save_visual_audit(manifest, kpts_all, boxes_all)


if __name__ == "__main__":
    main()
