"""
Step 3a: VideoMAE Input Pipeline & Visual Sanity Check on test_2.mp4 (RTX 3090)
===============================================================================
1. Verifies PyTorch CUDA on the local RTX 3090.
2. Reads `test_2.mp4` (1920x1080 @ 120fps) and `game_data/test/test_2.json`.
3. Extracts 16-frame player-cropped clips (224x224 RGB, stride=3 frames = 0.375s window
   spanning backswing -> contact -> follow-through) around labeled stroke frames.
4. Verifies a live GPU forward pass with `MCG-NJU/videomae-base-finetuned-ssv2`
   and saves a human-readable visual contact sheet of 3 distinct strokes so we can
   inspect our exact `(X, y)` tensors BEFORE training or distilling across all videos.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw_samples"
VIDEO_PATH = RAW_DIR / "videos" / "test" / "test_2.mp4"
LABELS_PATH = RAW_DIR / "ext_opentt" / "game_data" / "test" / "test_2.json"
PREVIEW_OUT = RAW_DIR / "step3a_stroke_clips_preview.png"

STROKE_SUFFIXES = ("serve", "loop", "block", "push", "flick", "lob", "chop", "smash")


def crop_player_224(frame_bgr: np.ndarray, player_side: str) -> np.ndarray:
    """
    Crops a square-ish region covering the striking player & their table end from 1920x1080
    side-view footage, then resizes to 224x224 RGB for VideoMAE / X3D.
    Left player occupies roughly x in [40..980], y in [140..1040];
    Right player occupies roughly x in [940..1880], y in [140..1040].
    """
    h, w, _ = frame_bgr.shape
    y0, y1 = int(h * 0.13), int(h * 0.96)
    if player_side == "left":
        x0, x1 = int(w * 0.02), int(w * 0.52)
    else:
        x0, x1 = int(w * 0.48), int(w * 0.98)

    crop = frame_bgr[y0:y1, x0:x1]
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return cv2.resize(crop_rgb, (224, 224), interpolation=cv2.INTER_AREA)


def extract_16_frame_clip(cap: cv2.VideoCapture, center_frame: int, player_side: str, stride: int = 3) -> np.ndarray:
    """
    Samples 16 frames centered around `center_frame` with `stride=3` at 120fps:
      offsets: -24, -21, ..., -3, 0 (contact!), +3, ..., +21 (total span = 45 frames = 375 ms).
    Returns array of shape (16, 224, 224, 3) uint8.
    """
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    offsets = [(i - 8) * stride for i in range(16)]
    frames = []
    for off in offsets:
        f_idx = max(0, min(total_frames - 1, center_frame + off))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            frames.append(np.zeros((224, 224, 3), dtype=np.uint8))
        else:
            frames.append(crop_player_224(frame, player_side))
    return np.stack(frames, axis=0)


def save_contact_sheet(examples: list[tuple[int, str, np.ndarray]], out_path: Path) -> None:
    """Renders 3 stroke examples x 8 evenly spaced frames (out of 16) into a crisp visual strip."""
    cols = 8
    tile = 168
    header_h = 34
    row_h = tile + header_h + 10
    canvas = Image.new("RGB", (cols * tile + 16, len(examples) * row_h + 16), color=(18, 20, 26))
    draw = ImageDraw.Draw(canvas)

    sample_indices = [0, 2, 4, 6, 8, 10, 12, 15]  # index 8 is ball contact (t = 0 ms)
    for r_i, (f_hit, label, clip) in enumerate(examples):
        y_top = 8 + r_i * row_h
        draw.text(
            (12, y_top + 6),
            f"Frame {f_hit} | Label y = '{label}'  (input X shape: 16 x 224 x 224 x 3)",
            fill=(235, 240, 250),
        )
        for c_i, s_idx in enumerate(sample_indices):
            x_left = 8 + c_i * tile
            img = Image.fromarray(clip[s_idx]).resize((tile - 4, tile - 4), Image.Resampling.BILINEAR)
            canvas.paste(img, (x_left + 2, y_top + header_h))
            rel_ms = int(round((s_idx - 8) * 3 / 120.0 * 1000))
            tag = f"{rel_ms:+d}ms" + (" [HIT]" if s_idx == 8 else "")
            border_col = (56, 189, 248) if s_idx == 8 else (65, 72, 88)
            draw.rectangle(
                [x_left + 1, y_top + header_h - 1, x_left + tile - 3, y_top + header_h + tile - 4],
                outline=border_col,
                width=2 if s_idx == 8 else 1,
            )
            draw.rectangle([x_left + 3, y_top + header_h + 2, x_left + 78, y_top + header_h + 18], fill=(15, 17, 23))
            draw.text((x_left + 6, y_top + header_h + 4), tag, fill=(250, 204, 21) if s_idx == 8 else (210, 215, 225))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    print(f"PyTorch {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    raw_labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    strokes: list[tuple[int, str, str]] = []
    for k, v in sorted(((int(k), str(v).strip()) for k, v in raw_labels.items()), key=lambda x: x[0]):
        head = v.split()[0]
        if ("_forehand_" in head or "_backhand_" in head) and any(head.endswith(f"_{s}") for s in STROKE_SUFFIXES):
            side = head.split("_")[0]
            strokes.append((k, side, v))

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Opened {VIDEO_PATH.name}: {w}x{h} @ {fps:.1f} fps | {n_frames} frames | {len(strokes)} labeled strokes")

    # Pick 3 visually distinct stroke types from test_2.mp4 (serve, loop, lob)
    picked: list[tuple[int, str, np.ndarray]] = []
    seen_types: set[str] = set()
    for f_hit, side, full_lbl in strokes:
        tech = full_lbl.split()[0].split("_")[-1]
        if tech not in seen_types:
            clip = extract_16_frame_clip(cap, f_hit, side, stride=3)
            picked.append((f_hit, full_lbl, clip))
            seen_types.add(tech)
        if len(picked) == 3:
            break
    cap.release()

    save_contact_sheet(picked, PREVIEW_OUT)
    print(f"Saved visual contact sheet -> {PREVIEW_OUT}")

    # Verify VideoMAE teacher backbone loads & runs forward pass on RTX 3090
    from transformers import VideoMAEImageProcessor, VideoMAEModel

    model_id = "MCG-NJU/videomae-base-finetuned-ssv2"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = VideoMAEImageProcessor.from_pretrained(model_id)
    backbone = VideoMAEModel.from_pretrained(model_id).to(device).eval()
    n_params = sum(p.numel() for p in backbone.parameters())

    inputs = processor([list(picked[0][2])], return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device)

    # Warmup + timed GPU forward pass
    with torch.no_grad():
        _ = backbone(pixel_values=pixel_values)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = backbone(pixel_values=pixel_values)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0

    print(
        f"Loaded Teacher {model_id}: params={n_params/1e6:.2f}M | input={tuple(pixel_values.shape)} "
        f"-> embedding={tuple(out.last_hidden_state.shape)} | forward_latency={dt_ms:.2f} ms on {device}"
    )


if __name__ == "__main__":
    main()
