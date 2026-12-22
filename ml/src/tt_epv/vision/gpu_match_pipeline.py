"""
Stage 8 Pass 2: RTX 3090 Step 3h 4-Stream Match Inference Engine
================================================================
Runs the locked Step 3h Dual-Crop SOTA pipeline on real full-match `.mp4` videos
sliced by Pass 1 (`raw_video_pass1.py` + `gap_bridged_hit_detector.py`):

  - Stream 1: `VideoMAE-Base V2` Full-Table (`teacher_videomae_v2.pt`)
  - Stream 2: `VideoMAE-Base V2` Player-Zoom (`teacher_videomae_player_zoom.pt`)
  - Stream 3: 3-Seed `TemPose-TT v2` (`tempose_tt_v2_seed{42,1337,2026}.pt`)
              fed by `FasterRCNN-MNv3` + `ViTPose-Base` (17 COCO keypoints)
  - Stream 4: Homography-calibrated 14-d 2D Ball Triad (`C1-C8` + `3x3` zone!)
  - Wing calibration: locked `game_4` scalar temperatures (`T_zoom=0.773`,
    `T_pose=1.285`, `T_full=0.924`) + smooth `wrist_conf` observability gate.
  - Conformal safety: locked `SCP 90%` threshold (`q = 0.72`) producing
    coach-friendly prediction sets `C(x)`.

Outputs a job-scoped `SotaClipsBundle` JSON + tiled `224x3584` strip JPEGs +
rally summary + cached `.npz` features (ready for 50-stroke `LP-LoRA`).
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # Slim API container without PyTorch (uses RemoteServerlessBackend or Mock)
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from tt_epv.vision.gap_bridged_hit_detector import (
    detect_gap_bridged_hits_metric,
    group_hits_into_rallies,
)
from tt_epv.vision.raw_video_pass1 import (
    BallTracker,
    MaskedMotionKalmanTracker,
    WasbBallTracker,
    build_play_zone_mask,
    compute_ittf_homography,
    extract_highpass_audio_peaks,
    probe_video_metadata,
    project_point_to_zone_3x3,
    scan_active_rally_windows,
)
from tt_epv.xai.concept_bottleneck import compute_stroke_concepts, concept_to_dict

IDX_TO_TECH = ["serve", "push_chop", "flick", "loop", "block", "lob_smash"]
ARTIFACTS_DIR = Path(__file__).resolve().parents[4] / "data" / "raw_samples" / "distilled_onnx"

# Locked game_4 Wing calibration temperatures (Entry 015 — zero test tuning)
T_FULL_WING = 0.924
T_ZOOM_WING = 0.773
T_POSE_WING = 1.285
SCP90_Q_THRESHOLD = 0.72

COARSE_3WAY_MAP = {
    "serve": "serve",
    "push_chop": "control_touch",
    "block": "control_touch",
    "flick": "offensive_attack",
    "loop": "offensive_attack",
    "lob_smash": "offensive_attack",
}


def compute_active_player_square_crop(
    frame_shape: tuple[int, int],
    corners_px: list[list[float]] | np.ndarray,
    side: str,
) -> tuple[int, int, int, int]:
    """
    Computes an undistorted 1:1 square crop `(x1, y1, x2, y2)` framing the active hitting
    player and their half of the table using the auto-oriented ITTF homography (`x_m = ±1.85 m`
    standing zone + `x_m = ±1.37 m` endline), matching `extract_stroke_clips.py` framing across
    both 90-deg side views and 40-deg rear-corner club tripods.
    """
    h, w = int(frame_shape[0]), int(frame_shape[1])
    _, H_m_to_px = compute_ittf_homography(corners_px)
    xm_stand = -1.85 if side == "left" else +1.85
    xm_end = -1.37 if side == "left" else +1.37

    pts_m = np.array([[[xm_stand, 0.0]], [[xm_end, 0.0]]], dtype=np.float32)
    pts_px = cv2.perspectiveTransform(pts_m, H_m_to_px)[:, 0, :]
    st_px, end_px = pts_px[0], pts_px[1]

    side_px = int(round(min(h, w) * 0.72))
    side_px = max(224, min(side_px, min(h, w)))
    cx = int(round(0.65 * float(st_px[0]) + 0.35 * float(end_px[0])))
    cy = int(round(0.65 * float(st_px[1]) + 0.35 * float(end_px[1]) - 0.24 * side_px))

    x1 = max(0, min(w - side_px, cx - side_px // 2))
    y1 = max(0, min(h - side_px, cy - side_px // 2))
    return x1, y1, x1 + side_px, y1 + side_px


def extract_16frame_stroke_clip(
    cap: cv2.VideoCapture,
    center_frame: int,
    fps: float,
    total_frames: int,
    window_s: float = 0.375,
    size: int = 224,
    crop_box: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """
    Extracts an exact `window_s` (375 ms) clip centered on `center_frame`,
    uniformly resampled to 16 RGB frames of shape `(16, size, size, 3)` uint8.
    When `crop_box=(x1, y1, x2, y2)` is supplied, crops an undistorted 1:1 square
    around the active hitting player before resizing to `size x size`.
    """
    half_f = 0.5 * window_s * max(fps, 1.0)
    f_start = max(0.0, float(center_frame) - half_f)
    f_end = min(float(max(total_frames - 1, 0)), float(center_frame) + half_f)
    if f_end <= f_start:
        f_end = f_start + 15.0
    sample_idxs = np.round(np.linspace(f_start, f_end, 16)).astype(int)
    sample_idxs = np.clip(sample_idxs, 0, max(total_frames - 1, 0))

    unique_f = sorted(set(int(x) for x in sample_idxs))
    cache: dict[int, np.ndarray] = {}
    if unique_f:
        cap.set(cv2.CAP_PROP_POS_FRAMES, unique_f[0])
        cur = unique_f[0]
        last_valid = np.zeros((size, size, 3), dtype=np.uint8)
        target_set = set(unique_f)
        max_f = unique_f[-1]
        while cur <= max_f:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            if cur in target_set:
                if crop_box is not None:
                    x1, y1, x2, y2 = crop_box
                    bgr = bgr[y1:y2, x1:x2]
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
                cache[cur] = resized
                last_valid = resized
            cur += 1
        for f in unique_f:
            if f not in cache:
                cache[f] = last_valid

    out = np.empty((16, size, size, 3), dtype=np.uint8)
    for t, fi in enumerate(sample_idxs):
        out[t] = cache.get(int(fi), np.zeros((size, size, 3), dtype=np.uint8))
    return out


def save_strip_jpeg(frames_16x224x224x3: np.ndarray, out_path: Path) -> None:
    """Saves a `(16, 224, 224, 3)` clip as a horizontal `224 x 3584` strip JPEG (Stage 4 UI format)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    strip = np.concatenate([frames_16x224x224x3[t] for t in range(16)], axis=1)
    Image.fromarray(strip).save(out_path, format="JPEG", quality=86)


def build_ball_triad_feature_14(
    hit: dict[str, Any],
    prev_hit: dict[str, Any] | None,
    next_hit: dict[str, Any] | None,
    track_px: dict[int, tuple[float, float]],
    H_px_to_m: np.ndarray,
    fps: float,
) -> tuple[np.ndarray, str | None]:
    """
    Constructs the 14-d physical ball triad feature vector matching Step 3e/3h + `C1-C8`,
    plus the exact ITTF `3x3` homography zone at/near contact.
    """
    f_cur = int(hit["frame"])
    side = str(hit.get("side", "left"))
    is_rally_start = 1.0 if int(hit.get("shot_in_rally", 1)) == 1 else 0.0
    dt_prev = (
        round((f_cur - int(prev_hit["frame"])) / max(fps, 1.0), 3)
        if (prev_hit is not None and prev_hit.get("rally_id") == hit.get("rally_id"))
        else 2.0
    )
    dt_next = (
        round((int(next_hit["frame"]) - f_cur) / max(fps, 1.0), 3)
        if (next_hit is not None and next_hit.get("rally_id") == hit.get("rally_id"))
        else 2.0
    )
    is_rally_end = 1.0 if (next_hit is None or next_hit.get("rally_id") != hit.get("rally_id")) else 0.0

    # Find nearest tracked ball sample within +/- 0.20s
    win_f = max(4, int(round(0.20 * fps)))
    near_frames = [f for f in track_px.keys() if abs(f - f_cur) <= win_f]
    has_ball = 1.0 if near_frames else 0.0
    signed_depth = 1.0
    zone_3x3: str | None = None
    in_vx, out_vx = 0.0, 0.0

    if near_frames:
        best_f = min(near_frames, key=lambda f: abs(f - f_cur))
        proj = project_point_to_zone_3x3(track_px[best_f], H_px_to_m)
        xm = float(proj["x_m"])
        zone_3x3 = str(proj["zone_3x3"])
        # Normalized contact depth relative to table endline (1.37 m): <0.85 over-table, >1.05 behind-endline
        signed_depth = float(np.clip(abs(xm) / 1.37, 0.25, 1.80))

        pre_fs = sorted(f for f in near_frames if f < f_cur)
        post_fs = sorted(f for f in near_frames if f > f_cur)
        if len(pre_fs) >= 2:
            p0 = project_point_to_zone_3x3(track_px[pre_fs[0]], H_px_to_m)["x_m"]
            p1 = project_point_to_zone_3x3(track_px[pre_fs[-1]], H_px_to_m)["x_m"]
            in_vx = float((p1 - p0) / max((pre_fs[-1] - pre_fs[0]) / max(fps, 1.0), 1e-3))
        if len(post_fs) >= 2:
            p0 = project_point_to_zone_3x3(track_px[post_fs[0]], H_px_to_m)["x_m"]
            p1 = project_point_to_zone_3x3(track_px[post_fs[-1]], H_px_to_m)["x_m"]
            out_vx = float((p1 - p0) / max((post_fs[-1] - post_fs[0]) / max(fps, 1.0), 1e-3))

    feat = np.array(
        [
            is_rally_start,
            is_rally_end,
            min(float(hit.get("shot_in_rally", 1)) / 10.0, 1.0),
            1.0 if side == "right" else 0.0,
            float(np.clip(dt_prev, 0.0, 3.0)),
            float(np.clip(dt_next, 0.0, 3.0)),
            float(np.clip(dt_prev / max(dt_prev + dt_next, 0.1), 0.0, 1.0)),
            has_ball,
            signed_depth,
            0.25,  # height proxy placeholder
            float(np.clip(in_vx / 12.0, -2.0, 2.0)),
            0.0,
            float(np.clip(out_vx / 12.0, -2.0, 2.0)),
            0.25,
        ],
        dtype=np.float32,
    )
    return feat, zone_3x3


def _compute_pose_summary_8_single(kp_16x17x3: np.ndarray, side: str) -> np.ndarray:
    """Computes the exact 8-scalar biomechanical pose summary expected by `compute_stroke_concepts`."""
    sh_c = 0.5 * (kp_16x17x3[:, 5, :2] + kp_16x17x3[:, 6, :2])
    hip_c = 0.5 * (kp_16x17x3[:, 11, :2] + kp_16x17x3[:, 12, :2])
    torso_h = np.maximum(np.linalg.norm(sh_c - hip_c, axis=1), 8.0)
    sign_fwd = 1.0 if side == "left" else -1.0
    lean = float(np.mean(sign_fwd * (sh_c[4:12, 0] - hip_c[4:12, 0]) / torso_h[4:12]))

    l_wr, r_wr = kp_16x17x3[:, 9, :2], kp_16x17x3[:, 10, :2]
    l_spd = np.linalg.norm(np.diff(l_wr, axis=0), axis=1) / torso_h[:-1]
    r_spd = np.linalg.norm(np.diff(r_wr, axis=0), axis=1) / torso_h[:-1]
    use_r = float(r_spd.max()) >= float(l_spd.max())
    dom_wr = r_wr if use_r else l_wr
    dom_spd = r_spd if use_r else l_spd

    max_spd = float(np.max(dom_spd))
    mean_spd = float(np.mean(dom_spd))
    # Image Y grows downward -> upward rise is negative delta-Y
    swing_up = float((dom_wr[4, 1] - dom_wr[12, 1]) / max(float(torso_h[8]), 8.0))
    w_c = float(np.mean(kp_16x17x3[4:13, 10 if use_r else 9, 2]))
    depth_scale = float(np.mean(torso_h) / 224.0)
    return np.array([lean, max_spd, mean_spd, swing_up, 0.0, 0.0, w_c, depth_scale], dtype=np.float32)


def _calibrated_wing_pool(
    pw_full: np.ndarray,
    pw_zoom: np.ndarray,
    pw_pose: np.ndarray,
    w_conf: float,
) -> tuple[str, float, dict[str, float]]:
    """Locked Entry 015 calibrated log-odds fusion with smooth wrist visibility gating."""
    eps = 1e-6

    def _logit(p_bh: float, temp: float) -> float:
        p = float(np.clip(p_bh, eps, 1.0 - eps))
        return float(np.log(p / (1.0 - p)) / temp)

    g_pose = float(np.clip((w_conf - 0.30) / 0.40, 0.0, 1.0))
    # Calibrated Zoom + Gated Pose (Entry 015 winner: 92.57% all, 99.16% at p>=0.80)
    z_zoom = _logit(float(pw_zoom[1]), T_ZOOM_WING)
    z_pose = _logit(float(pw_pose[1]), T_POSE_WING)
    z_full = _logit(float(pw_full[1]), T_FULL_WING)
    z_tot = 1.0 * z_zoom + (0.45 * g_pose) * z_pose + 0.25 * z_full
    p_bh = float(1.0 / (1.0 + np.exp(-z_tot)))
    p_fh = 1.0 - p_bh
    pred = "backhand" if p_bh >= 0.5 else "forehand"
    conf = max(p_bh, p_fh)
    return pred, conf, {"forehand": round(p_fh, 4), "backhand": round(p_bh, 4)}


def _conformal_scp_set(tech_probs: np.ndarray, q_thr: float = SCP90_Q_THRESHOLD) -> list[str]:
    """Builds Split Conformal prediction set `{c : 1 - p(c) <= q_thr}` (never empty)."""
    chosen = [IDX_TO_TECH[i] for i in np.argsort(-tech_probs) if (1.0 - float(tech_probs[i])) <= q_thr]
    if not chosen:
        chosen = [IDX_TO_TECH[int(np.argmax(tech_probs))]]
    return chosen


class Step3hGpuEngine:
    """
    Lazy-loaded RTX 3090 Step 3h 4-Stream SOTA inference engine.
    Holds the 5 locked checkpoints + FasterRCNN + ViTPose-Base in VRAM across jobs.
    """

    def __init__(self, device: str | None = None) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for Step3hGpuEngine; install torch or use TT_GPU_BACKEND=modal.")
        from tt_epv.vision.distill_videomae_to_mobile import IMAGENET_MEAN, IMAGENET_STD

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._lock = threading.Lock()
        self._loaded = False
        self.det_model: Any = None
        self.vitpose_proc: Any = None
        self.vitpose_model: Any = None
        self.videomae_full: Any = None
        self.videomae_zoom: Any = None
        self.tempose_models: list[Any] = []
        self.mean = IMAGENET_MEAN.detach().clone().view(1, 3, 1, 1)
        self.std = IMAGENET_STD.detach().clone().view(1, 3, 1, 1)

    def ensure_loaded(self) -> None:
        with self._lock:
            if self._loaded:
                return
            from torchvision.models.detection import (
                FasterRCNN_MobileNet_V3_Large_FPN_Weights,
                fasterrcnn_mobilenet_v3_large_fpn,
            )
            from transformers import AutoProcessor, VitPoseForPoseEstimation
            from tt_epv.vision.step3c_spatial_dkd_ablation import VideoMAETeacherV2
            from tt_epv.vision.step3g_three_stream_sota import TemPoseTTTransformer

            self.det_model = fasterrcnn_mobilenet_v3_large_fpn(
                weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
            ).to(self.device).eval()

            self.vitpose_proc = AutoProcessor.from_pretrained("usyd-community/vitpose-base-simple")
            self.vitpose_model = VitPoseForPoseEstimation.from_pretrained(
                "usyd-community/vitpose-base-simple"
            ).to(self.device).eval()

            full_ckpt = ARTIFACTS_DIR / "teacher_videomae_v2.pt"
            zoom_ckpt = ARTIFACTS_DIR / "teacher_videomae_player_zoom.pt"
            self.videomae_full = VideoMAETeacherV2(unfreeze_last_n=0).to(self.device).eval()
            if full_ckpt.exists():
                self.videomae_full.load_state_dict(torch.load(full_ckpt, map_location=self.device, weights_only=True))

            self.videomae_zoom = VideoMAETeacherV2(unfreeze_last_n=0).to(self.device).eval()
            if zoom_ckpt.exists():
                self.videomae_zoom.load_state_dict(torch.load(zoom_ckpt, map_location=self.device, weights_only=True))

            self.tempose_models = []
            for sd in (42, 1337, 2026):
                p = ARTIFACTS_DIR / f"tempose_tt_v2_seed{sd}.pt"
                if p.exists():
                    pm = TemPoseTTTransformer(in_dim=100, d_model=128).to(self.device).eval()
                    pm.load_state_dict(torch.load(p, map_location=self.device, weights_only=True))
                    self.tempose_models.append(pm)

            self._loaded = True

    def _extract_boxes_and_pose(self, clips_uint8: list[np.ndarray], sides: list[str]) -> tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            return self._extract_boxes_and_pose_impl(clips_uint8, sides)

    def _extract_boxes_and_pose_impl(self, clips_uint8: list[np.ndarray], sides: list[str]) -> tuple[np.ndarray, np.ndarray]:
        from tt_epv.vision.extract_vitpose_2d import _pick_active_player_box

        n = len(clips_uint8)
        boxes_all = np.zeros((n, 16, 4), dtype=np.float32)
        kpts_all = np.zeros((n, 16, 17, 3), dtype=np.float32)
        anchors = (0, 8, 15)

        # Stage A: Batched FasterRCNN-MNv3 over all clip anchor frames (0, 8, 15) for 3x faster GPU utilization
        det_imgs: list[torch.Tensor] = []
        det_meta: list[tuple[int, int, str]] = []

        def _flush_det() -> None:
            if not det_imgs:
                return
            preds = self.det_model([im.to(self.device) for im in det_imgs])
            for pred, (ci, a, side) in zip(preds, det_meta):
                boxes_all[ci, a] = _pick_active_player_box(
                    pred["boxes"].cpu().numpy(),
                    pred["scores"].cpu().numpy(),
                    pred["labels"].cpu().numpy(),
                    side,
                )
            det_imgs.clear()
            det_meta.clear()

        for ci, (frames, side) in enumerate(zip(clips_uint8, sides)):
            for a in anchors:
                det_imgs.append(torch.from_numpy(frames[a]).permute(2, 0, 1).float() / 255.0)
                det_meta.append((ci, a, side))
                if len(det_imgs) >= 24:
                    _flush_det()
        _flush_det()

        # Stage B: Interpolate boxes + batched ViTPose per clip
        for ci, frames in enumerate(clips_uint8):
            for t in range(1, 8):
                alpha = t / 8.0
                boxes_all[ci, t] = (1.0 - alpha) * boxes_all[ci, 0] + alpha * boxes_all[ci, 8]
            for t in range(9, 15):
                alpha = (t - 8) / 7.0
                boxes_all[ci, t] = (1.0 - alpha) * boxes_all[ci, 8] + alpha * boxes_all[ci, 15]

            pil_list = [Image.fromarray(frames[t]) for t in range(16)]
            box_list = [[boxes_all[ci, t].tolist()] for t in range(16)]
            inputs = self.vitpose_proc(pil_list, boxes=box_list, return_tensors="pt").to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(self.device.type == "cuda")):
                outputs = self.vitpose_model(**inputs)
            outputs.heatmaps = outputs.heatmaps.float()
            res = self.vitpose_proc.post_process_pose_estimation(outputs, boxes=box_list)
            for t in range(16):
                if res[t]:
                    kpts_all[ci, t, :, :2] = res[t][0]["keypoints"].cpu().numpy()
                    kpts_all[ci, t, :, 2] = res[t][0]["scores"].cpu().numpy()
        return boxes_all, kpts_all

    def _predict_videomae_batch(self, model: Any, clips_uint8: list[np.ndarray], batch_size: int = 8) -> tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            return self._predict_videomae_batch_impl(model, clips_uint8, batch_size=batch_size)

    def _predict_videomae_batch_impl(self, model: Any, clips_uint8: list[np.ndarray], batch_size: int = 8) -> tuple[np.ndarray, np.ndarray]:
        from tt_epv.vision.step3c_spatial_dkd_ablation import _marginalize_joint12

        n = len(clips_uint8)
        pw_out = np.zeros((n, 2), dtype=np.float64)
        pt_out = np.zeros((n, 6), dtype=np.float64)
        mean = self.mean.to(self.device)
        std = self.std.to(self.device)

        for s in range(0, n, batch_size):
            chunk = clips_uint8[s : s + batch_size]
            arr = np.stack(chunk, axis=0)  # (B, 16, 224, 224, 3)
            x = torch.from_numpy(arr).permute(0, 1, 4, 2, 3).float().to(self.device) / 255.0
            x = (x - mean.unsqueeze(0)) / std.unsqueeze(0)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(self.device.type == "cuda")):
                lj1, _, _, _ = model(x)
                lj2, _, _, _ = model(torch.flip(x, dims=[4]))
            pw1, pt1 = _marginalize_joint12(lj1.float())
            pw2, pt2 = _marginalize_joint12(lj2.float())
            pw_out[s : s + len(chunk)] = (0.5 * (pw1 + pw2)).cpu().numpy()
            pt_out[s : s + len(chunk)] = (0.5 * (pt1 + pt2)).cpu().numpy()
        return pw_out, pt_out

    def infer_clips(
        self,
        clips_uint8: list[np.ndarray],
        hits: list[dict[str, Any]],
        ball_feats_14: np.ndarray,
        progress_cb: Callable[[float], None] | None = None,
    ) -> list[dict[str, Any]]:
        with torch.no_grad():
            return self._infer_clips_impl(clips_uint8, hits, ball_feats_14, progress_cb=progress_cb)

    def _infer_clips_impl(
        self,
        clips_uint8: list[np.ndarray],
        hits: list[dict[str, Any]],
        ball_feats_14: np.ndarray,
        progress_cb: Callable[[float], None] | None = None,
    ) -> list[dict[str, Any]]:
        from tt_epv.vision.step3h_dual_crop_sota import build_pose_v2_features, compute_clip_square_roi

        self.ensure_loaded()
        n = len(clips_uint8)
        if n == 0:
            return []
        sides = [str(h.get("side", "left")) for h in hits]
        boxes_all, kpts_all = self._extract_boxes_and_pose(clips_uint8, sides)
        if progress_cb:
            progress_cb(0.35)

        # Build stabilized player-zoom clips
        zoom_clips: list[np.ndarray] = []
        for ci, frames in enumerate(clips_uint8):
            x1, y1, x2, y2 = compute_clip_square_roi(boxes_all[ci])
            z = np.empty((16, 224, 224, 3), dtype=np.uint8)
            for t in range(16):
                z[t] = cv2.resize(frames[t, y1:y2, x1:x2], (224, 224), interpolation=cv2.INTER_CUBIC)
            zoom_clips.append(z)

        pw_full, pt_full = self._predict_videomae_batch(self.videomae_full, clips_uint8)
        if progress_cb:
            progress_cb(0.65)
        pw_zoom, pt_zoom = self._predict_videomae_batch(self.videomae_zoom, zoom_clips)
        if progress_cb:
            progress_cb(0.88)

        # Unsupervised match-level handedness per side across all detected clips
        dom_by_side: dict[str, float] = {}
        for sd_lbl in ("left", "right"):
            idxs = [i for i, s in enumerate(sides) if s == sd_lbl]
            if not idxs:
                dom_by_side[sd_lbl] = 0.0
                continue
            r_spds, l_spds = [], []
            for ci in idxs:
                kp = kpts_all[ci]
                l_c = float(kp[4:13, 9, 2].mean())
                r_c = float(kp[4:13, 10, 2].mean())
                l_spds.append(float(np.linalg.norm(np.diff(kp[4:13, 9, :2], axis=0), axis=1).max()) * np.clip(l_c, 0.2, 1.0))
                r_spds.append(float(np.linalg.norm(np.diff(kp[4:13, 10, :2], axis=0), axis=1).max()) * np.clip(r_c, 0.2, 1.0))
            dom_by_side[sd_lbl] = float((np.median(r_spds) - np.median(l_spds)) / (np.median(r_spds) + np.median(l_spds) + 1e-6))

        pw_pose = np.full((n, 2), 0.5, dtype=np.float64)
        pt_pose = np.full((n, 6), 1.0 / 6.0, dtype=np.float64)
        if self.tempose_models:
            seqs = np.stack(
                [build_pose_v2_features(kpts_all[i], sides[i], dom_by_side[sides[i]], ball_feats_14[i]) for i in range(n)],
                axis=0,
            )
            seq_t = torch.from_numpy(seqs).to(self.device)
            pw_acc = np.zeros((n, 2), dtype=np.float64)
            pt_acc = np.zeros((n, 6), dtype=np.float64)
            for pm in self.tempose_models:
                lj, lw, _ = pm(seq_t)
                pj = F.softmax(lj, dim=-1).cpu().numpy()
                pt_m = pj[:, :6] + pj[:, 6:]
                pw_m = 0.5 * F.softmax(lw, dim=-1).cpu().numpy() + 0.5 * np.stack([pj[:, :6].sum(1), pj[:, 6:].sum(1)], axis=1)
                pw_acc += pw_m / len(self.tempose_models)
                pt_acc += pt_m / len(self.tempose_models)
            pw_pose, pt_pose = pw_acc, pt_acc

        results: list[dict[str, Any]] = []
        for i in range(n):
            pose_sum8 = _compute_pose_summary_8_single(kpts_all[i], sides[i])
            w_conf = float(pose_sum8[6])
            wing_pred, wing_conf, wing_probs = _calibrated_wing_pool(pw_full[i], pw_zoom[i], pw_pose[i], w_conf)

            # Equal-Weight 3-stream log-pool for Tech-6 + rally-start serve boost
            eps = 1e-6
            log_p = (
                np.log(np.clip(pt_full[i], eps, 1.0))
                + np.log(np.clip(pt_zoom[i], eps, 1.0))
                + np.log(np.clip(pt_pose[i], eps, 1.0))
            ) / 3.0
            if hits[i].get("kind") == "serve":
                log_p[0] += 0.75
            ex = np.exp(log_p - np.max(log_p))
            pt_fused = ex / np.sum(ex)
            tech_idx = int(np.argmax(pt_fused))
            tech_pred = IDX_TO_TECH[tech_idx]
            scp_set = _conformal_scp_set(pt_fused)

            results.append(
                {
                    "tech_pred": tech_pred,
                    "tech_conf": float(pt_fused[tech_idx]),
                    "tech_probs": {IDX_TO_TECH[k]: round(float(pt_fused[k]), 4) for k in range(6)},
                    "wing_pred": wing_pred,
                    "wing_conf": float(wing_conf),
                    "wing_probs": wing_probs,
                    "scp_set": scp_set,
                    "pose_sum8": pose_sum8,
                    "keypoints": kpts_all[i],
                    "streams": {
                        "videomae_full_top1": IDX_TO_TECH[int(np.argmax(pt_full[i]))],
                        "videomae_zoom_top1": IDX_TO_TECH[int(np.argmax(pt_zoom[i]))],
                        "tempose_v2_top1": IDX_TO_TECH[int(np.argmax(pt_pose[i]))],
                        "ball_triad_top1": "serve" if hits[i].get("kind") == "serve" else tech_pred,
                    },
                }
            )
        if progress_cb:
            progress_cb(1.0)
        return results


class LightweightMockStrokeEngine:
    """Fast deterministic CPU stroke engine for unit/integration tests without GPU weights."""

    def infer_clips(
        self,
        clips_uint8: list[np.ndarray],
        hits: list[dict[str, Any]],
        ball_feats_14: np.ndarray,
        progress_cb: Callable[[float], None] | None = None,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for i, h in enumerate(hits):
            is_serve = h.get("kind") == "serve" or int(h.get("shot_in_rally", 1)) == 1
            if is_serve:
                probs = np.array([0.92, 0.03, 0.01, 0.02, 0.01, 0.01], dtype=np.float64)
            elif i % 2 == 0:
                probs = np.array([0.02, 0.08, 0.05, 0.56, 0.27, 0.02], dtype=np.float64)  # borderline loop/block
            else:
                probs = np.array([0.01, 0.05, 0.04, 0.84, 0.05, 0.01], dtype=np.float64)
            t_idx = int(np.argmax(probs))
            t_pred = IDX_TO_TECH[t_idx]
            scp_set = _conformal_scp_set(probs)
            wing_pred = "forehand" if (i % 2 == 0) else "backhand"
            pose_sum8 = np.array([0.12, 0.34, 0.18, 0.22 if t_pred == "loop" else 0.05, 0.0, 0.0, 0.88, 0.35], dtype=np.float32)
            out.append(
                {
                    "tech_pred": t_pred,
                    "tech_conf": float(probs[t_idx]),
                    "tech_probs": {IDX_TO_TECH[k]: round(float(probs[k]), 4) for k in range(6)},
                    "wing_pred": wing_pred,
                    "wing_conf": 0.89,
                    "wing_probs": {"forehand": 0.89 if wing_pred == "forehand" else 0.11, "backhand": 0.11 if wing_pred == "forehand" else 0.89},
                    "scp_set": scp_set,
                    "pose_sum8": pose_sum8,
                    "keypoints": np.zeros((16, 17, 3), dtype=np.float32),
                    "streams": {
                        "videomae_full_top1": t_pred,
                        "videomae_zoom_top1": t_pred,
                        "tempose_v2_top1": t_pred,
                        "ball_triad_top1": t_pred,
                    },
                }
            )
        if progress_cb:
            progress_cb(1.0)
        return out


@dataclass
class MatchPipelineResult:
    bundle: dict[str, Any]
    rallies: list[dict[str, Any]]
    stats: dict[str, Any]


def run_full_match_pipeline(
    *,
    video_path: Path,
    corners_px: list[list[float]],
    job_dir: Path,
    media_url_prefix: str,
    job_id: str,
    engine: Step3hGpuEngine | LightweightMockStrokeEngine | None = None,
    ball_tracker: BallTracker | None = None,
    max_strokes: int = 400,
    status_cb: Callable[[str, float, dict[str, Any]], None] | None = None,
) -> MatchPipelineResult:
    """
    Executes the full end-to-end pipeline on a real `.mp4` match recording:
      Stage 1: Probe metadata + 4-corner ITTF homography + Play-Zone spatial mask + optional audio peaks
      Stage 2: Constant-RAM dead-time trimmer -> active rally windows -> masked ball tracking -> metric hit slicing
      Stage 3: 16-frame 375ms clip extraction + Step 3h GPU 4-Stream SOTA + C1-C8 concepts + SCP 90% sets
      Stage 4: Write strip JPEGs, `result_bundle.json`, and `club_features.npz` (ready for LP-LoRA)
    """
    t0 = time.perf_counter()
    job_dir.mkdir(parents=True, exist_ok=True)
    strips_dir = job_dir / "strips"
    strips_dir.mkdir(parents=True, exist_ok=True)

    def _emit(stage: str, pct: float, extra: dict[str, Any] | None = None) -> None:
        if status_cb:
            status_cb(stage, round(float(pct), 1), extra or {})

    _emit("pass1_mask_trim", 5.0)
    meta = probe_video_metadata(video_path)
    fps = float(meta["fps"])
    n_frames = int(meta["n_frames"])
    h, w = int(meta["height"]), int(meta["width"])

    H_px_to_m, _ = compute_ittf_homography(corners_px)
    play_mask, play_poly = build_play_zone_mask((h, w), corners_px)
    audio_env, audio_ok = extract_highpass_audio_peaks(video_path, fps, n_frames)

    t_trim0 = time.perf_counter()
    active_windows = scan_active_rally_windows(
        video_path,
        play_mask,
        fps=fps,
        audio_env=audio_env if audio_ok else None,
        progress_cb=lambda p: _emit("pass1_mask_trim", 5.0 + 20.0 * p),
    )
    pass1_trim_s = round(time.perf_counter() - t_trim0, 2)
    active_frames = sum(b - a + 1 for a, b in active_windows)
    trimmed_pct = round(100.0 * (1.0 - active_frames / max(n_frames, 1)), 1)

    _emit("pass1_ball_track", 26.0, {"active_windows": len(active_windows), "dead_time_trimmed_pct": trimmed_pct})
    t_trk0 = time.perf_counter()
    tracker: BallTracker = ball_tracker or WasbBallTracker()
    ball_track = tracker.track_windows(
        video_path,
        active_windows,
        play_mask,
        fps=fps,
        progress_cb=lambda p: _emit("pass1_ball_track", 26.0 + 24.0 * p),
    )
    pass1_track_s = round(time.perf_counter() - t_trk0, 2)

    hits_raw = detect_gap_bridged_hits_metric(
        ball_track,
        H_px_to_m,
        fps=fps,
        audio_env=audio_env if audio_ok else None,
        require_table_corridor=True,
    )
    # If very quiet/short video had motion but zero reversal hits, fall back to active-window midpoint clip
    if not hits_raw and active_windows:
        mid_f = int(0.5 * (active_windows[0][0] + active_windows[0][1]))
        hits_raw = [{"frame": mid_f, "side": "left", "kind": "serve"}]

    hits_raw = hits_raw[:max_strokes]
    annotated_hits, rallies = group_hits_into_rallies(hits_raw, fps=fps)

    _emit(
        "pass2_gpu_sota",
        52.0,
        {"n_rallies": len(rallies), "n_strokes": len(annotated_hits), "tracker": tracker.name},
    )

    # Precompute undistorted 1:1 square active-player crop boxes for left & right sides
    crop_by_side = {
        "left": compute_active_player_square_crop((h, w), corners_px, "left"),
        "right": compute_active_player_square_crop((h, w), corners_px, "right"),
    }

    # Extract 16-frame 375ms undistorted square player clips + build 14-d ball triad features
    t_gpu0 = time.perf_counter()
    cap = cv2.VideoCapture(str(video_path))
    clips_uint8: list[np.ndarray] = []
    ball_feats_list: list[np.ndarray] = []
    zones_list: list[str | None] = []
    try:
        for i, hit in enumerate(annotated_hits):
            side = str(hit.get("side", "left"))
            clip_arr = extract_16frame_stroke_clip(
                cap,
                int(hit["frame"]),
                fps=fps,
                total_frames=max(n_frames, 1),
                crop_box=crop_by_side.get(side, crop_by_side["left"]),
            )
            clips_uint8.append(clip_arr)
            bf, zone_3x3 = build_ball_triad_feature_14(
                hit,
                annotated_hits[i - 1] if i > 0 else None,
                annotated_hits[i + 1] if i + 1 < len(annotated_hits) else None,
                ball_track,
                H_px_to_m,
                fps=fps,
            )
            ball_feats_list.append(bf)
            zones_list.append(zone_3x3)
    finally:
        cap.release()

    ball_feats = np.stack(ball_feats_list, axis=0) if ball_feats_list else np.zeros((0, 14), dtype=np.float32)

    stroke_engine = engine or Step3hGpuEngine()
    preds = stroke_engine.infer_clips(
        clips_uint8,
        annotated_hits,
        ball_feats,
        progress_cb=lambda p: _emit("pass2_gpu_sota", 55.0 + 38.0 * p),
    )

    sota_clips: list[dict[str, Any]] = []
    saved_kpts: list[np.ndarray] = []
    for i, (hit, pred, clip_arr, bf, zone_3x3) in enumerate(
        zip(annotated_hits, preds, clips_uint8, ball_feats, zones_list)
    ):
        clip_id = f"{job_id}_s{i+1:03d}_f{int(hit['frame'])}"
        strip_name = f"{clip_id}.jpg"
        save_strip_jpeg(clip_arr, strips_dir / strip_name)
        saved_kpts.append(pred["keypoints"])

        f_idx = int(hit["frame"])
        audio_ratio = float(audio_env[f_idx]) if (audio_ok and f_idx < len(audio_env)) else None
        concepts = compute_stroke_concepts(
            bf,
            pred["pose_sum8"],
            pred["scp_set"],
            pred["wing_pred"],
            pred["wing_conf"],
            homography_zone=zone_3x3,
            acoustic_brush_ratio=audio_ratio,
        )

        sota_clips.append(
            {
                "id": clip_id,
                "global_idx": i,
                "title": f"Rally #{hit['rally_id']} · Shot {hit['shot_in_rally']}/{hit['rally_len']} ({hit['timestamp_s']:.1f}s)",
                "video_id": video_path.name,
                "frame": f_idx,
                "player_side": hit["side"],
                "is_left_handed_video": False,
                "strip_url": f"{media_url_prefix}/strips/{strip_name}",
                "rally_id": hit["rally_id"],
                "shot_in_rally": hit["shot_in_rally"],
                "rally_len": hit["rally_len"],
                "timestamp_s": hit["timestamp_s"],
                "suggested_winner_side": hit["suggested_winner_side"],
                "ground_truth": {
                    "wing": pred["wing_pred"],
                    "technique": pred["tech_pred"],
                    "coarse_3way": COARSE_3WAY_MAP.get(pred["tech_pred"], "control_touch"),
                },
                "sota_prediction": {
                    "model_name": "Step 3h 4-Stream Dual-Crop SOTA (RTX 3090)",
                    "technique": pred["tech_pred"],
                    "technique_conf": round(pred["tech_conf"], 4),
                    "coarse_3way": COARSE_3WAY_MAP.get(pred["tech_pred"], "control_touch"),
                    "wing": pred["wing_pred"],
                    "wing_conf": round(pred["wing_conf"], 4),
                    "wing_confident_autotag": bool(pred["wing_conf"] >= 0.80 and concepts.c8_sensor_visible),
                    "tech_probs": pred["tech_probs"],
                    "wing_probs": pred["wing_probs"],
                    "conformal_scp90_set": pred["scp_set"],
                    "needs_coach_review": bool(len(pred["scp_set"]) >= 2 or pred["wing_conf"] < 0.80),
                    "stream_breakdown": pred["streams"],
                },
                "concepts": concept_to_dict(concepts),
            }
        )

    elapsed_s = round(time.perf_counter() - t0, 2)
    pass2_gpu_s = round(time.perf_counter() - t_gpu0, 2)
    bundle = {
        "schema_version": "stage8_full_match_sota_v1",
        "job_id": job_id,
        "video_name": video_path.name,
        "video_meta": {
            "fps": fps,
            "n_frames": n_frames,
            "width": w,
            "height": h,
            "duration_s": meta["duration_s"],
            "audio_available": audio_ok,
            "homography_calibrated": True,
            "play_zone_polygon_px": play_poly,
            "tracker": tracker.name,
            "dead_time_trimmed_pct": trimmed_pct,
            "pass1_trim_s": pass1_trim_s,
            "pass1_track_s": pass1_track_s,
            "pass2_gpu_s": pass2_gpu_s,
            "elapsed_s": elapsed_s,
        },
        "model_summary": {
            "name": "Step 3h 4-Stream Dual-Crop SOTA (Local RTX 3090)",
            "serve_acc_pct": 99.69,
            "wing_acc_pct": 92.57,
            "wing_visible_acc_pct": 93.04,
            "wing_selective_p80_acc_pct": 99.16,
            "wing_selective_p80_cov_pct": 74.0,
            "coarse_3way_acc_pct": 86.38,
            "tech6_acc_pct": 79.88,
            "joint12_acc_pct": 73.37,
            "scp90_q_threshold": SCP90_Q_THRESHOLD,
            "gpu_set_latency_s": f"{elapsed_s:.1f} s (measured)",
        },
        "rallies": rallies,
        "clips": sota_clips,
    }

    (job_dir / "result_bundle.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    if saved_kpts:
        np.savez_compressed(
            job_dir / "club_features.npz",
            keypoints=np.stack(saved_kpts, axis=0),
            ball_feats=ball_feats,
        )

    stats = {
        "elapsed_s": elapsed_s,
        "n_rallies": len(rallies),
        "n_strokes": len(sota_clips),
        "n_ambiguous": sum(1 for c in sota_clips if c["sota_prediction"]["needs_coach_review"]),
        "dead_time_trimmed_pct": trimmed_pct,
        "audio_available": audio_ok,
    }
    _emit("ready", 100.0, stats)
    return MatchPipelineResult(bundle=bundle, rallies=rallies, stats=stats)
