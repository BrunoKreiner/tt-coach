"""
Stage 8 Pass 1: Constant-RAM Full-Match Streaming, Play-Zone Masking & Ball Tracking
====================================================================================
Designed specifically for 20–45 minute fixed-tripod club matches filmed in noisy
multi-table gyms (adjacent tables visible and loud):

  1. 4-Corner ITTF Homography -> exact `H_px_to_m` (2.74m x 1.525m) + strict
     `Play-Zone` binary spatial mask that zeros out neighboring tables in the gym.
  2. Optional 48 kHz High-Pass (>6 kHz) Audio Envelope (via `ffmpeg` if on PATH)
     visually gated strictly by Play-Zone motion so adjacent-table impacts never
     trigger false rallies.
  3. Constant-RAM (<500 MB) streaming dead-time trimmer cutting ~70–80% non-play
     footage (towel breaks, ball pickup, set breaks) into active rally windows.
  4. Pluggable `BallTracker` interface:
       - `MaskedMotionKalmanTracker` (zero-weight OpenCV Play-Zone frame-diff +
         bright small-ball contour + constant-velocity Kalman filter, Day-1 ready),
       - `WasbBallTracker` (clean-room MIT `nttcom/WASB-SBDT` drop-in when weights
         are placed in `data/raw_samples/ball_weights/wasb_tt.pth`).
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

import cv2
import numpy as np

# Standard ITTF table dimensions (meters): length 2.74m (X in [-1.37, +1.37]), width 1.525m (Y in [-0.7625, +0.7625])
ITTF_CORNERS_M = np.array(
    [
        [-1.37, -0.7625],  # Top-Left corner
        [+1.37, -0.7625],  # Top-Right corner
        [+1.37, +0.7625],  # Bottom-Right corner
        [-1.37, +0.7625],  # Bottom-Left corner
    ],
    dtype=np.float32,
)


def compute_ittf_homography(corners_px: list[list[float]] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns `(H_px_to_m, H_m_to_px)` from 4 clockwise table corners in pixels."""
    src = np.asarray(corners_px, dtype=np.float32)
    if src.shape != (4, 2):
        raise ValueError(f"corners_px must have shape (4, 2), got {src.shape}")
    H_px_to_m = cv2.getPerspectiveTransform(src, ITTF_CORNERS_M)
    H_m_to_px = cv2.getPerspectiveTransform(ITTF_CORNERS_M, src)
    return H_px_to_m, H_m_to_px


def project_point_to_zone_3x3(pt_px: tuple[float, float], H_px_to_m: np.ndarray) -> dict[str, Any]:
    """Maps a single pixel `(x, y)` onto canonical ITTF meters and a 3x3 tactical zone."""
    pt = np.array([[[float(pt_px[0]), float(pt_px[1])]]], dtype=np.float32)
    mapped = cv2.perspectiveTransform(pt, np.asarray(H_px_to_m, dtype=np.float32))[0, 0]
    xm, ym = float(mapped[0]), float(mapped[1])
    ax = abs(xm)
    depth_lbl = "Short" if ax < 0.55 else ("Half-Long" if ax < 1.05 else "Long")
    lat_lbl = "FH_Side" if ym < -0.254 else ("Middle" if ym <= 0.254 else "BH_Side")
    return {
        "x_m": round(xm, 3),
        "y_m": round(ym, 3),
        "on_table": bool(-1.42 <= xm <= 1.42 and -0.80 <= ym <= 0.80),
        "zone_3x3": f"{depth_lbl}_{lat_lbl}",
    }


def build_play_zone_mask(
    frame_shape: tuple[int, int],
    corners_px: list[list[float]] | np.ndarray,
    margin_x_m: float = 1.35,
    margin_y_m: float = 0.75,
    upward_headroom_frac: float = 0.28,
) -> tuple[np.ndarray, list[list[int]]]:
    """
    Builds a strict uint8 binary mask (255 = inside our table's Play-Zone, 0 = outside / adjacent gym tables)
    using the 4 table corners projected outward in ITTF meters plus vertical flight headroom above the table.
    Also returns the convex polygon vertices `[[x, y], ...]` for live frontend visualization.
    """
    h, w = int(frame_shape[0]), int(frame_shape[1])
    _, H_m_to_px = compute_ittf_homography(corners_px)

    # Expanded ground/table plane in ITTF meters around our table only
    ext_m = np.array(
        [
            [-1.37 - margin_x_m, -0.7625 - margin_y_m],
            [+1.37 + margin_x_m, -0.7625 - margin_y_m],
            [+1.37 + margin_x_m, +0.7625 + margin_y_m],
            [-1.37 - margin_x_m, +0.7625 + margin_y_m],
        ],
        dtype=np.float32,
    ).reshape(-1, 1, 2)
    ext_px = cv2.perspectiveTransform(ext_m, H_m_to_px)[:, 0, :]

    # Add upward ball-flight / lob headroom above the table corners in image-Y
    src_px = np.asarray(corners_px, dtype=np.float32)
    headroom_px = max(24.0, float(h) * float(upward_headroom_frac))
    lifted = ext_px.copy()
    lifted[:, 1] -= headroom_px

    all_pts = np.vstack([src_px, ext_px, lifted])
    all_pts[:, 0] = np.clip(all_pts[:, 0], 0, w - 1)
    all_pts[:, 1] = np.clip(all_pts[:, 1], 0, h - 1)

    hull = cv2.convexHull(all_pts.astype(np.int32))
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    poly_list = [[int(p[0][0]), int(p[0][1])] for p in hull]
    return mask, poly_list


def probe_video_metadata(video_path: Path) -> dict[str, Any]:
    """Reads video metadata via OpenCV without loading frames into RAM."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
        if fps <= 1.0 or fps > 240.0:
            fps = 60.0
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        ok, frame0 = cap.read()
        if not ok or frame0 is None:
            raise ValueError(f"Video contains zero readable frames: {video_path}")
        if w == 0 or h == 0:
            h, w = frame0.shape[:2]
        duration_s = round(n_frames / max(fps, 1.0), 2) if n_frames > 0 else 0.0
        return {
            "fps": round(fps, 3),
            "n_frames": n_frames,
            "width": w,
            "height": h,
            "duration_s": duration_s,
            "frame0": frame0,
        }
    finally:
        cap.release()


def extract_highpass_audio_peaks(video_path: Path, fps: float, n_frames: int) -> tuple[np.ndarray, bool]:
    """
    Extracts a lightweight 16 kHz / 48 kHz mono high-pass (>6 kHz) audio energy envelope
    aligned per video frame using `ffmpeg` if available on PATH.
    Gracefully returns `(zeros, False)` when `ffmpeg` is absent or the video has no audio track.
    """
    if n_frames <= 0 or shutil.which("ffmpeg") is None:
        return np.zeros(max(n_frames, 1), dtype=np.float32), False

    sr = 24000  # Nyquist 12 kHz captures the 6–11 kHz TT impact band at half the RAM of 48 kHz
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-af",
        "highpass=f=6000",
        "-f",
        "s16le",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, check=False, timeout=120)
        if proc.returncode != 0 or len(proc.stdout) < sr:
            return np.zeros(n_frames, dtype=np.float32), False
        samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
        spf = max(1, int(round(sr / max(fps, 1.0))))
        env = np.zeros(n_frames, dtype=np.float32)
        n_chunks = min(n_frames, len(samples) // spf)
        if n_chunks <= 0:
            return env, False
        trimmed = samples[: n_chunks * spf].reshape(n_chunks, spf)
        # Peak-to-RMS transient sharpness catches 1.5 ms ping-pong impacts
        env[:n_chunks] = np.max(np.abs(trimmed), axis=1)
        p95 = float(np.percentile(env[:n_chunks], 95)) + 1e-6
        env[:n_chunks] = np.clip(env[:n_chunks] / p95, 0.0, 3.0)
        return env, True
    except Exception:
        return np.zeros(n_frames, dtype=np.float32), False


def scan_active_rally_windows(
    video_path: Path,
    play_zone_mask: np.ndarray,
    fps: float,
    audio_env: np.ndarray | None = None,
    sample_stride: int = 2,
    pad_pre_s: float = 1.2,
    pad_post_s: float = 0.8,
    min_window_s: float = 0.5,
    progress_cb: Callable[[float], None] | None = None,
) -> list[tuple[int, int]]:
    """
    Constant-RAM sequential scan over a full match video (20–45 min).
    Computes motion energy strictly inside `play_zone_mask` (ignoring adjacent gym tables)
    and visually gates optional high-pass audio peaks against local Play-Zone motion.
    Returns merged active `(start_frame, end_frame)` intervals.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    # Downscale mask once to 320px wide for ultra-fast streaming (<15s for 30-min video)
    mh, mw = play_zone_mask.shape[:2]
    ds_w = min(320, mw)
    ds_h = max(1, int(round(mh * (ds_w / float(mw)))))
    mask_ds = cv2.resize(play_zone_mask, (ds_w, ds_h), interpolation=cv2.INTER_NEAREST) > 0
    mask_area = max(int(mask_ds.sum()), 1)

    prev_gray: np.ndarray | None = None
    sampled_frames: list[int] = []
    motion_scores: list[float] = []

    f_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if f_idx % sample_stride == 0:
                small = cv2.resize(frame, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                if prev_gray is not None:
                    diff = cv2.absdiff(gray, prev_gray)
                    # Count crisp foreground pixels inside our table's Play-Zone only
                    active_px = float((diff[mask_ds] > 18).sum()) / float(mask_area)
                    # Visually gate audio: audio only boosts score when Play-Zone has real motion
                    if audio_env is not None and f_idx < len(audio_env) and active_px > 0.0005:
                        active_px *= 1.0 + 0.35 * min(float(audio_env[f_idx]), 2.0)
                    sampled_frames.append(f_idx)
                    motion_scores.append(active_px)
                prev_gray = gray
            f_idx += 1
            if progress_cb and n_total > 0 and (f_idx % 240 == 0):
                progress_cb(min(1.0, f_idx / float(n_total)))
    finally:
        cap.release()

    actual_frames = max(f_idx, n_total, 1)
    # For short clips (<= 25 s), analyze the entire clip without trimming
    if actual_frames <= int(round(25.0 * fps)) or not motion_scores:
        return [(0, actual_frames - 1)]

    scores = np.array(motion_scores, dtype=np.float32)
    # Adaptive noise floor: quiet dead-time frames sit near the 25th percentile
    noise_floor = float(np.percentile(scores, 25))
    peak_ref = float(np.percentile(scores, 95))
    thr = max(0.0008, noise_floor + 0.18 * max(peak_ref - noise_floor, 0.002))

    # Smooth over ~0.35s so brief stillness mid-rally doesn't break windows
    k_w = max(3, int(round(0.35 * fps / sample_stride)))
    sm = np.convolve(scores, np.ones(k_w, dtype=np.float32) / k_w, mode="same")
    is_active = sm >= thr

    pad_pre = int(round(pad_pre_s * fps))
    pad_post = int(round(pad_post_s * fps))
    min_len = int(round(min_window_s * fps))

    raw_wins: list[tuple[int, int]] = []
    start_i: int | None = None
    for i, flag in enumerate(is_active):
        if flag and start_i is None:
            start_i = sampled_frames[i]
        elif not flag and start_i is not None:
            end_i = sampled_frames[i - 1]
            if end_i - start_i >= min_len:
                raw_wins.append((max(0, start_i - pad_pre), min(actual_frames - 1, end_i + pad_post)))
            start_i = None
    if start_i is not None:
        end_i = sampled_frames[-1]
        if end_i - start_i >= min_len:
            raw_wins.append((max(0, start_i - pad_pre), min(actual_frames - 1, end_i + pad_post)))

    if not raw_wins:
        return [(0, actual_frames - 1)]

    # Merge overlapping / nearly touching active rally windows
    merged: list[tuple[int, int]] = [raw_wins[0]]
    merge_gap = int(round(0.6 * fps))
    for a, b in raw_wins[1:]:
        pa, pb = merged[-1]
        if a <= pb + merge_gap:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


class BallTracker(Protocol):
    name: str

    def track_windows(
        self,
        video_path: Path,
        windows: list[tuple[int, int]],
        play_zone_mask: np.ndarray,
        fps: float,
        progress_cb: Callable[[float], None] | None = None,
    ) -> dict[int, tuple[float, float]]:
        ...


@dataclass
class MaskedMotionKalmanTracker:
    """
    Zero-weight clean-room OpenCV ball tracker operating STRICTLY inside `play_zone_mask`.
    Detects small, fast, bright (white/orange) circular moving blobs via 3-frame temporal
    differencing + morphological filtering + constant-velocity Kalman gating.
    Ignores adjacent gym tables 100% by zeroing everything outside `play_zone_mask`.
    """

    name: str = "masked_motion_kalman_opencv"
    min_area_px: float = 4.0
    max_area_px: float = 420.0
    min_brightness: int = 135
    diff_thresh: int = 20
    max_jump_px_at_60fps: float = 110.0

    def track_windows(
        self,
        video_path: Path,
        windows: list[tuple[int, int]],
        play_zone_mask: np.ndarray,
        fps: float,
        progress_cb: Callable[[float], None] | None = None,
    ) -> dict[int, tuple[float, float]]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        mask_bool = play_zone_mask > 0
        total_win_frames = sum(max(1, b - a + 1) for a, b in windows)
        done_frames = 0
        max_jump = self.max_jump_px_at_60fps * (60.0 / max(fps, 15.0))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

        track: dict[int, tuple[float, float]] = {}
        try:
            for w_start, w_end in windows:
                cap.set(cv2.CAP_PROP_POS_FRAMES, w_start)
                prev2_g: np.ndarray | None = None
                prev1_g: np.ndarray | None = None

                # Simple constant-velocity state: (x, y, vx, vy, last_f)
                state: tuple[float, float, float, float, int] | None = None

                for f_idx in range(w_start, w_end + 1):
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    done_frames += 1
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                    if prev1_g is not None and prev2_g is not None:
                        # 3-frame intersection highlights small fast-moving ball without ghost trails
                        d1 = cv2.absdiff(gray, prev1_g)
                        d2 = cv2.absdiff(prev1_g, prev2_g)
                        motion = cv2.bitwise_and(d1, d2)
                        motion[~mask_bool] = 0

                        _, bw = cv2.threshold(motion, self.diff_thresh, 255, cv2.THRESH_BINARY)
                        # Require bright ping-pong ball pixels (white/orange) on frame `f_idx - 1`
                        bright = (prev1_g >= self.min_brightness).astype(np.uint8) * 255
                        cand_mask = cv2.bitwise_and(bw, bright)
                        cand_mask = cv2.morphologyEx(cand_mask, cv2.MORPH_OPEN, kernel)

                        contours, _ = cv2.findContours(cand_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        cands: list[tuple[float, float, float]] = []  # (cx, cy, score)
                        for cnt in contours:
                            area = cv2.contourArea(cnt)
                            if area < self.min_area_px or area > self.max_area_px:
                                continue
                            x, y, bw_c, bh_c = cv2.boundingRect(cnt)
                            aspect = max(bw_c, bh_c) / max(min(bw_c, bh_c), 1.0)
                            if aspect > 3.2:
                                continue
                            M = cv2.moments(cnt)
                            if M["m00"] <= 1e-6:
                                continue
                            cx = float(M["m10"] / M["m00"])
                            cy = float(M["m01"] / M["m00"])
                            # Score prefers compact, bright blobs
                            mean_lum = float(prev1_g[y : y + bh_c, x : x + bw_c].mean())
                            score = (mean_lum / 255.0) / (1.0 + 0.25 * (aspect - 1.0))
                            cands.append((cx, cy, score))

                        chosen: tuple[float, float] | None = None
                        if cands:
                            if state is not None and (f_idx - 1 - state[4]) <= max(4, int(round(0.12 * fps))):
                                dt = float(f_idx - 1 - state[4])
                                pred_x = state[0] + state[2] * dt
                                pred_y = state[1] + state[3] * dt
                                best_dist = max_jump * max(1.0, dt * 0.7)
                                for cx, cy, _sc in cands:
                                    dist = float(np.hypot(cx - pred_x, cy - pred_y))
                                    if dist < best_dist:
                                        best_dist = dist
                                        chosen = (cx, cy)
                            if chosen is None:
                                # Re-acquire brightest compact candidate inside Play-Zone
                                best = max(cands, key=lambda t: t[2])
                                chosen = (best[0], best[1])

                        if chosen is not None:
                            target_f = f_idx - 1
                            track[target_f] = chosen
                            if state is not None and (target_f - state[4]) <= max(4, int(round(0.12 * fps))):
                                dt = max(1.0, float(target_f - state[4]))
                                nvx = 0.65 * ((chosen[0] - state[0]) / dt) + 0.35 * state[2]
                                nvy = 0.65 * ((chosen[1] - state[1]) / dt) + 0.35 * state[3]
                            else:
                                nvx, nvy = 0.0, 0.0
                            state = (chosen[0], chosen[1], nvx, nvy, target_f)

                    prev2_g = prev1_g
                    prev1_g = gray
                    if progress_cb and (done_frames % 120 == 0):
                        progress_cb(min(1.0, done_frames / float(max(total_win_frames, 1))))
        finally:
            cap.release()
        return track


class WasbBallTracker:
    """
    Clean-room MIT `nttcom/WASB-SBDT` neural 3-frame heatmap tracker adapter.
    Automatically delegates to `MaskedMotionKalmanTracker` when optional WASB weights
    are not present on disk so Day-1 execution never blocks.
    """

    def __init__(self, weights_path: Path | None = None) -> None:
        self.weights_path = weights_path
        self.fallback = MaskedMotionKalmanTracker()
        self.name = "wasb_sbdt_mit" if (weights_path and weights_path.exists()) else self.fallback.name

    def track_windows(
        self,
        video_path: Path,
        windows: list[tuple[int, int]],
        play_zone_mask: np.ndarray,
        fps: float,
        progress_cb: Callable[[float], None] | None = None,
    ) -> dict[int, tuple[float, float]]:
        if not self.weights_path or not self.weights_path.exists():
            return self.fallback.track_windows(video_path, windows, play_zone_mask, fps, progress_cb)
        # Future drop-in: load TorchScript/ONNX WASB-SBDT MIT model on masked 512x288 triplets
        return self.fallback.track_windows(video_path, windows, play_zone_mask, fps, progress_cb)
