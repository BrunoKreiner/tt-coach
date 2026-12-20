"""
Stage 8 Async Full-Match Video Job Manager & Swappable GPU Backend
==================================================================
Supports:
  - Phase 1 (`LocalRtx3090Backend`): Runs Pass 1 + Step 3h GPU inference locally
    on a single-worker queue (zero VRAM contention, zero cloud cost).
  - Phase 2 (`RemoteServerlessBackend`): Drop-in adapter for Modal / RunPod
    serverless GPU (`TT_GPU_BACKEND=modal`) so live gym phone uploads work
    even when the home PC has no Wi-Fi.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import cv2

from tt_epv.vision.gpu_match_pipeline import (
    LightweightMockStrokeEngine,
    Step3hGpuEngine,
    run_full_match_pipeline,
)
from tt_epv.vision.raw_video_pass1 import build_play_zone_mask, probe_video_metadata

ROOT = Path(__file__).resolve().parents[2]


def get_jobs_root() -> Path:
    explicit = os.environ.get("TT_JOBS_DIR", "").strip()
    if explicit:
        p = Path(explicit)
        p.mkdir(parents=True, exist_ok=True)
        return p
    local_tmp = ROOT / ".tmp" / "jobs"
    try:
        local_tmp.mkdir(parents=True, exist_ok=True)
        return local_tmp
    except OSError:
        p = Path(tempfile.gettempdir()) / "tt_jobs"
        p.mkdir(parents=True, exist_ok=True)
        return p


@dataclass
class VideoJobRecord:
    job_id: str
    video_path: Path
    video_name: str
    job_dir: Path
    fps: float
    n_frames: int
    width: int
    height: int
    duration_s: float
    stage: str = "registered"
    progress_pct: float = 0.0
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    corners_px: list[list[float]] | None = None
    play_zone_polygon_px: list[list[int]] | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_status_dict(self, media_prefix: str) -> dict[str, Any]:
        elapsed = (
            round((self.finished_at or time.time()) - self.started_at, 1)
            if self.started_at is not None
            else 0.0
        )
        return {
            "job_id": self.job_id,
            "video_name": self.video_name,
            "stage": self.stage,
            "progress_pct": self.progress_pct,
            "elapsed_s": elapsed,
            "error": self.error,
            "video_meta": {
                "fps": self.fps,
                "n_frames": self.n_frames,
                "width": self.width,
                "height": self.height,
                "duration_s": self.duration_s,
            },
            "frame0_url": f"{media_prefix}/frame0.jpg",
            "play_zone_polygon_px": self.play_zone_polygon_px,
            **self.meta,
        }


class VideoAnalysisBackend(Protocol):
    backend_name: str

    def submit(self, job: VideoJobRecord, corners_px: list[list[float]], media_prefix: str, max_strokes: int) -> None:
        ...


class LocalRtx3090Backend:
    """Single-worker GPU queue on local RTX 3090 (or mock engine in CI tests)."""

    backend_name = "local_rtx3090"

    def __init__(self, engine: Step3hGpuEngine | LightweightMockStrokeEngine | None = None) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tt-gpu")
        self._engine = engine

    def _resolve_engine(self) -> Step3hGpuEngine | LightweightMockStrokeEngine:
        if self._engine is not None:
            return self._engine
        if os.environ.get("TT_MOCK_GPU_ENGINE", "").strip() in ("1", "true", "yes"):
            self._engine = LightweightMockStrokeEngine()
        else:
            self._engine = Step3hGpuEngine()
        return self._engine

    def submit(self, job: VideoJobRecord, corners_px: list[list[float]], media_prefix: str, max_strokes: int) -> None:
        job.stage = "queued"
        job.progress_pct = 2.0
        job.started_at = time.time()
        job.error = None

        def _worker() -> None:
            try:
                def _on_status(stage: str, pct: float, extra: dict[str, Any]) -> None:
                    job.stage = stage
                    job.progress_pct = pct
                    job.meta.update(extra)

                run_full_match_pipeline(
                    video_path=job.video_path,
                    corners_px=corners_px,
                    job_dir=job.job_dir,
                    media_url_prefix=media_prefix,
                    job_id=job.job_id,
                    engine=self._resolve_engine(),
                    max_strokes=max_strokes,
                    status_cb=_on_status,
                )
                job.stage = "ready"
                job.progress_pct = 100.0
                job.finished_at = time.time()
            except Exception as exc:
                job.stage = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
                job.finished_at = time.time()

        self._executor.submit(_worker)


class RemoteServerlessBackend:
    """
    Phase 2 Drop-in Adapter for Serverless Cloud GPU (Modal / RunPod).
    Activated via `TT_GPU_BACKEND=modal` + `TT_MODAL_ENDPOINT_URL`.
    """

    backend_name = "remote_serverless_gpu"

    def __init__(self, endpoint_url: str) -> None:
        self.endpoint_url = endpoint_url

    def submit(self, job: VideoJobRecord, corners_px: list[list[float]], media_prefix: str, max_strokes: int) -> None:
        job.stage = "failed"
        job.error = (
            f"Remote serverless endpoint '{self.endpoint_url}' is configured as Phase 2 adapter stub. "
            "Deploy the Modal/RunPod worker or unset TT_GPU_BACKEND to run on local RTX 3090."
        )
        job.finished_at = time.time()


class VideoJobManager:
    """Thread-safe registry for uploaded / local-path match video jobs."""

    def __init__(self, backend: VideoAnalysisBackend | None = None) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, VideoJobRecord] = {}
        if backend is not None:
            self.backend = backend
        elif os.environ.get("TT_GPU_BACKEND", "").strip().lower() == "modal":
            self.backend = RemoteServerlessBackend(os.environ.get("TT_MODAL_ENDPOINT_URL", ""))
        else:
            self.backend = LocalRtx3090Backend()

    def register_video_file(self, video_path: Path, display_name: str | None = None) -> VideoJobRecord:
        if not video_path.exists() or not video_path.is_file():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        meta = probe_video_metadata(video_path)
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        job_dir = get_jobs_root() / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        # Save native-resolution frame0.jpg for exact 1:1 pixel 4-corner clicking
        cv2.imwrite(str(job_dir / "frame0.jpg"), meta["frame0"], [int(cv2.IMWRITE_JPEG_QUALITY), 88])

        rec = VideoJobRecord(
            job_id=job_id,
            video_path=video_path.resolve(),
            video_name=display_name or video_path.name,
            job_dir=job_dir,
            fps=float(meta["fps"]),
            n_frames=int(meta["n_frames"]),
            width=int(meta["width"]),
            height=int(meta["height"]),
            duration_s=float(meta["duration_s"]),
        )
        with self._lock:
            self._jobs[job_id] = rec
        return rec

    def get(self, job_id: str) -> VideoJobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def start_analysis(
        self,
        job_id: str,
        corners_px: list[list[float]],
        media_prefix: str,
        max_strokes: int = 400,
    ) -> VideoJobRecord:
        job = self.get(job_id)
        if job is None:
            raise KeyError(f"Unknown job_id: {job_id}")
        _, poly = build_play_zone_mask((job.height, job.width), corners_px)
        job.corners_px = corners_px
        job.play_zone_polygon_px = poly
        self.backend.submit(job, corners_px, media_prefix, max_strokes)
        return job

    def load_result(self, job_id: str) -> dict[str, Any]:
        job = self.get(job_id)
        if job is None:
            raise KeyError(f"Unknown job_id: {job_id}")
        res_path = job.job_dir / "result_bundle.json"
        if not res_path.exists():
            raise FileNotFoundError(f"Job '{job_id}' result is not ready yet (stage={job.stage})")
        return json.loads(res_path.read_text(encoding="utf-8"))
