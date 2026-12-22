"""
Stage 4/5 Production FastAPI SOTA & Grounded Coaching XAI Backend
==================================================================
Clean-room MIT/Apache-2.0/BSD-3 API serving:
  - GET  /health                     : Liveness & Step 3h SOTA model metadata
  - GET  /api/v1/sota/clips          : Verified Step 3h Dual-Crop SOTA clips + C1-C8 concepts + SCP 90% sets
  - POST /api/v1/xai/brief           : Grounded 3-card Coaching Brief (EN/DE) verified by Deterministic Judge
  - POST /api/v1/xai/judge           : Standalone Grounding & Refusal-Alignment Judge (for custom/LLM drafts)
  - POST /api/v1/homography/calibrate: Apache-2.0 OpenCV 4-Corner ITTF (2.74m x 1.525m) Table Projection & 3x3 Zone
  - POST /api/v1/active-learning/export: Formats coach-confirmed labels for 50-stroke LP-LoRA club adaptation
  - GET  /api/v1/audits              : Recent persisted Grounding & Refusal Judge audit trail (Postgres / SQLite)
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
ML_SRC = ROOT / "ml" / "src"
for p in (str(ML_SRC), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from services.api import db
from services.api.video_jobs import VideoJobManager, get_jobs_root
from tt_epv.vision.raw_video_pass1 import build_play_zone_mask, get_table_net_line_px
from tt_epv.xai.grounding_refusal_judge import generate_grounded_coaching_brief, judge_coaching_brief

SOTA_MANIFEST_PATH = ROOT / "apps" / "web" / "public" / "models" / "sota_clips_manifest.json"
XAI_BENCHMARK_PATH = ROOT / "apps" / "web" / "public" / "models" / "stage4_xai_judge_benchmark.json"
job_manager = VideoJobManager()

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

@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.init_db()
    yield


app = FastAPI(
    title="Tischtennis SOTA & Grounded Coaching XAI API",
    version="0.3.0",
    description="Step 3h Dual-Crop SOTA, Biomechanical Concept Bottlenecks (C1-C8), Split Conformal Sets, 4-Corner ITTF Homography & Deterministic Grounding/Refusal Judge.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class StrokeBucketStats(BaseModel):
    n: int = Field(ge=0)
    won: int = Field(ge=0)
    ue: int = Field(ge=0)
    win_rate: float = Field(ge=0.0, le=1.0)
    ue_rate: float = Field(ge=0.0, le=1.0)
    conformal_ambiguous_rate: float = Field(default=0.0, ge=0.0, le=1.0)


class SensorFlags(BaseModel):
    homography_calibrated: bool = False
    audio_available: bool = False
    spin_rpm_available: bool = False
    off_camera_rate: float = Field(default=0.0, ge=0.0, le=1.0)


class EvidencePayload(BaseModel):
    stroke_buckets: dict[str, StrokeBucketStats]
    sensors: SensorFlags = Field(default_factory=SensorFlags)
    lang: str = Field(default="en")


class JudgeRequest(BaseModel):
    draft_text: str
    evidence: EvidencePayload


class HomographyRequest(BaseModel):
    corners_px: list[list[float]] = Field(min_length=4, max_length=4, description="4 clockwise table corners [[x,y], ...]")
    sample_point_px: list[float] | None = Field(default=None, description="Optional [x,y] ball bounce to map to ITTF 3x3 zone")


class ActiveLearningRecord(BaseModel):
    clip_id: str
    video_id: str
    frame: int
    player_side: str
    confirmed_wing: str
    confirmed_technique: str
    was_conformal_ambiguous: bool = False
    model_agreed: bool = True


class ActiveLearningExportRequest(BaseModel):
    coach_name: str = "Coach"
    camera_angle: str = "40deg_rear_corner"
    homography_corners_px: list[list[float]] | None = None
    records: list[ActiveLearningRecord]


class RegisterLocalVideoRequest(BaseModel):
    file_path: str = Field(min_length=3, description="Absolute local path to a .mp4 / .mov / .mkv match recording")


class AnalyzeVideoRequest(BaseModel):
    corners_px: list[list[float]] = Field(min_length=4, max_length=4, description="4 clockwise table corners [[x,y], ...]")
    max_strokes: int = Field(default=400, ge=1, le=1200)


class PlayZonePreviewRequest(BaseModel):
    width: int = Field(ge=64, le=7680)
    height: int = Field(ge=64, le=4320)
    corners_px: list[list[float]] = Field(min_length=4, max_length=4)


def _load_sota_bundle() -> dict[str, Any]:
    if not SOTA_MANIFEST_PATH.exists():
        raise HTTPException(status_code=503, detail="SOTA clips manifest not yet exported")
    return json.loads(SOTA_MANIFEST_PATH.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict[str, Any]:
    bundle = _load_sota_bundle() if SOTA_MANIFEST_PATH.exists() else {}
    bench = json.loads(XAI_BENCHMARK_PATH.read_text(encoding="utf-8")) if XAI_BENCHMARK_PATH.exists() else None
    db_status = db.init_db()
    return {
        "status": "ok",
        "service": "tt-sota-xai-api",
        "db": db_status,
        "gpu_backend": job_manager.backend.backend_name,
        "sota_model": bundle.get("model_summary", {}),
        "n_sota_clips": len(bundle.get("clips", [])),
        "xai_benchmark_summary": bench,
    }


@app.get("/api/v1/sota/clips")
def get_sota_clips() -> dict[str, Any]:
    return _load_sota_bundle()


@app.get("/api/v1/audits")
def get_recent_audits(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
    items = db.list_recent_audits(limit=limit)
    return {"count": len(items), "backend": db.get_db_status()["backend"], "audits": items}


@app.post("/api/v1/xai/brief")
def create_grounded_brief(payload: EvidencePayload) -> dict[str, Any]:
    ev_dict = payload.model_dump(exclude={"lang"})
    result = generate_grounded_coaching_brief(ev_dict, lang=payload.lang)
    jv = result.get("judge_verdict", {})
    prose = "\n".join(
        f"{c.get('title', '')}: {c.get('body', '')}" for c in result.get("cards", [])
    )
    audit_id = db.save_brief_audit(
        lang=payload.lang,
        passed=bool(jv.get("passed", False)),
        checked_numbers=int(jv.get("checked_numbers", 0)),
        ungrounded_count=len(jv.get("ungrounded_numbers", [])),
        violations=jv.get("violations", []),
        brief_prose=prose,
    )
    result["audit_id"] = audit_id
    return result


@app.post("/api/v1/xai/judge")
def run_grounding_judge(req: JudgeRequest) -> dict[str, Any]:
    ev_dict = req.evidence.model_dump(exclude={"lang"})
    v = judge_coaching_brief(req.draft_text, ev_dict)
    return {
        "passed": v.passed,
        "numeric_grounding_ok": v.numeric_grounding_ok,
        "sample_refusal_ok": v.sample_refusal_ok,
        "conformal_hedge_ok": v.conformal_hedge_ok,
        "sensor_refusal_ok": v.sensor_refusal_ok,
        "checked_numbers": v.checked_numbers,
        "ungrounded_numbers": v.ungrounded_numbers,
        "violations": [{"rule": x.rule, "severity": x.severity, "detail": x.detail} for x in v.violations],
    }


@app.post("/api/v1/homography/calibrate")
def calibrate_table_homography(req: HomographyRequest) -> dict[str, Any]:
    src = np.array(req.corners_px, dtype=np.float32)
    if src.shape != (4, 2):
        raise HTTPException(status_code=400, detail="corners_px must be shape (4, 2)")
    H = cv2.getPerspectiveTransform(src, ITTF_CORNERS_M)
    matrix_rounded = np.round(H, 6).tolist()
    calibration_id = db.save_homography(
        corners_px=req.corners_px,
        homography_matrix_3x3=matrix_rounded,
    )
    out: dict[str, Any] = {
        "calibration_id": calibration_id,
        "homography_matrix_3x3": matrix_rounded,
        "ittf_table_m": {"length_m": 2.74, "width_m": 1.525},
        "calibrated": True,
    }
    if req.sample_point_px is not None and len(req.sample_point_px) == 2:
        pt = np.array([[[float(req.sample_point_px[0]), float(req.sample_point_px[1])]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pt, H)[0, 0]
        xm, ym = float(mapped[0]), float(mapped[1])
        # Depth from net (|x| in [0, 1.37]): Short <0.55m, Half-Long 0.55-1.05m, Deep >1.05m
        ax = abs(xm)
        depth_lbl = "Short" if ax < 0.55 else ("Half-Long" if ax < 1.05 else "Long")
        lat_lbl = "FH_Side" if ym < -0.254 else ("Middle" if ym <= 0.254 else "BH_Side")
        out["projected_point"] = {
            "x_m": round(xm, 3),
            "y_m": round(ym, 3),
            "on_table": bool(-1.42 <= xm <= 1.42 and -0.80 <= ym <= 0.80),
            "zone_3x3": f"{depth_lbl}_{lat_lbl}",
        }
    return out


@app.post("/api/v1/active-learning/export")
def export_active_learning_dataset(req: ActiveLearningExportRequest) -> dict[str, Any]:
    ambiguous_count = sum(1 for r in req.records if r.was_conformal_ambiguous)
    corrected_count = sum(1 for r in req.records if not r.model_agreed)
    dumped = [r.model_dump() for r in req.records]
    persisted_count = db.save_active_learning_labels(records=dumped, exported_for_lp_lora=True)
    return {
        "schema": "tt_lp_lora_active_learning_v1",
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "coach_name": req.coach_name,
        "camera_angle": req.camera_angle,
        "homography_corners_px": req.homography_corners_px,
        "persisted_rows": persisted_count,
        "summary": {
            "total_labeled": len(req.records),
            "conformal_priority_samples": ambiguous_count,
            "coach_corrections": corrected_count,
            "ready_for_50_stroke_lp_lora": len(req.records) >= 50,
        },
        "records": dumped,
    }


@app.post("/api/v1/videos/upload")
async def upload_match_video(file: UploadFile = File(...)) -> dict[str, Any]:
    """Streams an uploaded .mp4/.mov video to disk in 1 MB chunks and extracts frame 0 for 4-corner calibration."""
    suffix = Path(file.filename or "match.mp4").suffix.lower()
    if suffix not in (".mp4", ".mov", ".mkv", ".avi", ".webm"):
        raise HTTPException(status_code=400, detail=f"Unsupported video format '{suffix}'. Use .mp4, .mov, or .mkv.")
    upload_dir = get_jobs_root() / "_uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    dst = upload_dir / f"{uuid.uuid4().hex[:10]}{suffix}"
    try:
        with dst.open("wb") as out_f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
        rec = job_manager.register_video_file(dst, display_name=file.filename or dst.name)
        return rec.to_status_dict(f"/api/v1/videos/{rec.job_id}/media")
    except ValueError as exc:
        dst.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/videos/register-local")
def register_local_match_video(req: RegisterLocalVideoRequest) -> dict[str, Any]:
    """Zero-copy registration for large 20–45 min local PC recordings on localhost."""
    p = Path(req.file_path.strip().strip('"'))
    if not p.exists() or not p.is_file():
        raise HTTPException(status_code=404, detail=f"Local video file not found: {p}")
    try:
        rec = job_manager.register_video_file(p)
        return rec.to_status_dict(f"/api/v1/videos/{rec.job_id}/media")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/videos/playzone-preview")
def preview_play_zone(req: PlayZonePreviewRequest) -> dict[str, Any]:
    """Computes the strict Play-Zone polygon + auto-oriented Net Line from 4 clicked table corners."""
    _, poly = build_play_zone_mask((req.height, req.width), req.corners_px)
    net_line_px, auto_rotated = get_table_net_line_px(req.corners_px)
    return {
        "play_zone_polygon_px": poly,
        "net_line_px": net_line_px,
        "auto_rotated_90": auto_rotated,
    }


@app.post("/api/v1/videos/{job_id}/analyze")
def start_match_analysis(job_id: str, req: AnalyzeVideoRequest) -> dict[str, Any]:
    """Saves 4-corner ITTF homography and launches the async Pass 1 + Step 3h GPU full-match pipeline."""
    job = job_manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Unknown job_id '{job_id}'")
    src = np.array(req.corners_px, dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, ITTF_CORNERS_M)
    cal_id = db.save_homography(
        corners_px=req.corners_px,
        homography_matrix_3x3=np.round(H, 6).tolist(),
        match_id=job_id,
    )
    media_prefix = f"/api/v1/videos/{job_id}/media"
    rec = job_manager.start_analysis(job_id, req.corners_px, media_prefix=media_prefix, max_strokes=req.max_strokes)
    status = rec.to_status_dict(media_prefix)
    status["calibration_id"] = cal_id
    return status


@app.get("/api/v1/videos/{job_id}/status")
def get_match_analysis_status(job_id: str) -> dict[str, Any]:
    rec = job_manager.get(job_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Unknown job_id '{job_id}'")
    return rec.to_status_dict(f"/api/v1/videos/{job_id}/media")


@app.get("/api/v1/videos/{job_id}/result")
def get_match_analysis_result(job_id: str) -> dict[str, Any]:
    try:
        return job_manager.load_result(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/v1/videos/{job_id}/media/{rel_path:path}")
def serve_job_media(job_id: str, rel_path: str) -> FileResponse:
    rec = job_manager.get(job_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Unknown job_id '{job_id}'")
    base = rec.job_dir.resolve()
    target = (base / rel_path).resolve()
    if not str(target).startswith(str(base)) or not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Media asset not found")
    return FileResponse(target)
