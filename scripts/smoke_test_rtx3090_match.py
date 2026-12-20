"""
Real RTX 3090 End-to-End Match Pipeline Smoke Test
==================================================
Synthesizes a 60 fps two-table gym `.mp4` and runs the REAL `Step3hGpuEngine`
(FasterRCNN-MNv3 + ViTPose-Base + VideoMAE Full + VideoMAE Player-Zoom +
3-seed TemPose-TT v2 + C1-C8 + SCP 90%) on CUDA to verify checkpoints, tensor
shapes, peak VRAM, and end-to-end wall-clock latency.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
ML_SRC = ROOT / "ml" / "src"
for p in (str(ML_SRC), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from ml.tests.test_stage8_full_match_pipeline import _create_synthetic_two_table_mp4
from tt_epv.vision.gpu_match_pipeline import Step3hGpuEngine, run_full_match_pipeline


def main() -> None:
    print(f"CUDA available: {torch.cuda.is_available()} | Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    with tempfile.TemporaryDirectory(dir=str(ROOT / ".tmp")) as td:
        td_p = Path(td)
        mp4 = td_p / "rtx3090_smoke_two_table.mp4"
        corners = _create_synthetic_two_table_mp4(mp4, fps=60.0, n_frames=120)
        engine = Step3hGpuEngine()
        res = run_full_match_pipeline(
            video_path=mp4,
            corners_px=corners,
            job_dir=td_p / "job_out",
            media_url_prefix="/api/v1/videos/smoke/media",
            job_id="smoke_rtx3090",
            engine=engine,
        )
        peak_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
        summary = {
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "peak_vram_gb": peak_gb,
            "stats": res.stats,
            "n_clips_output": len(res.bundle["clips"]),
            "sample_clip_0": {
                "title": res.bundle["clips"][0]["title"],
                "wing": res.bundle["clips"][0]["sota_prediction"]["wing"],
                "technique": res.bundle["clips"][0]["sota_prediction"]["technique"],
                "conformal_set": res.bundle["clips"][0]["sota_prediction"]["conformal_scp90_set"],
                "c5_zone": res.bundle["clips"][0]["concepts"]["c5_table_3x3_zone"],
                "c5_calibrated": res.bundle["clips"][0]["concepts"]["c5_homography_calibrated"],
            },
        }
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
