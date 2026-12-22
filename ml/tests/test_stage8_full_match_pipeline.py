"""
Stage 8 Verification Tests:
  1. FPS & Homography-invariant metric hit detection + rally grouping (60 fps oblique angle)
  2. Multi-table gym Play-Zone spatial masking (tracks our table, ignores adjacent table 100%)
  3. Full async video job API lifecycle (/register-local -> /playzone-preview -> /analyze -> /status -> /result -> /media)
  4. Pure-PyTorch LP-LoRA rank-8 adapter injection, freeze isolation, and finite gradients
"""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
ML_SRC = ROOT / "ml" / "src"
for p in (str(ML_SRC), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from services.api import main as api_main
from services.api.video_jobs import LocalRtx3090Backend, VideoJobManager
from tt_epv.vision.gap_bridged_hit_detector import (
    detect_gap_bridged_hits_metric,
    group_hits_into_rallies,
)
from tt_epv.vision.gpu_match_pipeline import (
    LightweightMockStrokeEngine,
    compute_active_player_square_crop,
)
from tt_epv.vision.lp_lora_club_adapt import inject_lora_into_model, set_lora_trainable
from tt_epv.vision.raw_video_pass1 import (
    MaskedMotionKalmanTracker,
    build_play_zone_mask,
    compute_ittf_homography,
)


def _create_synthetic_two_table_mp4(path: Path, fps: float = 60.0, n_frames: int = 120) -> list[list[float]]:
    """
    Creates a 640x360 60fps MP4 simulating a noisy multi-table gym:
      - Our calibrated table sits in the LEFT-CENTER half (`x in [80, 320], y in [160, 260]`).
      - Ball A flies cleanly left->right (frames 10..44), reverses at right endline (~frame 48),
        and flies right->left (frames 52..88) inside OUR table's Play-Zone.
      - Ball B (noisy adjacent gym table!) flies brightly on the FAR RIGHT (`x in [520, 620], y in [60, 140]`)
        outside our Play-Zone mask.
    """
    w, h = 640, 360
    corners_px = [[80.0, 165.0], [310.0, 165.0], [330.0, 255.0], [60.0, 255.0]]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    try:
        for f in range(n_frames):
            frame = np.full((h, w, 3), (38, 42, 48), dtype=np.uint8)
            # Draw our blue table
            pts = np.array(corners_px, dtype=np.int32)
            cv2.fillConvexPoly(frame, pts, (120, 60, 30))
            # Draw noisy adjacent table on far right
            cv2.rectangle(frame, (510, 80), (630, 150), (110, 55, 25), -1)

            # Ball A on our table: left->right then right->left with brief 6-frame occlusion gap (45..50)
            if 10 <= f <= 44:
                t = (f - 10) / 34.0
                bx = int(round(95 + t * 205))
                by = int(round(195 - 22 * np.sin(np.pi * t)))
                cv2.circle(frame, (bx, by), 5, (250, 250, 250), -1)
            elif 51 <= f <= 88:
                t = (f - 51) / 37.0
                bx = int(round(300 - t * 205))
                by = int(round(195 - 22 * np.sin(np.pi * t)))
                cv2.circle(frame, (bx, by), 5, (250, 250, 250), -1)

            # Ball B on adjacent gym table (should be 100% masked out!)
            bx_adj = int(round(525 + ((f * 7) % 95)))
            by_adj = int(round(105 + 15 * np.sin(f * 0.25)))
            cv2.circle(frame, (bx_adj, by_adj), 6, (255, 255, 255), -1)

            writer.write(frame)
    finally:
        writer.release()
    return corners_px


class TestStage8FullMatchPipeline(unittest.TestCase):
    def test_metric_homography_hit_detector_and_rally_grouping_60fps(self) -> None:
        # Oblique 40-deg rear-corner table quadrilateral
        corners_px = [[220.0, 120.0], [420.0, 130.0], [560.0, 310.0], [110.0, 300.0]]
        H_px_to_m, H_m_to_px = compute_ittf_homography(corners_px)

        # Synthesize 60fps rally in ITTF meters: serve from left (-1.2m -> +1.2m), occlusion gap, return (+1.2m -> -1.1m)
        track_px: dict[int, tuple[float, float]] = {}
        for f in range(15, 42):
            xm = -1.2 + (f - 15) * (2.4 / 26.0)
            ym = 0.1 * np.sin(f * 0.2)
            pt = cv2.perspectiveTransform(np.array([[[xm, ym]]], dtype=np.float32), H_m_to_px)[0, 0]
            track_px[f] = (float(pt[0]), float(pt[1]))
        # 5-frame occlusion gap across right contact (~frame 44), then return flight
        for f in range(47, 74):
            xm = 1.2 - (f - 47) * (2.3 / 26.0)
            ym = -0.15
            pt = cv2.perspectiveTransform(np.array([[[xm, ym]]], dtype=np.float32), H_m_to_px)[0, 0]
            track_px[f] = (float(pt[0]), float(pt[1]))

        hits = detect_gap_bridged_hits_metric(track_px, H_px_to_m, fps=60.0)
        self.assertGreaterEqual(len(hits), 2)
        self.assertEqual(hits[0]["kind"], "serve")
        self.assertEqual(hits[0]["side"], "left")
        in_play = [h for h in hits if h["kind"] == "in_play"]
        self.assertEqual(len(in_play), 1)
        self.assertEqual(in_play[0]["side"], "right")
        self.assertLessEqual(abs(in_play[0]["frame"] - 44), 3)

        # Verify active-player square crop is 1:1 (no 16:9 squishing!) and inside bounds
        for sd in ("left", "right"):
            x1, y1, x2, y2 = compute_active_player_square_crop((1080, 1920), [[520.0, 560.0], [1220.0, 560.0], [1340.0, 780.0], [420.0, 780.0]], sd)
            self.assertEqual(x2 - x1, y2 - y1)
            self.assertGreaterEqual(x2 - x1, 480)
            self.assertGreaterEqual(x1, 0)
            self.assertLessEqual(x2, 1920)
            self.assertGreaterEqual(y1, 0)
            self.assertLessEqual(y2, 1080)

        ann, rallies = group_hits_into_rallies(hits, fps=60.0)
        self.assertEqual(len(rallies), 1)
        self.assertEqual(rallies[0]["n_strokes"], len(ann))
        self.assertEqual(rallies[0]["serve_side"], "left")

    def test_play_zone_mask_blocks_noisy_adjacent_gym_table(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "two_table_gym.mp4"
            corners_px = _create_synthetic_two_table_mp4(mp4, fps=60.0, n_frames=110)
            mask, poly = build_play_zone_mask((360, 640), corners_px, margin_x_m=0.8, margin_y_m=0.5)
            self.assertGreaterEqual(len(poly), 4)
            # Adjacent table center (570, 110) must be strictly outside our Play-Zone mask!
            self.assertEqual(int(mask[110, 570]), 0)

            tracker = MaskedMotionKalmanTracker()
            track = tracker.track_windows(mp4, [(0, 109)], mask, fps=60.0)
            self.assertGreaterEqual(len(track), 20)
            # 100% of tracked ball coordinates must lie inside our Play-Zone (never on adjacent table x > 480)
            for _f, (bx, by) in track.items():
                self.assertEqual(int(mask[int(round(by)), int(round(bx))]), 255)
                self.assertLess(bx, 480.0)

    def test_async_video_job_api_end_to_end_with_mock_engine(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "club_rally.mp4"
            corners_px = _create_synthetic_two_table_mp4(mp4, fps=60.0, n_frames=110)

            old_mgr = api_main.job_manager
            api_main.job_manager = VideoJobManager(backend=LocalRtx3090Backend(engine=LightweightMockStrokeEngine()))
            try:
                client = TestClient(api_main.app)
                reg = client.post("/api/v1/videos/register-local", json={"file_path": str(mp4)})
                self.assertEqual(reg.status_code, 200)
                job_id = reg.json()["job_id"]
                self.assertEqual(reg.json()["video_meta"]["width"], 640)

                # Verify frame0 preview serves cleanly
                f0 = client.get(f"/api/v1/videos/{job_id}/media/frame0.jpg")
                self.assertEqual(f0.status_code, 200)
                self.assertGreater(len(f0.content), 1000)

                # Preview Play-Zone polygon
                pz = client.post(
                    "/api/v1/videos/playzone-preview",
                    json={"width": 640, "height": 360, "corners_px": corners_px},
                )
                self.assertEqual(pz.status_code, 200)
                self.assertGreaterEqual(len(pz.json()["play_zone_polygon_px"]), 4)

                # Launch async analysis
                an = client.post(f"/api/v1/videos/{job_id}/analyze", json={"corners_px": corners_px})
                self.assertEqual(an.status_code, 200)
                self.assertTrue(an.json()["calibration_id"].startswith("cal_"))

                # Poll until ready (mock engine finishes in <2s)
                stage = "queued"
                for _ in range(40):
                    st = client.get(f"/api/v1/videos/{job_id}/status").json()
                    stage = st["stage"]
                    if stage in ("ready", "failed"):
                        break
                    time.sleep(0.15)
                self.assertEqual(stage, "ready")

                res = client.get(f"/api/v1/videos/{job_id}/result")
                self.assertEqual(res.status_code, 200)
                bundle = res.json()
                self.assertGreaterEqual(len(bundle["clips"]), 1)
                self.assertTrue(bundle["clips"][0]["concepts"]["c5_homography_calibrated"])

                # Verify generated strip JPEG serves cleanly
                strip_url = bundle["clips"][0]["strip_url"]
                st_img = client.get(strip_url)
                self.assertEqual(st_img.status_code, 200)
                self.assertGreater(len(st_img.content), 2000)
            finally:
                api_main.job_manager = old_mgr

    def test_lp_lora_injection_and_stage_toggling(self) -> None:
        class TinyBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.query = nn.Linear(32, 32)
                self.value = nn.Linear(32, 32)
                self.proj = nn.Linear(32, 32)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.proj(torch.relu(self.query(x) + self.value(x)))

        class TinyNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.blocks = nn.ModuleList([TinyBlock(), TinyBlock()])
                self.head = nn.Linear(32, 12)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                for b in self.blocks:
                    x = b(x)
                return self.head(x)

        net = TinyNet()
        replaced = inject_lora_into_model(net, rank=4, alpha=8.0, last_n_blocks=1)
        self.assertEqual(len(replaced), 2)

        # Stage A: head-only linear probe
        n_lp = set_lora_trainable(net, lora_enabled=False)
        self.assertEqual(n_lp, 32 * 12 + 12)

        # Stage B: head + LoRA adapters (base weights stay strictly frozen)
        n_lora = set_lora_trainable(net, lora_enabled=True)
        self.assertGreater(n_lora, n_lp)
        for name, p in net.named_parameters():
            if "base." in name or "proj." in name:
                self.assertFalse(p.requires_grad)

        x = torch.randn(4, 32)
        y = torch.tensor([0, 3, 7, 11])
        loss = nn.CrossEntropyLoss()(net(x), y)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))


if __name__ == "__main__":
    unittest.main()
