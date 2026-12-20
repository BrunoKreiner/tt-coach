"""Unit & integration tests for Concept Bottleneck (C1-C8), Grounding/Refusal Judge, and FastAPI SOTA backend."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
ML_SRC = ROOT / "ml" / "src"
for p in (str(ML_SRC), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from services.api.main import app
from tt_epv.xai.concept_bottleneck import compute_stroke_concepts
from tt_epv.xai.grounding_refusal_judge import (
    generate_grounded_coaching_brief,
    judge_coaching_brief,
    run_100_case_stress_benchmark,
)


class TestXAIAndFastAPI(unittest.TestCase):
    def test_concept_bottleneck_sensor_refusal_on_occluded_wrist(self) -> None:
        ball = np.zeros(14, dtype=np.float32)
        ball[4] = 0.31  # hurried return
        ball[7] = 1.0
        ball[8] = 0.78  # over-table
        pose = np.zeros(8, dtype=np.float32)
        pose[6] = 0.12  # occluded wrist < 0.30!
        c = compute_stroke_concepts(ball, pose, ["block", "loop"], "backhand", 0.65)
        self.assertFalse(c.c8_sensor_visible)
        self.assertFalse(c.c8_wing_confident_autotag)
        self.assertFalse(c.c5_homography_calibrated)
        self.assertEqual(c.c1_zone_label, "over_table")
        self.assertEqual(c.c2_tempo_label, "hurried_close_table")

    def test_grounding_refusal_judge_100_case_stress_benchmark(self) -> None:
        res = run_100_case_stress_benchmark(seed=42)
        self.assertEqual(res["n_cases"], 100)
        self.assertEqual(res["grounded_brief_generator_audit"]["pass_rate_pct"], 100.0)
        self.assertEqual(res["grounded_brief_generator_audit"]["ungrounded_numeric_claims_total"], 0)
        self.assertGreaterEqual(res["judge_violation_detection"]["f1_pct"], 98.0)

    def test_fastapi_endpoints_brief_judge_and_homography(self) -> None:
        client = TestClient(app)
        h = client.get("/health")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.json()["status"], "ok")

        ev = {
            "stroke_buckets": {
                "loop": {"n": 15, "won": 11, "ue": 4, "win_rate": 0.733, "ue_rate": 0.267, "conformal_ambiguous_rate": 0.1},
                "block": {"n": 10, "won": 4, "ue": 6, "win_rate": 0.4, "ue_rate": 0.6, "conformal_ambiguous_rate": 0.45},
                "flick": {"n": 2, "won": 0, "ue": 2, "win_rate": 0.0, "ue_rate": 1.0, "conformal_ambiguous_rate": 0.5},
            },
            "sensors": {"homography_calibrated": False, "audio_available": False, "spin_rpm_available": False},
            "lang": "en",
        }
        br = client.post("/api/v1/xai/brief", json=ev)
        self.assertEqual(br.status_code, 200)
        data = br.json()
        self.assertTrue(data["judge_verdict"]["passed"])
        self.assertEqual(len(data["cards"]), 3)
        self.assertTrue(any(r["code"] == "REFUSED_LOW_SAMPLE" for r in data["refusals"]))

        # Adversarial draft with invented RPM + uncalibrated 3x3 zone must FAIL judge
        jr = client.post(
            "/api/v1/xai/judge",
            json={"draft_text": "Your loop hits 92 Hz RPM into the wide forehand 3x3 zone.", "evidence": ev},
        )
        self.assertEqual(jr.status_code, 200)
        self.assertFalse(jr.json()["passed"])

        # 4-Corner Homography test: project center of table -> (0.0m, 0.0m) Short_Middle
        hr = client.post(
            "/api/v1/homography/calibrate",
            json={"corners_px": [[100, 100], [500, 100], [500, 300], [100, 300]], "sample_point_px": [300, 200]},
        )
        self.assertEqual(hr.status_code, 200)
        self.assertTrue(hr.json()["calibration_id"].startswith("cal_"))
        proj = hr.json()["projected_point"]
        self.assertAlmostEqual(proj["x_m"], 0.0, places=2)
        self.assertAlmostEqual(proj["y_m"], 0.0, places=2)
        self.assertEqual(proj["zone_3x3"], "Short_Middle")

        # Persistence verification: brief audit + active-learning export + GET /api/v1/audits
        self.assertTrue(data["audit_id"].startswith("aud_"))
        audits = client.get("/api/v1/audits?limit=5")
        self.assertEqual(audits.status_code, 200)
        audit_payload = audits.json()
        self.assertGreaterEqual(audit_payload["count"], 1)
        self.assertTrue(any(a["audit_id"] == data["audit_id"] for a in audit_payload["audits"]))

        al = client.post(
            "/api/v1/active-learning/export",
            json={
                "coach_name": "Bruno",
                "camera_angle": "40deg_rear_corner",
                "records": [
                    {
                        "clip_id": "test_1_f100",
                        "video_id": "test_1",
                        "frame": 100,
                        "player_side": "right",
                        "confirmed_wing": "forehand",
                        "confirmed_technique": "loop",
                        "was_conformal_ambiguous": True,
                        "model_agreed": False,
                    }
                ],
            },
        )
        self.assertEqual(al.status_code, 200)
        self.assertEqual(al.json()["persisted_rows"], 1)
        self.assertEqual(al.json()["summary"]["conformal_priority_samples"], 1)

        # Verify tracked XAI benchmark file is served by /health
        self.assertIsNotNone(h.json()["xai_benchmark_summary"])
        self.assertIn(h.json()["db"]["backend"], ("sqlite", "postgresql"))


if __name__ == "__main__":
    unittest.main()
