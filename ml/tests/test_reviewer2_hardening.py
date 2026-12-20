"""Unit tests for Reviewer #2 hardening utilities (unlabeled v_x hit detector & conformal audits)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ML_SRC = Path(__file__).resolve().parents[1] / "src"
if str(ML_SRC) not in sys.path:
    sys.path.insert(0, str(ML_SRC))

from tt_epv.eval.reviewer2_hardening import detect_unlabeled_hits_vx, run_conformal_audit
from tt_epv.vision.gap_bridged_hit_detector import detect_gap_bridged_hits


class TestReviewer2Hardening(unittest.TestCase):
    def test_gap_bridged_detector_solves_occlusion_gap_and_rally_serve(self) -> None:
        # Synthetic rally: (1) Serve starting at f=300 moving right (+15 px/f),
        # (2) 18-frame occlusion gap at right player (f=331..348) -> exact impact at f=340,
        # (3) Return moving left (-15 px/f) from f=349..375
        track: dict[int, tuple[float, float]] = {}
        for f in range(300, 331):
            track[f] = (400.0 + 15.0 * (f - 300), 400.0)
        for f in range(349, 375):
            track[f] = (1000.0 - 15.0 * (f - 340), 400.0)
        props = detect_gap_bridged_hits(track, serve_lead_frames=10, max_occlusion_gap=60, v_min=2.0)
        self.assertEqual(len(props), 2)
        self.assertEqual(props[0]["kind"], "serve")
        self.assertEqual(props[0]["side"], "left")
        self.assertEqual(props[0]["frame"], 290)
        self.assertEqual(props[1]["kind"], "in_play")
        self.assertEqual(props[1]["side"], "right")
        self.assertLessEqual(abs(props[1]["frame"] - 340), 1)
    def test_detect_unlabeled_hits_vx_finds_left_and_right_reversals(self) -> None:
        # Synthetic rally: ball moves right (500->1400), hits right player at f=30,
        # moves left (1400->500), hits left player at f=60, moves right (500->1400)
        track: dict[int, tuple[float, float]] = {}
        for f in range(0, 31):
            track[f] = (500.0 + 30.0 * f, 500.0)
        for f in range(31, 61):
            track[f] = (1400.0 - 30.0 * (f - 30), 500.0)
        for f in range(61, 91):
            track[f] = (500.0 + 30.0 * (f - 60), 500.0)

        hits = detect_unlabeled_hits_vx(track)
        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0][1], "right")
        self.assertLessEqual(abs(hits[0][0] - 30), 3)
        self.assertEqual(hits[1][1], "left")
        self.assertLessEqual(abs(hits[1][0] - 60), 3)

    def test_conformal_audit_hits_nominal_coverage_on_exchangeable_data(self) -> None:
        rng = np.random.default_rng(7)
        n_cal, n_te = 200, 300
        logits_cal = rng.normal(0.0, 1.5, size=(n_cal, 6))
        p_cal = np.exp(logits_cal) / np.exp(logits_cal).sum(axis=1, keepdims=True)
        y_cal = np.array([rng.choice(6, p=row) for row in p_cal])

        logits_te = rng.normal(0.0, 1.5, size=(n_te, 6))
        p_te = np.exp(logits_te) / np.exp(logits_te).sum(axis=1, keepdims=True)
        y_te = np.array([rng.choice(6, p=row) for row in p_te])
        vids = [f"v_{i % 3}" for i in range(n_te)]

        res = run_conformal_audit(p_cal, y_cal, p_te, y_te, vids)
        self.assertGreaterEqual(res["marginal_scp"]["target_90"]["overall_cov_pct"], 84.0)
        self.assertGreaterEqual(res["aps_romano2020"]["target_90"]["overall_cov_pct"], 84.0)


if __name__ == "__main__":
    unittest.main()
