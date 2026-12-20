"""Unit tests verifying data hygiene and strict anti-leakage rules for Step 2a."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ML_SRC = Path(__file__).resolve().parents[1] / "src"
if str(ML_SRC) not in sys.path:
    sys.path.insert(0, str(ML_SRC))

from tt_epv.data.extended_opentt import load_extended_openttgames
from tt_epv.models.step2a_tournament import build_3ball_dataframe, build_live_stroke_epv_dataframe


class TestStep2aAntiLeakage(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        raw_dir = Path(__file__).resolve().parents[2] / "data" / "raw_samples"
        cls.rallies = load_extended_openttgames(raw_dir)

    def test_exact_clean_rally_counts_and_typo_fix(self) -> None:
        self.assertEqual(len(self.rallies), 275)
        for r in self.rallies:
            self.assertEqual(r.shots[0].technique, "serve")
            # Frame indices across shots in a rally must be strictly increasing (chronological sort check)
            frames = [s.frame for s in r.shots]
            self.assertEqual(frames, sorted(frames))
            self.assertEqual(len(frames), len(set(frames)))
            for s in r.shots:
                self.assertNotEqual(s.lean, "back_heavyn")

    def test_no_terminal_flight_leakage_on_final_shot(self) -> None:
        # Every rally's final shot MUST have landed_in_play=False and depth_zone='terminal'
        # so no model can peek at missing bounce coordinates to infer an out/net error.
        for r in self.rallies:
            last = r.shots[-1]
            self.assertFalse(last.landed_in_play)
            self.assertEqual(last.depth_zone, "terminal")

        # In Task 1 (3-ball dataframe), no s3 post-contact flight columns may exist
        df3 = build_3ball_dataframe(self.rallies)
        self.assertEqual(len(df3), 216)
        forbidden = {"s3_depth_zone", "s3_dt_to_net", "s3_bounce_depth", "s3_net_clear"}
        self.assertTrue(forbidden.isdisjoint(set(df3.columns)))

        # In Task 2 (live stroke EPV), every single row comes strictly from landed_in_play=True shots
        dfl = build_live_stroke_epv_dataframe(self.rallies)
        self.assertNotIn("terminal", set(dfl["depth_zone"].unique()))


if __name__ == "__main__":
    unittest.main()
