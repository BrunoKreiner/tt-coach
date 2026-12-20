"""Unit tests verifying TT4D 3D causal feature extraction and anti-leakage guarantees."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ML_SRC = Path(__file__).resolve().parents[1] / "src"
if str(ML_SRC) not in sys.path:
    sys.path.insert(0, str(ML_SRC))

from tt_epv.data.tt4d_loader import TT4DShotFeatures
from tt_epv.models.step2b_tt4d_tournament import TIER_FEATURES, add_causal_lag_features


class TestStep2bAntiLeakage(unittest.TestCase):
    def test_no_future_or_rally_length_columns_in_any_tier(self) -> None:
        forbidden = {"rally_id", "video_id", "server_won", "total_shots", "is_last_shot", "remaining_shots"}
        for tier, (cats, nums) in TIER_FEATURES.items():
            cols = set(cats) | set(nums)
            self.assertTrue(forbidden.isdisjoint(cols), f"Forbidden leak column in {tier}")

    def test_causal_lags_do_not_bleed_across_rallies(self) -> None:
        base = dict(
            video_id="vid1", server_won=1, is_server_turn=1, score_diff_server=0, is_clutch_9plus=0,
            dt_flight_s=0.4, dt_to_net_s=0.18, depth_zone="long", lateral_zone="left",
            topspin_sign="topspin", sidespin_sign="neutral", bounce_depth_m=1.1, bounce_lateral_m=-0.4,
            edge_margin_m=0.2, net_clearance_m=0.08, speed_3d_mps=12.0, spin_top_hz=25.0,
            spin_side_hz=2.0, spin_gyro_hz=1.0, striker_behind_table_m=0.5, striker_lateral_m=0.2,
            striker_reach_at_hit_m=0.4, opp_behind_table_m=0.6, opp_lateral_at_hit_m=-0.3,
            opp_lateral_displacement_needed_m=0.7, opp_3d_dist_to_bounce_m=1.0,
        )
        s_r1 = TT4DShotFeatures(rally_id="r1", shot_num=1, zone_3x3="long_left", **base)
        s_r2_1 = TT4DShotFeatures(rally_id="r2", shot_num=1, zone_3x3="short_right", **base)
        s_r2_2 = TT4DShotFeatures(rally_id="r2", shot_num=2, zone_3x3="long_middle", **base)
        df = add_causal_lag_features([s_r1, s_r2_1, s_r2_2])
        # First shot of rally r2 must NOT inherit prev_zone_3x3 from rally r1!
        r2_shot1 = df[(df["rally_id"] == "r2") & (df["shot_num"] == 1)].iloc[0]
        r2_shot2 = df[(df["rally_id"] == "r2") & (df["shot_num"] == 2)].iloc[0]
        self.assertEqual(r2_shot1["prev_zone_3x3"], "none")
        self.assertEqual(r2_shot2["prev_zone_3x3"], "short_right")


if __name__ == "__main__":
    unittest.main()
