"""
Step 2b 3D Physics & Player-Posture EPV Benchmark on TT4D Singles Matches
=========================================================================
Evaluates two clean, leak-free research questions under 5-Fold Match-Grouped CV
(GroupKFold grouped strictly by YouTube match `video_id`):

  1. Feature-Tier Ablation (F0 -> F1 -> F2 -> F3 -> F4):
       - F0 (M0): Constant base-rate guess
       - F1: Turn & Score baseline (`shot_num`, `is_server_turn`, `score_diff`)
             -> isolates the baseline survival sawtooth ("whose shot just landed?")
       - F2: + Noise-robust `3x3` 3D bounce grid (Left/Mid/Right x Short/Half/Long) + timing + spin sign
       - F3: + Raw continuous 3D coordinates (meters) & continuous local spin (Hz)
       - F4: + 3D Player court positions & opponent lateral out-of-position reach (meters)

  2. Model Complexity Tournament (on full lagged F4 sequence states):
       - M1: Linear Logistic Regression
       - M3: Group-Calibrated Lagged GBDT (Histogram GBDT + nested group Platt calibration)
       - M4: Group-Temperature-Scaled Sequence Neural Network ((128, 64) MLP + nested group Temp scaling)
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from tt_epv.data.tt4d_loader import TT4DShotFeatures, build_or_load_tt4d_singles_benchmark
from tt_epv.models.step2a_tournament import (
    _fit_platt_scaling,
    _fit_temperature_scaling,
    compute_metrics,
)


def add_causal_lag_features(shots: list[TT4DShotFeatures]) -> pd.DataFrame:
    """Adds strictly causal lag-1 (previous shot in the same rally) features."""
    df = pd.DataFrame([asdict(s) for s in shots])
    df = df.sort_values(["rally_id", "shot_num"]).reset_index(drop=True)

    grp = df.groupby("rally_id", sort=False)
    df["prev_zone_3x3"] = grp["zone_3x3"].shift(1).fillna("none")
    df["prev_topspin_sign"] = grp["topspin_sign"].shift(1).fillna("none")
    df["prev_dt_flight_s"] = grp["dt_flight_s"].shift(1)
    df["prev_speed_3d_mps"] = grp["speed_3d_mps"].shift(1)
    df["prev_spin_top_hz"] = grp["spin_top_hz"].shift(1)
    df["prev_bounce_depth_m"] = grp["bounce_depth_m"].shift(1)
    df["prev_bounce_lateral_m"] = grp["bounce_lateral_m"].shift(1)
    df["prev_opp_lat_disp_m"] = grp["opp_lateral_displacement_needed_m"].shift(1)
    # Lateral angle change: did striker switch corners relative to previous shot?
    df["lateral_switch_m"] = (df["bounce_lateral_m"] + df["prev_bounce_lateral_m"].fillna(0.0)).abs()
    return df


TIER_FEATURES: dict[str, tuple[list[str], list[str]]] = {
    "F1_Turn_Score_Only": (
        [],
        ["shot_num", "is_server_turn", "score_diff_server", "is_clutch_9plus"],
    ),
    "F2_Coarse_3x3_Timing_SpinSign": (
        ["depth_zone", "lateral_zone", "zone_3x3", "topspin_sign", "sidespin_sign", "prev_zone_3x3", "prev_topspin_sign"],
        ["shot_num", "is_server_turn", "score_diff_server", "is_clutch_9plus", "dt_flight_s", "dt_to_net_s", "prev_dt_flight_s"],
    ),
    "F3_Plus_Continuous_3D_SpinHz": (
        ["depth_zone", "lateral_zone", "zone_3x3", "topspin_sign", "sidespin_sign", "prev_zone_3x3", "prev_topspin_sign"],
        [
            "shot_num", "is_server_turn", "score_diff_server", "is_clutch_9plus",
            "dt_flight_s", "dt_to_net_s", "prev_dt_flight_s",
            "bounce_depth_m", "bounce_lateral_m", "edge_margin_m", "net_clearance_m",
            "speed_3d_mps", "spin_top_hz", "spin_side_hz", "spin_gyro_hz",
            "prev_speed_3d_mps", "prev_spin_top_hz", "prev_bounce_depth_m", "prev_bounce_lateral_m", "lateral_switch_m",
        ],
    ),
    "F4_Plus_3D_Player_Position_Reach": (
        ["depth_zone", "lateral_zone", "zone_3x3", "topspin_sign", "sidespin_sign", "prev_zone_3x3", "prev_topspin_sign"],
        [
            "shot_num", "is_server_turn", "score_diff_server", "is_clutch_9plus",
            "dt_flight_s", "dt_to_net_s", "prev_dt_flight_s",
            "bounce_depth_m", "bounce_lateral_m", "edge_margin_m", "net_clearance_m",
            "speed_3d_mps", "spin_top_hz", "spin_side_hz", "spin_gyro_hz",
            "prev_speed_3d_mps", "prev_spin_top_hz", "prev_bounce_depth_m", "prev_bounce_lateral_m", "lateral_switch_m",
            "striker_behind_table_m", "striker_lateral_m", "striker_reach_at_hit_m",
            "opp_behind_table_m", "opp_lateral_at_hit_m",
            "opp_lateral_displacement_needed_m", "opp_3d_dist_to_bounce_m", "prev_opp_lat_disp_m",
        ],
    ),
}


def _make_gbdt(cats: list[str], nums: list[str]) -> Pipeline:
    transformers: list[tuple[str, Any, list[str]]] = []
    if cats:
        transformers.append(("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cats))
    if nums:
        transformers.append(("num", "passthrough", nums))
    cat_idx = list(range(len(cats))) if cats else None
    return Pipeline([
        ("pre", ColumnTransformer(transformers)),
        ("clf", HistGradientBoostingClassifier(
            max_iter=140,
            max_depth=4,
            min_samples_leaf=30,
            l2_regularization=3.0,
            learning_rate=0.05,
            categorical_features=cat_idx,
            random_state=42,
        )),
    ])


def _make_logistic(cats: list[str], nums: list[str]) -> Pipeline:
    transformers: list[tuple[str, Any, list[str]]] = []
    if cats:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), cats))
    if nums:
        transformers.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), nums))
    return Pipeline([
        ("pre", ColumnTransformer(transformers)),
        ("clf", LogisticRegression(C=0.5, max_iter=600, random_state=42)),
    ])


def _make_sequence_mlp(cats: list[str], nums: list[str]) -> Pipeline:
    transformers: list[tuple[str, Any, list[str]]] = []
    if cats:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats))
    if nums:
        transformers.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), nums))
    return Pipeline([
        ("pre", ColumnTransformer(transformers)),
        ("clf", MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            alpha=2.5,
            batch_size=128,
            learning_rate_init=1e-3,
            max_iter=120,
            early_stopping=True,
            n_iter_no_change=12,
            random_state=42,
        )),
    ])


def run_step2b_benchmark(raw_dir: Path, target_rallies: int = 1600) -> dict[str, Any]:
    shots = build_or_load_tt4d_singles_benchmark(raw_dir, target_rallies=target_rallies)
    df = add_causal_lag_features(shots)

    y = df["server_won"].to_numpy()
    g = df["video_id"].to_numpy()
    n_shots = len(df)
    n_rallies = df["rally_id"].nunique()
    n_matches = df["video_id"].nunique()

    outer_gkf = GroupKFold(n_splits=5)

    p_m0 = np.zeros(n_shots, dtype=float)
    ablation_preds = {tier: np.zeros(n_shots, dtype=float) for tier in TIER_FEATURES}
    model_preds = {
        "M0_BaseRate": p_m0,
        "M1_TurnScore_Baseline": np.zeros(n_shots, dtype=float),
        "M2_Linear_Logistic_3D": np.zeros(n_shots, dtype=float),
        "M3_Calibrated_GBDT_3D": np.zeros(n_shots, dtype=float),
        "M4_TempScaled_Neural_3D": np.zeros(n_shots, dtype=float),
    }

    f4_cats, f4_nums = TIER_FEATURES["F4_Plus_3D_Player_Position_Reach"]

    for tr_idx, te_idx in outer_gkf.split(df, y, g):
        tr_df, te_df = df.iloc[tr_idx], df.iloc[te_idx]
        y_tr, g_tr = y[tr_idx], g[tr_idx]

        p_m0[te_idx] = float(y_tr.mean())

        inner_gkf = GroupKFold(n_splits=4)

        # 1. Run Feature-Tier Ablation (F1 -> F2 -> F3 -> F4) with nested group-calibrated GBDT
        for tier_name, (cats, nums) in TIER_FEATURES.items():
            oof = np.zeros(len(tr_df), dtype=float)
            for itr, ival in inner_gkf.split(tr_df, y_tr, g_tr):
                m = _make_gbdt(cats, nums).fit(tr_df.iloc[itr], y_tr[itr])
                oof[ival] = m.predict_proba(tr_df.iloc[ival])[:, 1]
            platt = _fit_platt_scaling(oof, y_tr)
            full_m = _make_gbdt(cats, nums).fit(tr_df, y_tr)
            raw_p = np.clip(full_m.predict_proba(te_df)[:, 1], 1e-5, 1.0 - 1e-5)
            ablation_preds[tier_name][te_idx] = platt.predict_proba(logit(raw_p).reshape(-1, 1))[:, 1]

        model_preds["M1_TurnScore_Baseline"][te_idx] = ablation_preds["F1_Turn_Score_Only"][te_idx]
        model_preds["M3_Calibrated_GBDT_3D"][te_idx] = ablation_preds["F4_Plus_3D_Player_Position_Reach"][te_idx]

        # 2. M2 Linear Logistic Regression on Full F4 3D Features
        m_lin = _make_logistic(f4_cats, f4_nums).fit(tr_df, y_tr)
        model_preds["M2_Linear_Logistic_3D"][te_idx] = m_lin.predict_proba(te_df)[:, 1]

        # 3. M4 Group-Temperature-Scaled Sequence Neural Net on Full F4 3D Features
        oof_nn = np.zeros(len(tr_df), dtype=float)
        for itr, ival in inner_gkf.split(tr_df, y_tr, g_tr):
            mn = _make_sequence_mlp(f4_cats, f4_nums).fit(tr_df.iloc[itr], y_tr[itr])
            oof_nn[ival] = mn.predict_proba(tr_df.iloc[ival])[:, 1]
        temp = _fit_temperature_scaling(oof_nn, y_tr)
        full_nn = _make_sequence_mlp(f4_cats, f4_nums).fit(tr_df, y_tr)
        raw_nn = np.clip(full_nn.predict_proba(te_df)[:, 1], 1e-5, 1.0 - 1e-5)
        model_preds["M4_TempScaled_Neural_3D"][te_idx] = expit(logit(raw_nn) / temp)

    bs_ref = float(brier_score_loss(y, p_m0))
    ll_ref = float(log_loss(y, p_m0))
    bs_f1 = float(brier_score_loss(y, ablation_preds["F1_Turn_Score_Only"]))

    ablation_metrics = {}
    for tier_name, probs in ablation_preds.items():
        m = compute_metrics(y, probs, bs_ref, ll_ref)
        m["skill_over_F1_turn_pct"] = round((1.0 - (m["brier"] / bs_f1)) * 100.0, 2)
        ablation_metrics[tier_name] = m

    model_metrics = {}
    for m_name, probs in model_preds.items():
        m = compute_metrics(y, probs, bs_ref, ll_ref)
        m["skill_over_F1_turn_pct"] = round((1.0 - (m["brier"] / bs_f1)) * 100.0, 2)
        model_metrics[m_name] = m

    return {
        "dataset": "TT4D 3D Reconstructed Singles Benchmark (HTTP-Range Streamed)",
        "cv_protocol": "5-Fold Match-Grouped CV (GroupKFold by video_id) + Nested Group Calibration",
        "n_matches": int(n_matches),
        "n_verified_rallies": int(n_rallies),
        "n_live_3d_shots": int(n_shots),
        "server_win_rate": round(float(y.mean()), 4),
        "feature_tier_ablation": ablation_metrics,
        "model_tournament_on_F4": model_metrics,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[4]
    raw_dir = root / "data" / "raw_samples"
    res = run_step2b_benchmark(raw_dir, target_rallies=350)
    out_file = raw_dir / "step2b_tt4d_results.json"
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
