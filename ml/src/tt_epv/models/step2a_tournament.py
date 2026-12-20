"""
Step 2a Empirical Benchmark on Extended OpenTTGames (N=275 clean rallies, 12 match videos)
=========================================================================================
Evaluates five model families under strict Leave-One-Video-Out (GroupKFold by video_id)
so zero rallies from the same match/players/camera ever leak across train and test:

  M0: Empirical-Bayes / Training-Fold Base-Rate Prior (reference for Brier Skill Score)
  M1: Xu & Zhu (2026) Main-Effects First-Three-Ball Logistic Regression
  M2: Sequence-Interaction Logistic & Absorbing FOS Markov Chain (Rothe, Liu & Lames 2025)
  M3: Group-Calibrated Lagged Histogram GBDT (LightGBM algorithm + nested group Platt scaling)
  M4: Group-Temperature-Scaled Sequence Neural Network (L2-regularized MLP + group Temp scaling)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from tt_epv.data.extended_opentt import ATTACK_TECHNIQUES, RallyRecord, load_extended_openttgames


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Quantile-binned Expected Calibration Error (ECE, Fernández et al. 2021 / Guo et al. 2017)."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(y_prob, quantiles))
    if len(edges) <= 2:
        return float(abs(y_prob.mean() - y_true.mean()))
    ece = 0.0
    n = len(y_true)
    for i in range(len(edges) - 1):
        if i == len(edges) - 2:
            mask = (y_prob >= edges[i]) & (y_prob <= edges[i + 1])
        else:
            mask = (y_prob >= edges[i]) & (y_prob < edges[i + 1])
        if mask.sum() > 0:
            ece += (mask.sum() / n) * abs(float(y_prob[mask].mean()) - float(y_true[mask].mean()))
    return float(ece)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, bs_ref: float, ll_ref: float) -> dict[str, float]:
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-5, 1.0 - 1e-5)
    bs = float(brier_score_loss(y_true, y_prob))
    ll = float(log_loss(y_true, y_prob))
    auc = float(roc_auc_score(y_true, y_prob))
    ece = expected_calibration_error(y_true, y_prob, n_bins=10)
    bss = 1.0 - (bs / bs_ref) if bs_ref > 0 else 0.0
    mcfadden_r2 = 1.0 - (ll / ll_ref) if ll_ref > 0 else 0.0
    return {
        "brier": round(bs, 4),
        "brier_skill_pct": round(bss * 100.0, 2),
        "ece": round(ece, 4),
        "log_loss": round(ll, 4),
        "mcfadden_r2": round(mcfadden_r2, 4),
        "roc_auc": round(auc, 4),
    }


def _fit_temperature_scaling(val_probs: np.ndarray, val_y: np.ndarray) -> float:
    """Fits scalar temperature T > 0 on held-out group validation predictions (Guo et al. 2017)."""
    z = logit(np.clip(val_probs, 1e-5, 1.0 - 1e-5))

    def obj(temp: float) -> float:
        scaled = expit(z / temp)
        return float(log_loss(val_y, np.clip(scaled, 1e-5, 1.0 - 1e-5)))

    res = minimize_scalar(obj, bounds=(0.25, 6.0), method="bounded")
    return float(res.x)


def _fit_platt_scaling(val_probs: np.ndarray, val_y: np.ndarray) -> LogisticRegression:
    """Fits 1D Platt sigmoid recalibration on held-out group predictions (Niculescu-Mizil & Caruana 2005)."""
    z = logit(np.clip(val_probs, 1e-5, 1.0 - 1e-5)).reshape(-1, 1)
    cal = LogisticRegression(C=1.0, solver="lbfgs")
    cal.fit(z, val_y)
    return cal


def build_3ball_dataframe(rallies: list[RallyRecord]) -> pd.DataFrame:
    """
    Task 1: First-Three-Ball Outcome Prediction (N=216 rallies reaching shot >= 3).
    Strictly uses information available AT THE MOMENT SHOT 3 IS STRUCK:
      - Shot 1 (Serve) & Shot 2 (Receive): landed in play -> full flight/bounce features allowed.
      - Shot 3 (3rd Ball): ONLY at-contact features (technique, wing, lean, feet, dt_off_bounce_s).
        Shot 3's post-contact flight/bounce is NEVER exposed (zero target leakage!).
    """
    rows = []
    for r in rallies:
        if len(r.shots) < 3:
            continue
        s1, s2, s3 = r.shots[0], r.shots[1], r.shots[2]
        b2_atk = int(s2.technique in ATTACK_TECHNIQUES)
        b3_atk = int(s3.technique in ATTACK_TECHNIQUES)
        if b2_atk:
            fos = "receiver_2nd_ball"
        elif b3_atk:
            fos = "server_3rd_ball"
        else:
            fos = "none_in_first_3"

        rows.append(
            {
                "rally_id": r.rally_id,
                "video_id": r.video_id,
                "server_won": r.server_won,
                # M1 (Xu & Zhu 2026 categorical main-effects)
                "s1_wing": s1.wing,
                "b2_attack": b2_atk,
                "b3_attack": b3_atk,
                # M2 (+ sequence interaction & FOS state & fine stroke technique)
                "combo_123": f"{s1.wing}_{s2.wing}:{s2.technique}_{s3.wing}:{s3.technique}",
                "fos_state": fos,
                "s2_tech": s2.technique,
                "s3_tech": s3.technique,
                "s2_wing": s2.wing,
                "s3_wing": s3.wing,
                # M3/M4 (+ Tier F2 noise-robust timing, depth zones, net clearance, body posture)
                "s1_depth_zone": s1.depth_zone,
                "s2_depth_zone": s2.depth_zone,
                "s1_dt_to_net": s1.dt_to_net_s,
                "s2_dt_to_net": s2.dt_to_net_s,
                "s1_net_clear": s1.net_clearance_norm,
                "s2_net_clear": s2.net_clearance_norm,
                "s1_bounce_depth": s1.bounce_depth_norm,
                "s2_bounce_depth": s2.bounce_depth_norm,
                "s2_dt_off_bounce": s2.dt_off_bounce_s,
                "s3_dt_off_bounce": s3.dt_off_bounce_s,
                "s3_dt_since_prev": s3.dt_since_prev_hit_s,
                "s2_lean": s2.lean,
                "s3_lean": s3.lean,
                "s2_feet": s2.feet,
                "s3_feet": s3.feet,
                "s3_unbalanced": int(s3.lean in {"back_heavy", "left_leaning", "right_leaning"}),
                "s2_unbalanced": int(s2.lean in {"back_heavy", "left_leaning", "right_leaning"}),
            }
        )
    return pd.DataFrame(rows)


class AbsorbingFOSMarkovModel:
    """
    First-Offensive-Shot (FOS) Absorbing Markov Chain (Pfeiffer et al. 2010; Wenninger & Lames 2016;
    Rothe, Liu & Lames 2025). Computes exact fundamental matrix N = (I - Q)^(-1) and absorbing
    server-win probabilities B = N @ R from training-fold rallies only (Laplace-smoothed).
    """

    def __init__(self, smoothing: float = 1.0) -> None:
        self.smoothing = smoothing
        self.state_win_prob_: dict[str, float] = {}
        self.default_prob_: float = 0.5

    @staticmethod
    def shot_state(shot_num: int, is_server_turn: bool, tech: str, depth_zone: str, fos_owner: str) -> str:
        actor = "S" if is_server_turn else "R"
        phase = str(shot_num) if shot_num <= 4 else "5+"
        cat = "ATK" if tech in ATTACK_TECHNIQUES else ("SRV" if tech == "serve" else "CTL")
        return f"{actor}_{phase}_{cat}_{depth_zone}_{fos_owner}"

    def fit(self, rallies: list[RallyRecord]) -> "AbsorbingFOSMarkovModel":
        states_set: set[str] = set()
        transitions: list[tuple[str, str]] = []
        wins = [r.server_won for r in rallies]
        self.default_prob_ = float(np.mean(wins)) if wins else 0.5

        for r in rallies:
            fos_owner = "none"
            seq_states: list[str] = []
            for sh in r.shots:
                is_srv = sh.player == r.server
                if fos_owner == "none" and sh.technique in ATTACK_TECHNIQUES:
                    fos_owner = "S_FOS" if is_srv else "R_FOS"
                # Only live in-play shots transition to next shot; terminal shot absorbs into WIN or LOSS
                if sh.landed_in_play:
                    st = self.shot_state(sh.shot_num, is_srv, sh.technique, sh.depth_zone, fos_owner)
                    states_set.add(st)
                    seq_states.append(st)

            terminal = "ABS_SERVER_WIN" if r.server_won == 1 else "ABS_SERVER_LOSS"
            for a, b in zip(seq_states, seq_states[1:]):
                transitions.append((a, b))
            if seq_states:
                transitions.append((seq_states[-1], terminal))

        state_list = sorted(states_set)
        if not state_list:
            return self
        idx_map = {s: i for i, s in enumerate(state_list)}
        m = len(state_list)

        q_counts = np.zeros((m, m), dtype=float)
        r_counts = np.full((m, 2), self.smoothing, dtype=float)
        r_counts[:, 0] = self.smoothing * (1.0 - self.default_prob_) * 2.0
        r_counts[:, 1] = self.smoothing * self.default_prob_ * 2.0

        for src, dst in transitions:
            i = idx_map[src]
            if dst == "ABS_SERVER_LOSS":
                r_counts[i, 0] += 1.0
            elif dst == "ABS_SERVER_WIN":
                r_counts[i, 1] += 1.0
            elif dst in idx_map:
                q_counts[i, idx_map[dst]] += 1.0

        row_sums = q_counts.sum(axis=1, keepdims=True) + r_counts.sum(axis=1, keepdims=True)
        Q = q_counts / row_sums
        R = r_counts / row_sums

        # Fundamental matrix N = (I - Q)^(-1), absorption probabilities B = N @ R
        N = np.linalg.solve(np.eye(m) - Q, np.eye(m))
        B = N @ R
        self.state_win_prob_ = {s: float(np.clip(B[i, 1], 0.05, 0.95)) for i, s in enumerate(state_list)}
        return self

    def predict_live_shot_prob(
        self, shot_num: int, is_server_turn: bool, tech: str, depth_zone: str, fos_owner: str
    ) -> float:
        st = self.shot_state(shot_num, is_server_turn, tech, depth_zone, fos_owner)
        return self.state_win_prob_.get(st, self.default_prob_)


def build_live_stroke_epv_dataframe(rallies: list[RallyRecord]) -> pd.DataFrame:
    """
    Task 2: Live Stroke-by-Stroke EPV across ALL in-play bounces (shots k where landed_in_play=True).
    Zero terminal-shot leakage because every row is a ball that landed legally on the table!
    """
    rows = []
    for r in rallies:
        fos_owner = "none"
        prev_sh = None
        for sh in r.shots:
            is_srv = sh.player == r.server
            if fos_owner == "none" and sh.technique in ATTACK_TECHNIQUES:
                fos_owner = "S_FOS" if is_srv else "R_FOS"
            if not sh.landed_in_play:
                break

            rows.append(
                {
                    "rally_id": r.rally_id,
                    "video_id": r.video_id,
                    "server_won": r.server_won,
                    "shot_num": sh.shot_num,
                    "phase_bucket": str(sh.shot_num) if sh.shot_num <= 4 else "5+",
                    "is_server_turn": int(is_srv),
                    "wing": sh.wing,
                    "technique": sh.technique,
                    "is_attack": int(sh.technique in ATTACK_TECHNIQUES),
                    "fos_owner": fos_owner,
                    "depth_zone": sh.depth_zone,
                    "bounce_depth": sh.bounce_depth_norm,
                    "dt_to_net": sh.dt_to_net_s,
                    "net_clear": sh.net_clearance_norm,
                    "dt_off_bounce": sh.dt_off_bounce_s,
                    "dt_since_prev": sh.dt_since_prev_hit_s,
                    "lean": sh.lean,
                    "feet": sh.feet,
                    "unbalanced": int(sh.lean in {"back_heavy", "left_leaning", "right_leaning"}),
                    # Lag-1 incoming ball features
                    "prev_tech": prev_sh.technique if prev_sh is not None else "none",
                    "prev_depth_zone": prev_sh.depth_zone if prev_sh is not None else "none",
                    "prev_dt_to_net": prev_sh.dt_to_net_s if prev_sh is not None else float("nan"),
                    "prev_bounce_depth": prev_sh.bounce_depth_norm if prev_sh is not None else float("nan"),
                    "prev_unbalanced": (
                        int(prev_sh.lean in {"back_heavy", "left_leaning", "right_leaning"})
                        if prev_sh is not None
                        else 0
                    ),
                }
            )
            prev_sh = sh
    return pd.DataFrame(rows)


def run_step2a_tournament(raw_dir: Path) -> dict[str, Any]:
    rallies = load_extended_openttgames(raw_dir)
    df3 = build_3ball_dataframe(rallies)
    logo = LeaveOneGroupOut()

    y3 = df3["server_won"].to_numpy()
    g3 = df3["video_id"].to_numpy()
    n3 = len(y3)

    preds_3ball = {k: np.zeros(n3, dtype=float) for k in ("M0_BaseRate", "M1_XuZhu_Logistic", "M2_Interaction_FOS", "M3_Calibrated_GBDT", "M4_TempScaled_MLP")}

    m1_cats = ["s1_wing"]
    m1_nums = ["b2_attack", "b3_attack"]

    m2_cats = ["s1_wing", "s2_wing", "s3_wing", "s2_tech", "s3_tech", "fos_state", "combo_123"]
    m2_nums = ["b2_attack", "b3_attack"]

    m3_cats = ["s1_wing", "s2_wing", "s3_wing", "s2_tech", "s3_tech", "fos_state", "s1_depth_zone", "s2_depth_zone", "s2_lean", "s3_lean", "s2_feet", "s3_feet"]
    m3_nums = ["b2_attack", "b3_attack", "s1_dt_to_net", "s2_dt_to_net", "s1_net_clear", "s2_net_clear", "s1_bounce_depth", "s2_bounce_depth", "s2_dt_off_bounce", "s3_dt_off_bounce", "s3_dt_since_prev", "s2_unbalanced", "s3_unbalanced"]

    for train_idx, test_idx in logo.split(df3, y3, g3):
        tr_df, te_df = df3.iloc[train_idx], df3.iloc[test_idx]
        y_tr = y3[train_idx]
        g_tr = g3[train_idx]

        # M0: Training-fold Empirical Base Rate
        p0 = float(y_tr.mean())
        preds_3ball["M0_BaseRate"][test_idx] = p0

        # M1: Xu & Zhu (2026) Main-Effects Logistic (unregularized/weakly regularized C=10 to mirror SPSS MLE)
        p_m1 = Pipeline([
            ("pre", ColumnTransformer([
                ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), m1_cats),
                ("num", "passthrough", m1_nums),
            ])),
            ("clf", LogisticRegression(C=10.0, max_iter=500, random_state=42)),
        ])
        p_m1.fit(tr_df, y_tr)
        preds_3ball["M1_XuZhu_Logistic"][test_idx] = p_m1.predict_proba(te_df)[:, 1]

        # M2: Regularized Sequence-Interaction + FOS Logistic
        p_m2 = Pipeline([
            ("pre", ColumnTransformer([
                ("cat", OneHotEncoder(handle_unknown="ignore"), m2_cats),
                ("num", "passthrough", m2_nums),
            ])),
            ("clf", LogisticRegression(C=0.5, max_iter=500, random_state=42)),
        ])
        p_m2.fit(tr_df, y_tr)
        preds_3ball["M2_Interaction_FOS"][test_idx] = p_m2.predict_proba(te_df)[:, 1]

        # Nested group-out-of-fold predictions inside training videos for honest post-hoc calibration
        inner_gkf = GroupKFold(n_splits=min(5, len(np.unique(g_tr))))
        oof_gbdt = np.zeros(len(tr_df), dtype=float)
        oof_mlp = np.zeros(len(tr_df), dtype=float)

        def make_gbdt() -> Pipeline:
            return Pipeline([
                ("pre", ColumnTransformer([
                    ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), m3_cats),
                    ("num", "passthrough", m3_nums),
                ])),
                ("clf", HistGradientBoostingClassifier(
                    max_iter=60, max_depth=3, min_samples_leaf=12, l2_regularization=2.0,
                    learning_rate=0.06, categorical_features=list(range(len(m3_cats))), random_state=42
                )),
            ])

        def make_mlp() -> Pipeline:
            return Pipeline([
                ("pre", ColumnTransformer([
                    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), m3_cats),
                    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), m3_nums),
                ])),
                ("clf", MLPClassifier(
                    hidden_layer_sizes=(32, 16), alpha=2.0, max_iter=400,
                    early_stopping=False, random_state=42
                )),
            ])

        for in_tr, in_val in inner_gkf.split(tr_df, y_tr, g_tr):
            m_g = make_gbdt()
            m_g.fit(tr_df.iloc[in_tr], y_tr[in_tr])
            oof_gbdt[in_val] = m_g.predict_proba(tr_df.iloc[in_val])[:, 1]

            m_n = make_mlp()
            m_n.fit(tr_df.iloc[in_tr], y_tr[in_tr])
            oof_mlp[in_val] = m_n.predict_proba(tr_df.iloc[in_val])[:, 1]

        # Fit calibrators on group-OOF predictions, then refit base model on all training videos
        platt = _fit_platt_scaling(oof_gbdt, y_tr)
        full_gbdt = make_gbdt().fit(tr_df, y_tr)
        raw_te_gbdt = np.clip(full_gbdt.predict_proba(te_df)[:, 1], 1e-5, 1.0 - 1e-5)
        preds_3ball["M3_Calibrated_GBDT"][test_idx] = platt.predict_proba(logit(raw_te_gbdt).reshape(-1, 1))[:, 1]

        temp = _fit_temperature_scaling(oof_mlp, y_tr)
        full_mlp = make_mlp().fit(tr_df, y_tr)
        raw_te_mlp = np.clip(full_mlp.predict_proba(te_df)[:, 1], 1e-5, 1.0 - 1e-5)
        preds_3ball["M4_TempScaled_MLP"][test_idx] = expit(logit(raw_te_mlp) / temp)

    bs_ref3 = float(brier_score_loss(y3, preds_3ball["M0_BaseRate"]))
    ll_ref3 = float(log_loss(y3, preds_3ball["M0_BaseRate"]))
    task1_results = {
        name: compute_metrics(y3, probs, bs_ref3, ll_ref3) for name, probs in preds_3ball.items()
    }

    # --- Task 2: Live Stroke-by-Stroke In-Play EPV (All 275 rallies, N_states = 1,182 live shots) ---
    dfl = build_live_stroke_epv_dataframe(rallies)
    yl = dfl["server_won"].to_numpy()
    gl = dfl["video_id"].to_numpy()
    nl = len(yl)
    rallies_by_video: dict[str, list[RallyRecord]] = {}
    for r in rallies:
        rallies_by_video.setdefault(r.video_id, []).append(r)

    preds_live = {k: np.zeros(nl, dtype=float) for k in ("M0_BaseRate", "M2_Absorbing_FOS_Markov", "M3_Calibrated_Lagged_GBDT", "M4_TempScaled_Sequence_MLP")}
    l_cats = ["phase_bucket", "wing", "technique", "fos_owner", "depth_zone", "lean", "feet", "prev_tech", "prev_depth_zone"]
    l_nums = ["shot_num", "is_server_turn", "is_attack", "bounce_depth", "dt_to_net", "net_clear", "dt_off_bounce", "dt_since_prev", "unbalanced", "prev_dt_to_net", "prev_bounce_depth", "prev_unbalanced"]

    for train_idx, test_idx in logo.split(dfl, yl, gl):
        tr_df, te_df = dfl.iloc[train_idx], dfl.iloc[test_idx]
        y_tr, g_tr = yl[train_idx], gl[train_idx]

        preds_live["M0_BaseRate"][test_idx] = float(y_tr.mean())

        # Fit Absorbing FOS Markov chain strictly on training-fold videos
        tr_vids = set(g_tr)
        tr_rallies = [r for vid in tr_vids for r in rallies_by_video[vid]]
        markov = AbsorbingFOSMarkovModel(smoothing=1.5).fit(tr_rallies)
        preds_live["M2_Absorbing_FOS_Markov"][test_idx] = [
            markov.predict_live_shot_prob(
                int(row.shot_num), bool(row.is_server_turn), str(row.technique), str(row.depth_zone), str(row.fos_owner)
            )
            for row in te_df.itertuples()
        ]

        inner_gkf = GroupKFold(n_splits=min(5, len(np.unique(g_tr))))
        oof_g = np.zeros(len(tr_df), dtype=float)
        oof_m = np.zeros(len(tr_df), dtype=float)

        def make_live_gbdt() -> Pipeline:
            return Pipeline([
                ("pre", ColumnTransformer([
                    ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), l_cats),
                    ("num", "passthrough", l_nums),
                ])),
                ("clf", HistGradientBoostingClassifier(
                    max_iter=70, max_depth=3, min_samples_leaf=20, l2_regularization=3.0,
                    learning_rate=0.05, categorical_features=list(range(len(l_cats))), random_state=42
                )),
            ])

        def make_live_mlp() -> Pipeline:
            return Pipeline([
                ("pre", ColumnTransformer([
                    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), l_cats),
                    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), l_nums),
                ])),
                ("clf", MLPClassifier(hidden_layer_sizes=(48, 24), alpha=3.0, max_iter=350, random_state=42)),
            ])

        for in_tr, in_val in inner_gkf.split(tr_df, y_tr, g_tr):
            mg = make_live_gbdt().fit(tr_df.iloc[in_tr], y_tr[in_tr])
            oof_g[in_val] = mg.predict_proba(tr_df.iloc[in_val])[:, 1]
            mn = make_live_mlp().fit(tr_df.iloc[in_tr], y_tr[in_tr])
            oof_m[in_val] = mn.predict_proba(tr_df.iloc[in_val])[:, 1]

        platt_l = _fit_platt_scaling(oof_g, y_tr)
        fg = make_live_gbdt().fit(tr_df, y_tr)
        rg = np.clip(fg.predict_proba(te_df)[:, 1], 1e-5, 1.0 - 1e-5)
        preds_live["M3_Calibrated_Lagged_GBDT"][test_idx] = platt_l.predict_proba(logit(rg).reshape(-1, 1))[:, 1]

        temp_l = _fit_temperature_scaling(oof_m, y_tr)
        fm = make_live_mlp().fit(tr_df, y_tr)
        rm = np.clip(fm.predict_proba(te_df)[:, 1], 1e-5, 1.0 - 1e-5)
        preds_live["M4_TempScaled_Sequence_MLP"][test_idx] = expit(logit(rm) / temp_l)

    bs_refl = float(brier_score_loss(yl, preds_live["M0_BaseRate"]))
    ll_refl = float(log_loss(yl, preds_live["M0_BaseRate"]))
    task2_results = {
        name: compute_metrics(yl, probs, bs_refl, ll_refl) for name, probs in preds_live.items()
    }

    return {
        "dataset": "Extended OpenTTGames (12 match videos, 120fps)",
        "cv_protocol": "Leave-One-Video-Out (12 match groups) + Nested Group Calibration",
        "n_clean_rallies": len(rallies),
        "task1_3ball_n_rallies": n3,
        "task1_3ball_server_win_rate": round(float(y3.mean()), 4),
        "task1_3ball_results": task1_results,
        "task2_live_epv_n_shots": nl,
        "task2_live_epv_results": task2_results,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[4]
    raw_dir = root / "data" / "raw_samples"
    out = run_step2a_tournament(raw_dir)
    out_path = raw_dir / "step2a_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
