"""
Reviewer #2 Hardening Diagnostics (All 5 Critiques from Stage 3f SOTA Audit)
============================================================================
Reproducible, zero-retraining statistical & stress-test suite:
  Audit A (Critique 3): Fold-averaged ROC-AUC + Cluster-Bootstrapped 95% CIs & paired tests
                        on Stage 2b TT4D EPV tiers (F1, F2, F3, F4, F2+Pose, M2 Linear).
  Audit B (Critique 2): Unlabeled 2D ball velocity-reversal hit-proposal benchmark (Precision,
                        Recall, F1, Side Acc, Frame Error) + +/-5-frame timestamp jitter
                        sensitivity on VideoMAE + Ball Triad (Step 3e).
  Audit C (Critiques 4 & 5): Standalone P_ball-only baseline + Logit-Adjusted Prior Calibration
                             (tuned strictly on game_4) to recover >60% Macro-F1 with ~76% Acc.
  Audit D (Critique 1): Per-video Conformal coverage (mean +/- std across test_1..7) +
                        Per-class coverage comparing Marginal SCP vs. APS (Romano et al. 2020).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from torch.utils.data import DataLoader

from tt_epv.data.tt4d_loader import TT4DShotFeatures
from tt_epv.models.step2a_tournament import _fit_platt_scaling
from tt_epv.models.step2b_tt4d_tournament import (
    TIER_FEATURES,
    _make_gbdt,
    _make_logistic,
    add_causal_lag_features,
)
from tt_epv.vision.distill_videomae_to_mobile import (
    ARTIFACTS_DIR,
    IDX_TO_TECH,
    MANIFEST_PATH,
    RAW_DIR,
    STRIPS_DIR,
    TECH_TO_IDX,
)
from tt_epv.vision.step3c_spatial_dkd_ablation import (
    InMemoryStrokeDataset,
    VideoMAETeacherV2,
    _marginalize_joint12,
)
from tt_epv.vision.step3e_whole_rally_context import (
    _load_video_ball_track,
    extract_whole_rally_features,
    get_videomae_tech_probs,
)


# ---------------------------------------------------------------------------
# Audit A: Stage 2b TT4D Fold-Averaged AUC & Cluster-Bootstrapped 95% CIs
# ---------------------------------------------------------------------------
def run_audit_a_tt4d_bootstrap() -> dict[str, Any]:
    raw_shots = json.loads((RAW_DIR / "tt4d_singles_benchmark.json").read_text(encoding="utf-8"))
    shots = [TT4DShotFeatures(**d) for d in raw_shots]
    df = add_causal_lag_features(shots)
    y = df["server_won"].to_numpy()
    g = df["video_id"].to_numpy()
    rallies = df["rally_id"].to_numpy()
    n = len(df)

    # Add F2 + 3D Pose (dropping noisy F3 raw millimeter ball/Hz spin)
    f2_cats, f2_nums = TIER_FEATURES["F2_Coarse_3x3_Timing_SpinSign"]
    pose_nums = [
        "striker_behind_table_m", "striker_lateral_m", "striker_reach_at_hit_m",
        "opp_behind_table_m", "opp_lateral_at_hit_m",
        "opp_lateral_displacement_needed_m", "opp_3d_dist_to_bounce_m", "prev_opp_lat_disp_m",
    ]
    eval_specs: dict[str, tuple[str, list[str], list[str]]] = {
        "F1_Turn_Score_Only": ("gbdt", *TIER_FEATURES["F1_Turn_Score_Only"]),
        "F2_Coarse_3x3_Timing_SpinSign": ("gbdt", f2_cats, f2_nums),
        "F3_Plus_Continuous_3D_SpinHz": ("gbdt", *TIER_FEATURES["F3_Plus_Continuous_3D_SpinHz"]),
        "F4_All_3D_GBDT": ("gbdt", *TIER_FEATURES["F4_Plus_3D_Player_Position_Reach"]),
        "F2_Plus_3D_Pose_DropF3": ("gbdt", f2_cats, f2_nums + pose_nums),
        "M2_Linear_Logistic_F4": ("logistic", *TIER_FEATURES["F4_Plus_3D_Player_Position_Reach"]),
    }

    outer_gkf = GroupKFold(n_splits=5)
    preds: dict[str, np.ndarray] = {"M0_BaseRate": np.zeros(n, dtype=float)}
    for k in eval_specs:
        preds[k] = np.zeros(n, dtype=float)
    fold_ids = np.zeros(n, dtype=int)

    for fold_idx, (tr_idx, te_idx) in enumerate(outer_gkf.split(df, y, g)):
        fold_ids[te_idx] = fold_idx
        tr_df, te_df = df.iloc[tr_idx], df.iloc[te_idx]
        y_tr, g_tr = y[tr_idx], g[tr_idx]
        preds["M0_BaseRate"][te_idx] = float(y_tr.mean())
        inner_gkf = GroupKFold(n_splits=4)

        for name, kind, cats, nums in [(k, *v) for k, v in eval_specs.items()]:
            if kind == "logistic":
                m = _make_logistic(cats, nums).fit(tr_df, y_tr)
                preds[name][te_idx] = m.predict_proba(te_df)[:, 1]
            else:
                oof = np.zeros(len(tr_df), dtype=float)
                for itr, ival in inner_gkf.split(tr_df, y_tr, g_tr):
                    m = _make_gbdt(cats, nums).fit(tr_df.iloc[itr], y_tr[itr])
                    oof[ival] = m.predict_proba(tr_df.iloc[ival])[:, 1]
                platt = _fit_platt_scaling(oof, y_tr)
                full_m = _make_gbdt(cats, nums).fit(tr_df, y_tr)
                raw_p = np.clip(full_m.predict_proba(te_df)[:, 1], 1e-5, 1.0 - 1e-5)
                preds[name][te_idx] = platt.predict_proba(logit(raw_p).reshape(-1, 1))[:, 1]

    # Fold-averaged ROC-AUC (fixes cross-fold pooling artifact where M0 < 0.50!)
    summary_models: dict[str, Any] = {}
    for name, p in preds.items():
        fold_aucs = []
        for f in range(5):
            m = fold_ids == f
            if len(np.unique(y[m])) == 2:
                fold_aucs.append(float(roc_auc_score(y[m], p[m])))
        summary_models[name] = {
            "brier": round(float(brier_score_loss(y, p)), 4),
            "pooled_auc": round(float(roc_auc_score(y, p)), 4),
            "fold_mean_auc": round(float(np.mean(fold_aucs)), 4),
            "fold_std_auc": round(float(np.std(fold_aucs)), 4),
        }

    # Rally-cluster & Broadcast-cluster paired bootstrap (B = 2000) for ΔBrier
    rng = np.random.default_rng(42)
    uniq_rallies = np.unique(rallies)
    rally_to_idx = [np.where(rallies == r)[0] for r in uniq_rallies]
    uniq_vids = np.unique(g)
    vid_to_idx = [np.where(g == v)[0] for v in uniq_vids]

    def paired_cluster_bootstrap(p_a: np.ndarray, p_b: np.ndarray, clusters: list[np.ndarray], B: int = 2000) -> dict[str, Any]:
        # Negative delta means p_a has LOWER (better) Brier score than p_b
        sq_a = (p_a - y) ** 2
        sq_b = (p_b - y) ** 2
        obs_diff = float(np.mean(sq_a - sq_b))
        # Pre-aggregate sums & counts per cluster for fast exact cluster resampling
        cl_diff_sum = np.array([float(np.sum(sq_a[idx] - sq_b[idx])) for idx in clusters])
        cl_cnt = np.array([len(idx) for idx in clusters], dtype=float)
        k = len(clusters)
        draws = rng.integers(0, k, size=(B, k))
        boot_diffs = cl_diff_sum[draws].sum(axis=1) / cl_cnt[draws].sum(axis=1)
        ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])
        p_one_sided = float(np.mean(boot_diffs >= 0.0))
        return {
            "obs_delta_brier": round(obs_diff, 5),
            "ci95": [round(float(ci_lo), 5), round(float(ci_hi), 5)],
            "p_one_sided_a_better_than_b": round(p_one_sided, 4),
        }

    p_best = preds["F2_Plus_3D_Pose_DropF3"]
    paired_tests = {}
    for comp in ["M0_BaseRate", "F1_Turn_Score_Only", "F3_Plus_Continuous_3D_SpinHz", "M2_Linear_Logistic_F4"]:
        paired_tests[f"F2PlusPose_vs_{comp}"] = {
            "rally_cluster_bootstrap_359": paired_cluster_bootstrap(p_best, preds[comp], rally_to_idx),
            "broadcast_cluster_bootstrap_11": paired_cluster_bootstrap(p_best, preds[comp], vid_to_idx),
        }

    return {"models": summary_models, "paired_tests": paired_tests}


# ---------------------------------------------------------------------------
# Audit B: Unlabeled v_x Hit-Proposal Detector + +/-5-Frame Jitter Sensitivity
# ---------------------------------------------------------------------------
def detect_unlabeled_hits_vx(track: dict[int, tuple[float, float]]) -> list[tuple[int, str]]:
    """
    Pure zero-label horizontal ball velocity-reversal hit detector on 120fps 2D ball tracks.
    Finds frames where smoothed horizontal ball velocity v_x reverses direction (left <-> right),
    plus rally-opening hits after >120-frame tracking gaps, and attributes player side from x vs x_mid.
    """
    if len(track) < 10:
        return []
    frames = np.array(sorted(track.keys()), dtype=np.int64)
    xs = np.array([track[f][0] for f in frames], dtype=np.float64)
    x_mid = float(np.median(xs))
    half_span = max(float(np.percentile(xs, 90) - np.percentile(xs, 10)) * 0.5, 150.0)

    # Split into continuous tracked segments (gap <= 15 frames)
    segs: list[tuple[np.ndarray, np.ndarray]] = []
    start = 0
    for i in range(1, len(frames)):
        if frames[i] - frames[i - 1] > 15:
            if i - start >= 6:
                segs.append((frames[start:i], xs[start:i]))
            start = i
    if len(frames) - start >= 6:
        segs.append((frames[start:], xs[start:]))

    proposals: list[tuple[int, str]] = []
    for seg_f, seg_x in segs:
        # 5-point moving average to damp pixel tracker jitter
        kernel = np.ones(5) / 5.0
        sm_x = np.convolve(np.pad(seg_x, 2, mode="edge"), kernel, mode="valid")
        vx = np.diff(sm_x) / np.maximum(np.diff(seg_f), 1)

        # Look for local horizontal extrema (v_x crossing 0 with meaningful pre/post speed)
        w = 4
        for i in range(w, len(vx) - w):
            v_pre = float(np.mean(vx[i - w : i]))
            v_post = float(np.mean(vx[i : i + w]))
            # Left player hit: incoming v_x < -1.5 px/frame -> outgoing v_x > +1.5 px/frame near left end
            if v_pre < -1.2 and v_post > 1.2 and (seg_x[i] < x_mid - 0.15 * half_span):
                proposals.append((int(seg_f[i]), "left"))
            # Right player hit: incoming v_x > +1.2 -> outgoing v_x < -1.2 near right end
            elif v_pre > 1.2 and v_post < -1.2 and (seg_x[i] > x_mid + 0.15 * half_span):
                proposals.append((int(seg_f[i]), "right"))

    # Non-maximum suppression within 18 frames (150 ms)
    proposals.sort(key=lambda t: t[0])
    dedup: list[tuple[int, str]] = []
    for f, side in proposals:
        if not dedup or (f - dedup[-1][0] >= 18):
            dedup.append((f, side))
    return dedup


def run_audit_b_unlabeled_hits(test_recs: list[dict[str, Any]]) -> dict[str, Any]:
    by_vid: dict[str, list[dict[str, Any]]] = {}
    for r in test_recs:
        by_vid.setdefault(r["video_id"], []).append(r)

    results_by_tol = {}
    for tol in (5, 10, 15):
        tp_all, fp_all, fn_all = 0, 0, 0
        tp_rally, fn_rally = 0, 0
        side_correct = 0
        abs_errs: list[int] = []

        for vid, recs in sorted(by_vid.items()):
            track = _load_video_ball_track(vid)
            props = detect_unlabeled_hits_vx(track)
            gt = sorted(
                [(int(r["frame"]), "right" if r["player_side"] == "xright" else r["player_side"], r["technique"]) for r in recs],
                key=lambda t: t[0],
            )
            used_prop: set[int] = set()
            for gf, gside, gtech in gt:
                best_j = -1
                best_err = 999999
                for j, (pf, pside) in enumerate(props):
                    if j in used_prop:
                        continue
                    err = abs(pf - gf)
                    if err <= tol and err < best_err:
                        best_err = err
                        best_j = j
                if best_j >= 0:
                    used_prop.add(best_j)
                    tp_all += 1
                    abs_errs.append(best_err)
                    if props[best_j][1] == gside:
                        side_correct += 1
                    if gtech != "serve":
                        tp_rally += 1
                else:
                    fn_all += 1
                    if gtech != "serve":
                        fn_rally += 1
            fp_all += len(props) - len(used_prop)

        prec = tp_all / max(tp_all + fp_all, 1)
        rec = tp_all / max(tp_all + fn_all, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        rec_non_serve = tp_rally / max(tp_rally + fn_rally, 1)
        results_by_tol[f"tol_pm{tol}_frames"] = {
            "precision_pct": round(prec * 100.0, 2),
            "recall_all_strokes_pct": round(rec * 100.0, 2),
            "recall_in_play_non_serve_pct": round(rec_non_serve * 100.0, 2),
            "f1_all_pct": round(f1 * 100.0, 2),
            "side_attribution_acc_pct": round((side_correct / max(tp_all, 1)) * 100.0, 2),
            "median_frame_err": round(float(np.median(abs_errs)), 2) if abs_errs else None,
            "tp": tp_all,
            "fp": fp_all,
            "fn": fn_all,
        }
    return results_by_tol


@torch.no_grad()
def get_jittered_videomae_probs(
    teacher: VideoMAETeacherV2, records: list[dict[str, Any]], device: torch.device, seed: int
) -> np.ndarray:
    """Simulates +/-3 to +/-6 raw-frame hit-proposal jitter by shifting the 16-frame stride-3 clip by {-1, 0, +1} frames."""
    rng = np.random.default_rng(seed)
    ds = InMemoryStrokeDataset(records, STRIPS_DIR, augment=False)
    loader = DataLoader(ds, batch_size=24, shuffle=False)
    probs = []
    for b in loader:
        x = b["pixel_values"].to(device)  # (B, 16, 3, 224, 224)
        shifts = rng.integers(-1, 2, size=x.shape[0])
        x_jit = x.clone()
        for i, sh in enumerate(shifts):
            if sh == -1:
                x_jit[i] = torch.cat([x[i : i + 1, :1], x[i : i + 1, :-1]], dim=1)[0]
            elif sh == 1:
                x_jit[i] = torch.cat([x[i : i + 1, 1:], x[i : i + 1, -1:]], dim=1)[0]
        pj = torch.softmax(teacher(x_jit)[0].float(), dim=-1)
        pj_f = torch.softmax(teacher(torch.flip(x_jit, dims=[4]))[0].float(), dim=-1)
        _, pt = _marginalize_joint12((0.5 * (pj + pj_f)).cpu().numpy())
        probs.append(pt)
    return np.concatenate(probs, axis=0)


# ---------------------------------------------------------------------------
# Audit C & D: P_ball-Only, Logit-Adjusted Prior Macro-F1, Per-Video & APS Conformal
# ---------------------------------------------------------------------------
def _fuse_probs(pv: np.ndarray, pb: np.ndarray, w_ball: float, log_prior: np.ndarray, tau_prior: float) -> np.ndarray:
    u = np.log(np.clip(pv, 1e-4, 1.0)) + w_ball * (np.log(np.clip(pb, 1e-4, 1.0)) - tau_prior * log_prior[None, :])
    u -= u.max(axis=1, keepdims=True)
    p = np.exp(u)
    return p / p.sum(axis=1, keepdims=True)


def run_conformal_audit(
    p_cal: np.ndarray, y_cal: np.ndarray, p_test: np.ndarray, y_test: np.ndarray, vids_test: list[str]
) -> dict[str, Any]:
    n_cal = len(y_cal)
    v_arr = np.array(vids_test)
    out: dict[str, Any] = {"marginal_scp": {}, "aps_romano2020": {}}

    # 1. Standard Marginal Split Conformal Prediction (s = 1 - p_y)
    s_cal = 1.0 - p_cal[np.arange(n_cal), y_cal]
    for alpha in (0.10, 0.05):
        q_lvl = min(np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal, 1.0)
        q_hat = float(np.quantile(s_cal, q_lvl, method="higher"))
        sets = (1.0 - p_test) <= q_hat
        for i in range(len(y_test)):
            if not sets[i].any():
                sets[i, p_test[i].argmax()] = True
        hit = np.array([bool(sets[i, y_test[i]]) for i in range(len(y_test))])
        per_vid = {v: round(float(hit[v_arr == v].mean()) * 100.0, 1) for v in sorted(set(vids_test))}
        per_cls = {
            IDX_TO_TECH[c]: round(float(hit[y_test == c].mean()) * 100.0, 1)
            for c in range(6)
            if (y_test == c).any()
        }
        sizes = sets.sum(axis=1)
        out["marginal_scp"][f"target_{int((1-alpha)*100)}"] = {
            "overall_cov_pct": round(float(hit.mean()) * 100.0, 2),
            "per_video_mean_pct": round(float(np.mean(list(per_vid.values()))), 2),
            "per_video_std_pct": round(float(np.std(list(per_vid.values()))), 2),
            "per_video_cov": per_vid,
            "per_class_cov": per_cls,
            "avg_set_size": round(float(sizes.mean()), 2),
            "pct_singleton": round(float((sizes == 1).mean()) * 100.0, 1),
        }

    # 2. Adaptive Prediction Sets (APS, Romano et al. NeurIPS 2020) — better class-conditional coverage!
    def aps_scores(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
        scores = np.zeros(len(labels), dtype=np.float64)
        for i in range(len(labels)):
            order = np.argsort(-probs[i])
            cumsum = np.cumsum(probs[i][order])
            pos = int(np.where(order == labels[i])[0][0])
            scores[i] = float(cumsum[pos])
        return scores

    aps_cal = aps_scores(p_cal, y_cal)
    for alpha in (0.10, 0.05):
        q_lvl = min(np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal, 1.0)
        q_hat = float(np.quantile(aps_cal, q_lvl, method="higher"))
        sets = np.zeros_like(p_test, dtype=bool)
        for i in range(len(y_test)):
            order = np.argsort(-p_test[i])
            cumsum = np.cumsum(p_test[i][order])
            # Include sorted classes until cumulative probability >= q_hat
            k_inc = int(np.searchsorted(cumsum, q_hat, side="left")) + 1
            k_inc = max(1, min(k_inc, p_test.shape[1]))
            sets[i, order[:k_inc]] = True
        hit = np.array([bool(sets[i, y_test[i]]) for i in range(len(y_test))])
        per_vid = {v: round(float(hit[v_arr == v].mean()) * 100.0, 1) for v in sorted(set(vids_test))}
        per_cls = {
            IDX_TO_TECH[c]: round(float(hit[y_test == c].mean()) * 100.0, 1)
            for c in range(6)
            if (y_test == c).any()
        }
        sizes = sets.sum(axis=1)
        out["aps_romano2020"][f"target_{int((1-alpha)*100)}"] = {
            "overall_cov_pct": round(float(hit.mean()) * 100.0, 2),
            "per_video_mean_pct": round(float(np.mean(list(per_vid.values()))), 2),
            "per_video_std_pct": round(float(np.std(list(per_vid.values()))), 2),
            "per_video_cov": per_vid,
            "per_class_cov": per_cls,
            "avg_set_size": round(float(sizes.mean()), 2),
            "pct_singleton": round(float((sizes == 1).mean()) * 100.0, 1),
        }

    return out


def main() -> None:
    t0 = time.perf_counter()
    print("=== Running Reviewer #2 Hardening Suite (Audits A, B, C, D) ===", flush=True)

    # Audit A: Stage 2b TT4D Bootstrap & Fold-Averaged AUC
    print("\n[Audit A] Stage 2b TT4D Fold-Averaged AUC & Cluster-Bootstrapped 95% CIs...", flush=True)
    audit_a = run_audit_a_tt4d_bootstrap()
    print(json.dumps(audit_a, indent=2), flush=True)

    # Load Vision splits
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    train_recs = [r for r in manifest if r["official_split"] == "train" and r["video_id"] != "train/game_4"]
    val_recs = [r for r in manifest if r["video_id"] == "train/game_4"]
    test_recs = [r for r in manifest if r["official_split"] == "test"]

    y_tr = np.array([TECH_TO_IDX[r["technique"]] for r in train_recs], dtype=np.int64)
    y_va = np.array([TECH_TO_IDX[r["technique"]] for r in val_recs], dtype=np.int64)
    y_te = np.array([TECH_TO_IDX[r["technique"]] for r in test_recs], dtype=np.int64)
    vids_te = [r["video_id"] for r in test_recs]

    # Audit B: Unlabeled v_x Hit-Proposal Detection
    print("\n[Audit B] Unlabeled 2D Ball Velocity-Reversal Hit Proposal...", flush=True)
    audit_b_hits = run_audit_b_unlabeled_hits(test_recs)
    print(json.dumps(audit_b_hits, indent=2), flush=True)

    # Fit P_ball on train_recs
    X_tr, _ = extract_whole_rally_features(train_recs)
    X_va, _ = extract_whole_rally_features(val_recs)
    X_te, _ = extract_whole_rally_features(test_recs)
    ball_clf = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=0.3, max_iter=1000))]).fit(X_tr, y_tr)
    pb_va = ball_clf.predict_proba(X_va)
    pb_te = ball_clf.predict_proba(X_te)

    # Standalone P_ball-only ablation (Critique 4)
    pred_ball_only = pb_te.argmax(axis=1)
    p_ball_only_metrics = {
        "tech6_acc_pct": round(float(accuracy_score(y_te, pred_ball_only)) * 100.0, 2),
        "tech6_macro_f1_pct": round(float(f1_score(y_te, pred_ball_only, average="macro", zero_division=0)) * 100.0, 2),
        "serve_f1_pct": round(float(f1_score(y_te == 0, pred_ball_only == 0)) * 100.0, 2),
    }

    # Load VideoMAE V2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher = VideoMAETeacherV2(unfreeze_last_n=6).to(device)
    teacher.load_state_dict(torch.load(ARTIFACTS_DIR / "teacher_videomae_v2.pt", map_location=device, weights_only=True))
    teacher.eval()
    _, pv_va = get_videomae_tech_probs(teacher, val_recs, device, use_tta=True)
    _, pv_te = get_videomae_tech_probs(teacher, test_recs, device, use_tta=True)

    # Audit C: Logit-Adjusted Prior Calibration (Critique 5 — tuned strictly on game_4!)
    pi_train = np.bincount(y_tr, minlength=6).astype(np.float64) / len(y_tr)
    log_prior = np.log(np.clip(pi_train, 1e-6, 1.0))

    best_score, best_cfg = -1.0, (0.6, 0.0)
    for w_b in (0.3, 0.45, 0.6, 0.8):
        for tau in (0.0, 0.25, 0.4, 0.6, 0.8):
            p_v = _fuse_probs(pv_va, pb_va, w_b, log_prior, tau)
            pr_v = p_v.argmax(axis=1)
            sc = 0.5 * accuracy_score(y_va, pr_v) + 0.5 * f1_score(y_va, pr_v, average="macro", zero_division=0)
            if sc > best_score:
                best_score = sc
                best_cfg = (w_b, tau)

    w_opt, tau_opt = best_cfg
    p_va_la = _fuse_probs(pv_va, pb_va, w_opt, log_prior, tau_opt)
    p_te_la = _fuse_probs(pv_te, pb_te, w_opt, log_prior, tau_opt)
    pred_la = p_te_la.argmax(axis=1)

    p_va_unw = _fuse_probs(pv_va, pb_va, 0.6, log_prior, 0.0)
    p_te_unw = _fuse_probs(pv_te, pb_te, 0.6, log_prior, 0.0)

    audit_c = {
        "p_ball_only_test": p_ball_only_metrics,
        "val_tuned_logit_adj": {"w_ball": w_opt, "tau_prior": tau_opt},
        "logit_adjusted_fusion_test": {
            "tech6_acc_pct": round(float(accuracy_score(y_te, pred_la)) * 100.0, 2),
            "tech6_macro_f1_pct": round(float(f1_score(y_te, pred_la, average="macro", zero_division=0)) * 100.0, 2),
            "serve_f1_pct": round(float(f1_score(y_te == 0, pred_la == 0)) * 100.0, 2),
            "per_class_f1": {
                IDX_TO_TECH[c]: round(float(f1_score(y_te == c, pred_la == c, zero_division=0)) * 100.0, 1)
                for c in range(6)
            },
        },
    }
    print("\n[Audit C] P_ball-Only & Logit-Adjusted Prior Fusion:", flush=True)
    print(json.dumps(audit_c, indent=2), flush=True)

    # Audit B (Part 2): +/-5-Frame Timestamp Jitter Sensitivity on Step 3e (3 seeds averaged)
    print("\n[Audit B2] Timestamp Jitter (+/-5 raw frames on ball lookup + +/-3 frames on VideoMAE clip)...", flush=True)
    jit_accs, jit_f1s, jit_serve_f1s = [], [], []
    for seed in (101, 202, 303):
        rng = np.random.default_rng(seed)
        jit_recs = []
        for r in test_recs:
            rc = dict(r)
            rc["frame"] = max(0, int(r["frame"]) + int(rng.integers(-5, 6)))
            jit_recs.append(rc)
        X_jit, _ = extract_whole_rally_features(jit_recs)
        pb_jit = ball_clf.predict_proba(X_jit)
        pv_jit = get_jittered_videomae_probs(teacher, test_recs, device, seed=seed)
        p_jit = _fuse_probs(pv_jit, pb_jit, 0.6, log_prior, 0.0)
        pr_jit = p_jit.argmax(axis=1)
        jit_accs.append(float(accuracy_score(y_te, pr_jit)) * 100.0)
        jit_f1s.append(float(f1_score(y_te, pr_jit, average="macro", zero_division=0)) * 100.0)
        jit_serve_f1s.append(float(f1_score(y_te == 0, pr_jit == 0)) * 100.0)

    audit_b_jitter = {
        "clean_tech6_acc_pct": round(float(accuracy_score(y_te, p_te_unw.argmax(axis=1))) * 100.0, 2),
        "jitter_pm5_tech6_acc_mean_pct": round(float(np.mean(jit_accs)), 2),
        "jitter_pm5_tech6_acc_std_pct": round(float(np.std(jit_accs)), 2),
        "jitter_pm5_macro_f1_mean_pct": round(float(np.mean(jit_f1s)), 2),
        "jitter_pm5_serve_f1_mean_pct": round(float(np.mean(jit_serve_f1s)), 2),
    }
    print(json.dumps(audit_b_jitter, indent=2), flush=True)

    # Audit D: Per-Video & Class-Conditional Conformal Coverage (Marginal SCP vs. APS)
    print("\n[Audit D] Per-Video & Class-Conditional Conformal Coverage (Marginal SCP vs. APS)...", flush=True)
    audit_d = run_conformal_audit(p_va_unw, y_va, p_te_unw, y_te, vids_te)
    print(json.dumps(audit_d, indent=2), flush=True)

    full_out = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "audit_a_tt4d_bootstrap": audit_a,
        "audit_b_unlabeled_hits": audit_b_hits,
        "audit_b_jitter_sensitivity": audit_b_jitter,
        "audit_c_pball_and_logit_adj": audit_c,
        "audit_d_conformal_per_video_and_aps": audit_d,
    }
    out_path = ARTIFACTS_DIR / "reviewer2_hardening_results.json"
    out_path.write_text(json.dumps(full_out, indent=2), encoding="utf-8")
    print(f"\nSaved complete Reviewer #2 Hardening JSON to {out_path} in {full_out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
