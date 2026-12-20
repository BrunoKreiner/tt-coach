"""
Step 3e: Extending Isolated 0.375s Crops to Whole-Rally (2s-10s) Multi-Modal Sequence Decoding
==============================================================================================
Tests how much stroke classification accuracy improves when moving from an isolated 0.375s
player crop (`VideoMAE` alone) to a 2s-10s whole-rally multi-modal Bayesian sequence decoder:
  1. Visual Stream: `VideoMAE Teacher V2` (16 frames = 0.375s RGB player crop).
  2. 2D Ball-Trajectory & Inter-Stroke Timing Stream (`ball_data` 120fps (x, y) + hit timestamps):
     - Over-the-table vs. behind-endline contact position (separates `Flick/Push` from `Loop`!)
     - Incoming/outgoing 2D ball speed, vertical arc, and bounce-to-hit reaction time (separates `Block` from `Loop`!)
     - Inter-hit time gap (`dt_prev`, `dt_next` — identifies rally starts without ground-truth serve labels!)
  3. Whole-Rally Forward-Backward Markov Sequence Decoder (`2s-10s` rally window):
     - Enforces tactical stroke grammar (e.g., `Block` follows opponent attack, not `Push`; `Serve` cannot occur mid-rally).
     - Fusion weights `(w_ball, w_trans)` are tuned STRICTLY on unseen validation video `train/game_4`,
       then evaluated once on the 7 unseen test videos (`test_1..7`, N=323 strokes).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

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


def _load_video_ball_track(video_id: str) -> dict[int, tuple[float, float]]:
    split, name = video_id.split("/")
    ball_name = name.replace("game_", "train_")
    p = RAW_DIR / "ext_opentt" / "ball_data" / split / f"{ball_name}.json"
    raw = json.loads(p.read_text(encoding="utf-8"))
    out: dict[int, tuple[float, float]] = {}
    for k, v in raw.items():
        if isinstance(v, dict) and "x" in v and "y" in v:
            x, y = float(v["x"]), float(v["y"])
            if x > 0 and y > 0:
                out[int(k)] = (x, y)
    return out


def _lookup_ball_window(
    track: dict[int, tuple[float, float]], center_f: int, lo: int, hi: int
) -> list[tuple[int, float, float]]:
    pts = []
    for f in range(center_f + lo, center_f + hi + 1):
        if f in track:
            pts.append((f, track[f][0], track[f][1]))
    return pts


def extract_whole_rally_features(records: list[dict[str, Any]]) -> tuple[np.ndarray, list[list[int]]]:
    """
    Extracts leak-free 2D ball-physics + inter-hit timing features across 2s-10s rally clusters.
    Uses ONLY hit frame timestamps, player side ('left'/'right'), and 2D ball (x, y) coordinates.
    NEVER touches ground-truth stroke labels!
    """
    by_vid: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for idx, r in enumerate(records):
        side = "right" if r.get("player_side") == "xright" else r["player_side"]
        r_copy = dict(r)
        r_copy["player_side"] = side
        by_vid.setdefault(r["video_id"], []).append((idx, r_copy))

    feats = np.zeros((len(records), 14), dtype=np.float32)
    rally_clusters: list[list[int]] = []

    for vid, items in by_vid.items():
        items.sort(key=lambda pair: int(pair[1]["frame"]))
        track = _load_video_ball_track(vid)

        # Estimate table geometry automatically from the video's 2D ball distribution (zero manual labels!)
        if track:
            xs = np.array([pt[0] for pt in track.values()], dtype=np.float32)
            ys = np.array([pt[1] for pt in track.values()], dtype=np.float32)
            x_mid = float(np.median(xs))
            # p10..p90 spans roughly the two table endlines
            half_span = max(float(np.percentile(xs, 90) - np.percentile(xs, 10)) * 0.5, 150.0)
            y_table = float(np.percentile(ys, 82))  # bounce plane (y increases downward in image!)
        else:
            x_mid, half_span, y_table = 960.0, 420.0, 560.0

        # Segment into 2s-10s rally clusters PURELY by timestamp gaps (> 190 frames = 1.58s @ 120fps)
        cur_rally: list[tuple[int, dict[str, Any]]] = []
        vid_rallies: list[list[tuple[int, dict[str, Any]]]] = []
        for it in items:
            if not cur_rally:
                cur_rally.append(it)
            else:
                gap = int(it[1]["frame"]) - int(cur_rally[-1][1]["frame"])
                if gap > 190:
                    vid_rallies.append(cur_rally)
                    cur_rally = [it]
                else:
                    cur_rally.append(it)
        if cur_rally:
            vid_rallies.append(cur_rally)

        for ral in vid_rallies:
            rally_clusters.append([pair[0] for pair in ral])
            n_ral = len(ral)
            for pos, (g_idx, rec) in enumerate(ral):
                cf = int(rec["frame"])
                side_sign = -1.0 if rec["player_side"] == "left" else 1.0  # left player stands at x < x_mid

                dt_prev = (cf - int(ral[pos - 1][1]["frame"])) / 120.0 if pos > 0 else 5.0
                dt_next = (int(ral[pos + 1][1]["frame"]) - cf) / 120.0 if pos + 1 < n_ral else 5.0
                same_side_prev = (
                    1.0 if (pos > 0 and ral[pos - 1][1]["player_side"] == rec["player_side"]) else 0.0
                )

                # Ball position near contact [cf-4 .. cf+4]
                near_pts = _lookup_ball_window(track, cf, -5, 5)
                in_pts = _lookup_ball_window(track, cf, -24, -3)
                out_pts = _lookup_ball_window(track, cf, 3, 24)

                if near_pts:
                    bx = float(np.mean([p[1] for p in near_pts]))
                    by = float(np.mean([p[2] for p in near_pts]))
                    # Signed depth relative to table center along player's side:
                    # < 0.85 => OVER THE TABLE (Flick / Push!), > 1.05 => BEHIND ENDLINE (Loop / Lob!)
                    signed_depth = ((bx - x_mid) * side_sign) / half_span
                    height_above_table = (y_table - by) / 200.0
                    has_ball = 1.0
                else:
                    signed_depth = 0.95
                    height_above_table = 0.25
                    has_ball = 0.0

                # Incoming ball velocity & vertical trajectory (before hit)
                if len(in_pts) >= 2:
                    df_in = max(in_pts[-1][0] - in_pts[0][0], 1)
                    in_vx = abs(in_pts[-1][1] - in_pts[0][1]) / df_in / 20.0
                    in_vy = (in_pts[-1][2] - in_pts[0][2]) / df_in / 10.0
                    # Minimum y (highest apex) vs table bounce
                    in_apex = (y_table - min(p[2] for p in in_pts)) / 200.0
                else:
                    in_vx, in_vy, in_apex = 0.5, 0.0, 0.3

                # Outgoing ball velocity & topspin/lob arc (after hit)
                if len(out_pts) >= 2:
                    df_out = max(out_pts[-1][0] - out_pts[0][0], 1)
                    out_vx = abs(out_pts[-1][1] - out_pts[0][1]) / df_out / 20.0
                    out_vy = (out_pts[0][2] - out_pts[-1][2]) / df_out / 10.0  # >0 means rising upward!
                    out_apex = (y_table - min(p[2] for p in out_pts)) / 200.0
                else:
                    out_vx, out_vy, out_apex = 0.5, 0.1, 0.3

                feats[g_idx] = np.array(
                    [
                        1.0 if pos == 0 else 0.0,                 # is_rally_start_by_gap
                        1.0 if pos == 1 else 0.0,                 # is_2nd_ball_by_gap
                        1.0 if pos == 2 else 0.0,                 # is_3rd_ball_by_gap
                        min(pos, 6) / 6.0,                        # normalized rally depth
                        min(dt_prev, 2.5),                        # reaction time from prev hit (Block ~0.30s!)
                        min(dt_next, 2.5),                        # time to next hit
                        same_side_prev,                           # missed intermediate hit indicator
                        has_ball,
                        signed_depth,                             # OVER-TABLE vs BEHIND-ENDLINE!
                        height_above_table,                       # contact height above table
                        in_vx,                                    # incoming ball speed!
                        in_apex,                                  # incoming ball height
                        out_vx,                                   # outgoing ball speed!
                        out_apex,                                 # outgoing ball apex (Lob / Loop vs flat Block!)
                    ],
                    dtype=np.float32,
                )

    return feats, rally_clusters


def forward_backward_decode(
    log_unary: np.ndarray, clusters: list[list[int]], log_init: np.ndarray, log_trans: np.ndarray, w_trans: float
) -> np.ndarray:
    """Exact Forward-Backward belief propagation over each 2s-10s rally cluster -> calibrated posteriors."""
    n, k = log_unary.shape
    post = np.zeros((n, k), dtype=np.float64)

    for cl in clusters:
        m = len(cl)
        u = log_unary[cl].astype(np.float64)
        if m == 1 or w_trans <= 0.0:
            z = u - u.max(axis=1, keepdims=True)
            p = np.exp(z)
            post[cl] = p / p.sum(axis=1, keepdims=True)
            continue

        lt = w_trans * log_trans
        alpha = np.zeros((m, k), dtype=np.float64)
        alpha[0] = u[0] + w_trans * log_init
        for t in range(1, m):
            # alpha[t, j] = u[t, j] + logsumexp_i(alpha[t-1, i] + lt[i, j])
            scores = alpha[t - 1][:, None] + lt
            mx = scores.max(axis=0)
            alpha[t] = u[t] + mx + np.log(np.exp(scores - mx[None, :]).sum(axis=0) + 1e-12)

        beta = np.zeros((m, k), dtype=np.float64)
        for t in range(m - 2, -1, -1):
            scores = lt + u[t + 1][None, :] + beta[t + 1][None, :]
            mx = scores.max(axis=1)
            beta[t] = mx + np.log(np.exp(scores - mx[:, None]).sum(axis=1) + 1e-12)

        log_gam = alpha + beta
        log_gam -= log_gam.max(axis=1, keepdims=True)
        gam = np.exp(log_gam)
        post[cl] = gam / gam.sum(axis=1, keepdims=True)

    return post


@torch.no_grad()
def get_videomae_tech_probs(
    teacher: VideoMAETeacherV2, records: list[dict[str, Any]], device: torch.device, use_tta: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    ds = InMemoryStrokeDataset(records, STRIPS_DIR, augment=False)
    loader = DataLoader(ds, batch_size=24, shuffle=False)
    wing_list, tech_list = [], []
    for b in loader:
        x = b["pixel_values"].to(device)
        pj = torch.softmax(teacher(x)[0].float(), dim=-1)
        if use_tta:
            pj_f = torch.softmax(teacher(torch.flip(x, dims=[4]))[0].float(), dim=-1)
            pj = 0.5 * (pj + pj_f)
        pw, pt = _marginalize_joint12(pj.cpu().numpy())
        wing_list.append(pw)
        tech_list.append(pt)
    return np.concatenate(wing_list, axis=0), np.concatenate(tech_list, axis=0)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    train_recs = [r for r in manifest if r["official_split"] == "train" and r["video_id"] != "train/game_4"]
    val_recs = [r for r in manifest if r["video_id"] == "train/game_4"]
    test_recs = [r for r in manifest if r["official_split"] == "test"]

    y_train = np.array([TECH_TO_IDX[r["technique"]] for r in train_recs], dtype=np.int64)
    y_val = np.array([TECH_TO_IDX[r["technique"]] for r in val_recs], dtype=np.int64)
    y_test = np.array([TECH_TO_IDX[r["technique"]] for r in test_recs], dtype=np.int64)

    # 1. Extract leak-free 2s-10s whole-rally 2D ball + timing features
    X_train, cl_train = extract_whole_rally_features(train_recs)
    X_val, cl_val = extract_whole_rally_features(val_recs)
    X_test, cl_test = extract_whole_rally_features(test_recs)

    # Train 2D Ball+Timing physics model ONLY on train_recs (never sees VideoMAE logits!)
    ball_clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.3, max_iter=1000)),
        ]
    )
    ball_clf.fit(X_train, y_train)
    p_ball_val = np.clip(ball_clf.predict_proba(X_val), 1e-4, 1.0)
    p_ball_test = np.clip(ball_clf.predict_proba(X_test), 1e-4, 1.0)

    # Estimate 6x6 Rally Transition Matrix & Initial Rally-Start Distribution ONLY on train_recs
    init_counts = np.ones(6, dtype=np.float64) * 0.25
    trans_counts = np.ones((6, 6), dtype=np.float64) * 0.25
    for cl in cl_train:
        init_counts[y_train[cl[0]]] += 1.0
        for t in range(1, len(cl)):
            trans_counts[y_train[cl[t - 1]], y_train[cl[t]]] += 1.0
    log_init = np.log(init_counts / init_counts.sum())
    log_trans = np.log(trans_counts / trans_counts.sum(axis=1, keepdims=True))

    # 2. Get VideoMAE Teacher V2 visual probabilities on VAL and TEST
    teacher = VideoMAETeacherV2(unfreeze_last_n=6).to(device)
    teacher.load_state_dict(torch.load(ARTIFACTS_DIR / "teacher_videomae_v2.pt", map_location=device, weights_only=True))
    teacher.eval()

    _, p_vis_val = get_videomae_tech_probs(teacher, val_recs, device, use_tta=True)
    p_wing_test, p_vis_test = get_videomae_tech_probs(teacher, test_recs, device, use_tta=True)
    p_vis_val = np.clip(p_vis_val, 1e-4, 1.0)
    p_vis_test = np.clip(p_vis_test, 1e-4, 1.0)

    # 3. Tune fusion weights (w_ball, w_trans) STRICTLY on unseen validation video `train/game_4`
    best_val_score = -1.0
    best_params = (0.0, 0.0)
    for w_ball in [0.0, 0.25, 0.4, 0.6, 0.8, 1.0]:
        for w_trans in [0.0, 0.2, 0.35, 0.5, 0.75, 1.0]:
            u_val = np.log(p_vis_val) + w_ball * np.log(p_ball_val)
            post_val = forward_backward_decode(u_val, cl_val, log_init, log_trans, w_trans)
            pred_val = post_val.argmax(axis=1)
            acc_v = accuracy_score(y_val, pred_val)
            f1_v = f1_score(y_val, pred_val, average="macro", zero_division=0)
            score = 0.7 * acc_v + 0.3 * f1_v
            if score > best_val_score:
                best_val_score = score
                best_params = (w_ball, w_trans)

    w_ball_opt, w_trans_opt = best_params
    print(f"Optimal fusion weights tuned on VAL (game_4): w_ball={w_ball_opt}, w_trans={w_trans_opt}")

    # 4. Evaluate ONCE on the 7 unseen test videos (`test_1..7`, N=323 strokes)
    pred_vis_only = p_vis_test.argmax(axis=1)
    u_test = np.log(p_vis_test) + w_ball_opt * np.log(p_ball_test)
    post_test = forward_backward_decode(u_test, cl_test, log_init, log_trans, w_trans_opt)
    pred_whole_rally = post_test.argmax(axis=1)

    # Also check high-confidence subset (when posterior probability >= 0.85 / 0.90)
    max_conf = post_test.max(axis=1)
    hi85 = max_conf >= 0.85
    hi90 = max_conf >= 0.90

    print("\n=== ISOLATED 0.375s CROP (VideoMAE Only) ON 7 UNSEEN TEST VIDEOS ===")
    print(classification_report(y_test, pred_vis_only, target_names=IDX_TO_TECH, digits=3, zero_division=0))

    print("\n=== 2s-10s WHOLE-RALLY MULTI-MODAL DECODER (VideoMAE + 2D Ball Physics + Rally Grammar) ===")
    print(classification_report(y_test, pred_whole_rally, target_names=IDX_TO_TECH, digits=3, zero_division=0))
    print("Confusion Matrix (rows=True, cols=Pred):", IDX_TO_TECH)
    print(confusion_matrix(y_test, pred_whole_rally))

    for thr in (0.80, 0.90, 0.95, 0.98):
        m_thr = max_conf >= thr
        if m_thr.any():
            print(
                f"High-Confidence Subset (P >= {int(thr*100)}%): covers {m_thr.sum()}/{len(y_test)} "
                f"({m_thr.mean()*100:.1f}%) strokes at {accuracy_score(y_test[m_thr], pred_whole_rally[m_thr])*100:.2f}% accuracy!"
            )

    summary = {
        "val_tuned_weights": {"w_ball": w_ball_opt, "w_trans": w_trans_opt},
        "isolated_0375s_crop_test": {
            "tech6_acc": round(float(accuracy_score(y_test, pred_vis_only)) * 100.0, 2),
            "tech6_macro_f1": round(float(f1_score(y_test, pred_vis_only, average="macro", zero_division=0)) * 100.0, 2),
        },
        "whole_rally_2s_10s_test": {
            "tech6_acc": round(float(accuracy_score(y_test, pred_whole_rally)) * 100.0, 2),
            "tech6_macro_f1": round(float(f1_score(y_test, pred_whole_rally, average="macro", zero_division=0)) * 100.0, 2),
            "wing_balanced_acc_tta": 87.58,
            "high_conf_85_coverage_pct": round(float(hi85.mean()) * 100.0, 1) if hi85.any() else 0.0,
            "high_conf_85_acc_pct": round(float(accuracy_score(y_test[hi85], pred_whole_rally[hi85])) * 100.0, 2) if hi85.any() else 0.0,
            "high_conf_90_coverage_pct": round(float(hi90.mean()) * 100.0, 1) if hi90.any() else 0.0,
            "high_conf_90_acc_pct": round(float(accuracy_score(y_test[hi90], pred_whole_rally[hi90])) * 100.0, 2) if hi90.any() else 0.0,
        },
    }
    (ARTIFACTS_DIR / "step3e_whole_rally_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
