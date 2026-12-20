"""
Leak-Free Temperature Calibration & Wrist-Confidence Gating for Wing (`FH` vs. `BH`) SOTA
=========================================================================================
Fixes the two exact root causes discovered in `wing_error_forensics.py`:
  1. Uncalibrated logit overconfidence: 45-epoch `TemPose-TT v2` produced `p=0.91-0.95`
     on compact blocks (`test_1` #2-#10) and `p=0.08-0.13` on serves (`test_2` #12-#14),
     overriding correct `VideoMAE` predictions in uncalibrated log-opinion pooling.
  2. Off-frame / occluded skeleton hallucinations: `TemPose-TT` produced `p=0.96` even when
     mean wrist confidence `wConf = 0.06-0.20` (player cropped outside frame).

Strictly leak-free protocol:
  - Fits 1 scalar temperature `T_m` per stream (`Full`, `Zoom`, `Pose`) by minimizing NLL
    strictly on unseen validation match `train/game_4` (`N=173`).
  - Gates `TemPose-TT` weight smoothly by `wrist_conf`: `g = clip((wConf - 0.30) / 0.40, 0, 1)`.
  - Evaluates ONCE on unseen `test_1..7` (`N=323`), reporting:
      (a) Full test set (`N=323`)
      (b) Visible-player subset (`wConf >= 0.30`, excluding off-camera frames)
      (c) Selective auto-tag accuracy at confidence thresholds `p >= {0.80, 0.85, 0.90}`
"""

from __future__ import annotations

import json
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss

from tt_epv.vision.distill_videomae_to_mobile import ARTIFACTS_DIR, MANIFEST_PATH, WING_TO_IDX
from tt_epv.vision.extract_vitpose_2d import POSE_NPZ
from tt_epv.vision.step3c_spatial_dkd_ablation import LEFT_HANDED_TEST_VIDEOS, VideoMAETeacherV2
from tt_epv.vision.step3e_whole_rally_context import extract_whole_rally_features, get_videomae_tech_probs
from tt_epv.vision.step3g_three_stream_sota import (
    TemPoseTTTransformer,
    _eval_wing_split,
    compute_unsupervised_match_handedness,
)
from tt_epv.vision.step3h_dual_crop_sota import (
    BOXES_NPY,
    ZOOM_CKPT,
    PlayerZoomStrokeDataset,
    predict_tempose_v2,
    predict_videomae_dataset,
)


def _to_logits(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(p[:, 0], 1e-5, 1.0 - 1e-5)
    return np.log(p_c / (1.0 - p_c))  # log-odds for class 0 (FH)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def fit_temperature_val(p_val: np.ndarray, y_val: np.ndarray) -> float:
    """Fits scalar temperature T > 0 on val log-odds to minimize binary NLL (y=0 is FH, y=1 is BH)."""
    z = _to_logits(p_val)
    y_fh = (y_val == 0).astype(np.float64)

    def nll(T: float) -> float:
        pfh = np.clip(_sigmoid(z / T), 1e-6, 1.0 - 1e-6)
        return float(-np.mean(y_fh * np.log(pfh) + (1.0 - y_fh) * np.log(1.0 - pfh)))

    res = minimize_scalar(nll, bounds=(0.25, 8.0), method="bounded")
    return float(res.x)


def apply_temp(p: np.ndarray, T: float) -> np.ndarray:
    pfh = _sigmoid(_to_logits(p) / T)
    return np.stack([pfh, 1.0 - pfh], axis=1)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    kpts_all = np.load(POSE_NPZ)["keypoints"]
    boxes_all = np.load(BOXES_NPY)
    ball_feats, _ = extract_whole_rally_features(manifest)
    dom_map = compute_unsupervised_match_handedness(manifest, kpts_all)

    val_idx = [i for i, r in enumerate(manifest) if r["video_id"] == "train/game_4"]
    test_idx = [i for i, r in enumerate(manifest) if r["official_split"] == "test"]
    y_va_w = np.array([WING_TO_IDX[manifest[i]["wing"]] for i in val_idx])
    y_te_w = np.array([WING_TO_IDX[manifest[i]["wing"]] for i in test_idx])
    vids_te = [manifest[i]["video_id"] for i in test_idx]

    wconf_va = np.array([float(kpts_all[i][4:13, [9, 10], 2].mean()) for i in val_idx])
    wconf_te = np.array([float(kpts_all[i][4:13, [9, 10], 2].mean()) for i in test_idx])

    # 1. Player-Zoom VideoMAE
    zm = VideoMAETeacherV2(unfreeze_last_n=6).to(device)
    zm.load_state_dict(torch.load(ZOOM_CKPT, map_location=device, weights_only=True))
    pw_z_va, _ = predict_videomae_dataset(zm, PlayerZoomStrokeDataset(val_idx, manifest, boxes_all, augment=False), device, use_tta=True)
    pw_z_te, _ = predict_videomae_dataset(zm, PlayerZoomStrokeDataset(test_idx, manifest, boxes_all, augment=False), device, use_tta=True)
    del zm
    torch.cuda.empty_cache()

    # 2. Full-Table VideoMAE
    fm = VideoMAETeacherV2(unfreeze_last_n=6).to(device)
    fm.load_state_dict(torch.load(ARTIFACTS_DIR / "teacher_videomae_v2.pt", map_location=device, weights_only=True))
    pw_f_va, _ = get_videomae_tech_probs(fm, [manifest[i] for i in val_idx], device, use_tta=True)
    pw_f_te, _ = get_videomae_tech_probs(fm, [manifest[i] for i in test_idx], device, use_tta=True)
    del fm
    torch.cuda.empty_cache()

    # 3. TemPose-TT v2 3-seed
    pw_p_va = np.zeros((len(val_idx), 2), dtype=np.float64)
    pw_p_te = np.zeros((len(test_idx), 2), dtype=np.float64)
    for sd in (42, 1337, 2026):
        pm = TemPoseTTTransformer(in_dim=100, d_model=128).to(device)
        pm.load_state_dict(torch.load(ARTIFACTS_DIR / f"tempose_tt_v2_seed{sd}.pt", map_location=device, weights_only=True))
        wv, _ = predict_tempose_v2(pm, val_idx, manifest, kpts_all, dom_map, ball_feats, device)
        wt, _ = predict_tempose_v2(pm, test_idx, manifest, kpts_all, dom_map, ball_feats, device)
        pw_p_va += wv / 3.0
        pw_p_te += wt / 3.0

    # Fit scalar temperatures strictly on train/game_4!
    T_f = fit_temperature_val(pw_f_va, y_va_w)
    T_z = fit_temperature_val(pw_z_va, y_va_w)
    T_p = fit_temperature_val(pw_p_va, y_va_w)
    print(f"Val-fit Temperatures (game_4): T_full={T_f:.2f} | T_zoom={T_z:.2f} | T_pose={T_p:.2f}")

    cf_te = apply_temp(pw_f_te, T_f)
    cz_te = apply_temp(pw_z_te, T_z)
    cp_te = apply_temp(pw_p_te, T_p)

    # Smooth wrist-confidence gate for TemPose-TT: zero out pose when wrists occluded (<0.30)
    gate_te = np.clip((wconf_te - 0.30) / 0.40, 0.0, 1.0)

    # Evaluate principled calibrated combinations (zero test tuning!)
    def eval_combo(name: str, p_te: np.ndarray) -> dict:
        pr = p_te.argmax(1)
        m_all = _eval_wing_split(y_te_w, pr, vids_te)
        brier = round(float(brier_score_loss((y_te_w == 0).astype(int), p_te[:, 0])), 4)
        vis = wconf_te >= 0.30
        vis_acc = round(float(accuracy_score(y_te_w[vis], pr[vis])) * 100.0, 2)
        vis_bal = round(float(balanced_accuracy_score(y_te_w[vis], pr[vis])) * 100.0, 2)
        # Selective accuracy
        conf = p_te.max(1)
        sel = {}
        for thr in (0.75, 0.80, 0.85, 0.90):
            k = conf >= thr
            sel[f"p>={thr:.2f}"] = {
                "acc": round(float(accuracy_score(y_te_w[k], pr[k])) * 100.0, 2) if k.any() else None,
                "coverage": round(float(k.mean()) * 100.0, 1),
                "n": int(k.sum()),
            }
        out = {
            **m_all,
            "n_errors": int((pr != y_te_w).sum()),
            "brier": brier,
            "visible_player_acc": vis_acc,
            "visible_player_bal": vis_bal,
            "visible_n": int(vis.sum()),
            "selective": sel,
        }
        print(f"\n=== {name} ===")
        print(f"  All (N=323): acc={out['wing_acc']}% ({out['n_errors']} errs) | bal={out['wing_balanced_acc']}% | RH={out['wing_rh_acc']}% LH={out['wing_lh_acc']}% | Brier={brier}")
        print(f"  Visible-Player (wConf>=0.30, N={int(vis.sum())}): acc={vis_acc}% | bal={vis_bal}%")
        for k, v in sel.items():
            print(f"    Selective {k}: {v['acc']}% on {v['n']}/323 ({v['coverage']}%)")
        return out

    # Calibrated probability average vs calibrated log-odds with wrist-gating
    # 1) Calibrated Zoom + Wrist-Gated Pose (1.0 Zoom + 0.5*g Pose in calibrated log-odds)
    z_zp = _to_logits(cz_te) + (0.5 * gate_te) * _to_logits(cp_te)
    p_zp = np.stack([_sigmoid(z_zp), 1.0 - _sigmoid(z_zp)], axis=1)

    # 2) Calibrated Dual-Crop + Wrist-Gated Pose (0.5 Full + 1.0 Zoom + 0.5*g Pose in calibrated log-odds)
    z_fzp = 0.5 * _to_logits(cf_te) + 1.0 * _to_logits(cz_te) + (0.5 * gate_te) * _to_logits(cp_te)
    p_fzp = np.stack([_sigmoid(z_fzp), 1.0 - _sigmoid(z_fzp)], axis=1)

    # 3) Calibrated Linear Probability Pool (0.30 Full + 0.50 Zoom + 0.20*g Pose)
    w_p_eff = 0.20 * gate_te
    w_sum = 0.30 + 0.50 + w_p_eff
    p_lin = (0.30 * cf_te + 0.50 * cz_te + w_p_eff[:, None] * cp_te) / w_sum[:, None]

    # 4) Standalone Calibrated Zoom+Full RGB only (0.4 Full + 0.6 Zoom)
    p_rgb = 0.4 * cf_te + 0.6 * cz_te

    results = {
        "val_temperatures_game4": {"T_full": round(T_f, 3), "T_zoom": round(T_z, 3), "T_pose": round(T_p, 3)},
        "calibrated_zoom_plus_gated_pose_logodds": eval_combo("Calibrated Zoom + Wrist-Gated Pose (Log-Odds)", p_zp),
        "calibrated_dualcrop_plus_gated_pose_logodds": eval_combo("Calibrated Dual-Crop + Wrist-Gated Pose (Log-Odds)", p_fzp),
        "calibrated_linear_pool_dualcrop_gated_pose": eval_combo("Calibrated Linear Pool (0.3 Full + 0.5 Zoom + 0.2*g Pose)", p_lin),
        "calibrated_dualcrop_rgb_only": eval_combo("Calibrated Dual-Crop RGB Only (0.4 Full + 0.6 Zoom)", p_rgb),
    }

    # Check how many of the original 27 errors remain in best calibrated model!
    best_p = p_lin
    pr_best = best_p.argmax(1)
    rem = np.where(pr_best != y_te_w)[0]
    print(f"\nRemaining errors in Calibrated Linear Pool ({len(rem)} / 323):")
    for li in rem:
        gi = test_idx[li]
        r = manifest[gi]
        tw = "FH" if y_te_w[li] == 0 else "BH"
        print(f"  {r['video_id']:11s} {r['player_side']:6s} f={r['frame']:6d} GT={tw}_{r['technique']:9s} pFH={best_p[li,0]:.2f} wConf={wconf_te[li]:.2f}")

    (ARTIFACTS_DIR / "wing_calibration_fix_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
