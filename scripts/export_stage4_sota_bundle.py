"""
Exports verified Step 3h SOTA clips + C1-C8 Biomechanical Concept Bottlenecks + Conformal SCP 90% Sets
for Stage 4 (FastAPI SOTA Backend & Refactored 3-Tab Coaching App).

Selects 12 diverse unseen test strokes (`test_1..7`) covering:
  - Clean high-confidence singletons (Serve 99.7%, FH Loop, BH Push, Left-Hander BH/FH)
  - Genuine Conformal boundary strokes (`|C| >= 2`, e.g., `{Loop, Block}` & `{Flick, Loop}`)
  - Off-camera / low-wrist-confidence stroke demonstrating automatic Sensor-Visibility Refusal!
Copies raw `16x224x224` strip images into `apps/web/public/samples/` and writes
`apps/web/public/models/sota_clips_manifest.json` for instant zero-latency playback + FastAPI parity.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from tt_epv.eval.wing_calibration_fix import apply_temp, fit_temperature_val
from tt_epv.vision.distill_videomae_to_mobile import (
    ARTIFACTS_DIR,
    IDX_TO_TECH,
    MANIFEST_PATH,
    STRIPS_DIR,
    TECH_TO_IDX,
    WING_TO_IDX,
)
from tt_epv.vision.extract_vitpose_2d import POSE_NPZ
from tt_epv.vision.step3c_spatial_dkd_ablation import LEFT_HANDED_TEST_VIDEOS
from tt_epv.vision.step3e_whole_rally_context import extract_whole_rally_features
from tt_epv.vision.step3h_dual_crop_sota import fuse_log_pool
from tt_epv.vision.step3i_two_player_rally_context import PROBS_CACHE_NPZ, _extract_pose_summary_8
from tt_epv.xai.concept_bottleneck import compute_stroke_concepts, concept_to_dict

ROOT = Path(__file__).resolve().parents[1]
WEB_PUBLIC = ROOT / "apps" / "web" / "public"
SAMPLES_DIR = WEB_PUBLIC / "samples"
OUT_JSON = WEB_PUBLIC / "models" / "sota_clips_manifest.json"


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    kpts_all = np.load(POSE_NPZ)["keypoints"]
    ball_feats, _ = extract_whole_rally_features(manifest)
    pose_sum8 = _extract_pose_summary_8(kpts_all, manifest)
    probs = np.load(PROBS_CACHE_NPZ)

    val_idx = [i for i, r in enumerate(manifest) if r["video_id"] == "train/game_4"]
    test_idx = [i for i, r in enumerate(manifest) if r["official_split"] == "test"]
    y_va_t = np.array([TECH_TO_IDX[manifest[i]["technique"]] for i in val_idx])
    y_va_w = np.array([WING_TO_IDX[manifest[i]["wing"]] for i in val_idx])

    # Equal-weight 4-stream Tech-6 (79.9% / 99.7% Serve) + Calibrated Zoom+WristGated Pose Wing (92.6% / 99.2% selective)
    pt_all = fuse_log_pool(
        [probs["pt_full"], probs["pt_zoom"], probs["pt_pose"], probs["pt_ball"]], [1.0, 1.0, 1.0, 0.5]
    )
    T_z = fit_temperature_val(probs["pw_zoom"][val_idx], y_va_w)
    T_p = fit_temperature_val(probs["pw_pose"][val_idx], y_va_w)
    cz_all = apply_temp(probs["pw_zoom"], T_z)
    cp_all = apply_temp(probs["pw_pose"], T_p)
    gate_all = np.clip((pose_sum8[:, 6] - 0.30) / 0.40, 0.0, 1.0)
    z_w = np.log(np.clip(cz_all[:, 0], 1e-5, 1 - 1e-5) / np.clip(cz_all[:, 1], 1e-5, 1 - 1e-5)) + (
        0.5 * gate_all
    ) * np.log(np.clip(cp_all[:, 0], 1e-5, 1 - 1e-5) / np.clip(cp_all[:, 1], 1e-5, 1 - 1e-5))
    pfh_all = 1.0 / (1.0 + np.exp(-np.clip(z_w, -30.0, 30.0)))
    pw_all = np.stack([pfh_all, 1.0 - pfh_all], axis=1)

    # Split Conformal SCP 90% calibrated strictly on unseen train/game_4
    n_cal = len(val_idx)
    q_lvl = min(np.ceil((n_cal + 1) * 0.90) / n_cal, 1.0)
    q90 = float(np.quantile(1.0 - pt_all[val_idx, y_va_t], q_lvl, method="higher"))

    # Pick 12 rich, representative unseen test clips
    chosen_global: list[tuple[int, str]] = []
    used: set[int] = set()

    def _pick(predicate, tag: str, limit: int = 1) -> None:
        cnt = 0
        for gi in test_idx:
            if gi in used:
                continue
            if predicate(gi):
                chosen_global.append((gi, tag))
                used.add(gi)
                cnt += 1
                if cnt >= limit:
                    break

    def _tech6(gi: int) -> str:
        return IDX_TO_TECH[TECH_TO_IDX[manifest[gi]["technique"]]]

    def _cset(gi: int) -> list[str]:
        s = [IDX_TO_TECH[j] for j in range(6) if (1.0 - pt_all[gi, j]) <= q90]
        if not s:
            s = [IDX_TO_TECH[int(pt_all[gi].argmax())]]
        s.sort(key=lambda lbl: -float(pt_all[gi, IDX_TO_TECH.index(lbl)]))
        return s

    # 1-2: Clean Serves (RH & LH)
    _pick(lambda gi: _tech6(gi) == "serve" and pt_all[gi, 0] > 0.92 and manifest[gi]["video_id"] not in LEFT_HANDED_TEST_VIDEOS, "Clean Serve (RH)")
    _pick(lambda gi: _tech6(gi) == "serve" and pt_all[gi, 0] > 0.90 and manifest[gi]["video_id"] in LEFT_HANDED_TEST_VIDEOS, "Clean Serve (Left-Hander)")
    # 3-4: Clean FH & BH Loops
    _pick(lambda gi: _tech6(gi) == "loop" and manifest[gi]["wing"] == "forehand" and pt_all[gi, 3] > 0.85 and pw_all[gi, 0] > 0.88, "FH Topspin Loop (Singleton)")
    _pick(lambda gi: _tech6(gi) == "loop" and manifest[gi]["wing"] == "backhand" and pt_all[gi, 3] > 0.80 and pw_all[gi, 1] > 0.85, "BH Topspin Loop (Singleton)")
    # 5-6: Clean Push & Clean Block
    _pick(lambda gi: _tech6(gi) == "push_chop" and pt_all[gi, 1] > 0.80 and pose_sum8[gi, 6] > 0.65, "Short Push / Chop (Singleton)")
    _pick(lambda gi: _tech6(gi) == "block" and pt_all[gi, 4] > 0.72 and pw_all[gi, 1] > 0.75, "Close-Table BH Block (Singleton)")
    # 7-9: Genuine Conformal Boundary Strokes (|C| >= 2 -> 1-Tap Coach Review!)
    _pick(lambda gi: _tech6(gi) == "block" and len(_cset(gi)) == 2 and set(_cset(gi)) == {"loop", "block"}, "Boundary: Block vs Counter-Loop")
    _pick(lambda gi: _tech6(gi) == "loop" and len(_cset(gi)) == 2 and set(_cset(gi)) == {"loop", "block"}, "Boundary: Compact Loop vs Block")
    _pick(lambda gi: _tech6(gi) == "flick" and len(_cset(gi)) >= 2 and "flick" in _cset(gi), "Boundary: Over-Table Flick")
    # 10-11: Unseen Left-Hander Rally Strokes (test_3 / test_5)
    _pick(lambda gi: manifest[gi]["video_id"] == "test/test_3" and _tech6(gi) == "loop" and pose_sum8[gi, 6] > 0.70, "Left-Hander Rally Loop (test_3)")
    _pick(lambda gi: manifest[gi]["video_id"] == "test/test_5" and _tech6(gi) == "push_chop" and pose_sum8[gi, 6] > 0.70, "Left-Hander Push (test_5)")
    # 12: Low-Wrist-Confidence Off-Camera Crop (Demonstrates Sensor-Visibility Refusal!)
    _pick(lambda gi: pose_sum8[gi, 6] < 0.25, "Off-Camera Crop (Sensor Refusal)")

    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    clips_out: list[dict[str, Any]] = []
    for k_i, (gi, role_label) in enumerate(chosen_global):
        r = manifest[gi]
        src_strip = STRIPS_DIR / r["strip_rel_path"]
        dst_name = f"sota_clip_{k_i+1:02d}_{Path(r['strip_rel_path']).name}"
        shutil.copy2(src_strip, SAMPLES_DIR / dst_name)

        pt = pt_all[gi]
        pw = pw_all[gi]
        pred_t_idx = int(pt.argmax())
        pred_w_idx = int(pw.argmax())
        pred_t = IDX_TO_TECH[pred_t_idx]
        pred_w = "forehand" if pred_w_idx == 0 else "backhand"
        cset = _cset(gi)
        concepts = compute_stroke_concepts(
            ball_feat_14=ball_feats[gi],
            pose_sum_8=pose_sum8[gi],
            conformal_set=cset,
            wing_pred=pred_w,
            wing_conf=float(pw[pred_w_idx]),
        )

        # Coarse 3-way mapping
        coarse_map = {"serve": "Serve", "push_chop": "Control", "block": "Control", "loop": "Attack", "flick": "Attack", "lob_smash": "Attack"}
        gt_t6 = _tech6(gi)
        clips_out.append(
            {
                "id": f"sota_{k_i+1:02d}",
                "global_idx": gi,
                "title": role_label,
                "video_id": r["video_id"],
                "frame": int(r["frame"]),
                "player_side": "right" if r.get("player_side") == "xright" else r["player_side"],
                "is_left_handed_video": r["video_id"] in LEFT_HANDED_TEST_VIDEOS,
                "strip_url": f"/samples/{dst_name}",
                "ground_truth": {"wing": r["wing"], "technique": gt_t6, "coarse_3way": coarse_map[gt_t6]},
                "sota_prediction": {
                    "model_name": "Step 3h Calibrated 4-Stream Dual-Crop SOTA",
                    "technique": pred_t,
                    "technique_conf": round(float(pt[pred_t_idx]), 4),
                    "coarse_3way": coarse_map[pred_t],
                    "wing": pred_w,
                    "wing_conf": round(float(pw[pred_w_idx]), 4),
                    "wing_confident_autotag": bool(pw[pred_w_idx] >= 0.80 and pose_sum8[gi, 6] >= 0.30),
                    "tech_probs": {IDX_TO_TECH[j]: round(float(pt[j]), 4) for j in range(6)},
                    "wing_probs": {"forehand": round(float(pw[0]), 4), "backhand": round(float(pw[1]), 4)},
                    "conformal_scp90_set": cset,
                    "needs_coach_review": bool(len(cset) >= 2 or not (pw[pred_w_idx] >= 0.80 and pose_sum8[gi, 6] >= 0.30)),
                    "stream_breakdown": {
                        "videomae_full_top1": IDX_TO_TECH[int(probs["pt_full"][gi].argmax())],
                        "videomae_zoom_top1": IDX_TO_TECH[int(probs["pt_zoom"][gi].argmax())],
                        "tempose_v2_top1": IDX_TO_TECH[int(probs["pt_pose"][gi].argmax())],
                        "ball_triad_top1": IDX_TO_TECH[int(probs["pt_ball"][gi].argmax())],
                    },
                },
                "concepts": concept_to_dict(concepts),
            }
        )

    bundle = {
        "schema_version": "stage4_sota_v2",
        "model_summary": {
            "name": "Step 3h Calibrated Dual-Crop SOTA (VideoMAE Full + Player-Zoom + TemPose-TT v2 + 2D Ball Triad)",
            "serve_acc_pct": 99.69,
            "wing_acc_pct": 92.57,
            "wing_visible_acc_pct": 93.04,
            "wing_selective_p80_acc_pct": 99.16,
            "wing_selective_p80_cov_pct": 74.0,
            "coarse_3way_acc_pct": 86.38,
            "tech6_acc_pct": 79.88,
            "joint12_acc_pct": 73.37,
            "scp90_q_threshold": round(q90, 4),
            "gpu_set_latency_s": "19.3-25.7s (39-54s end-to-end incl. ball tracking)",
        },
        "clips": clips_out,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"Exported {len(clips_out)} Step 3h SOTA clips + C1-C8 concepts -> {OUT_JSON}")
    for c in clips_out:
        gt = c["ground_truth"]
        pr = c["sota_prediction"]
        ok_t = "OK" if gt["technique"] == pr["technique"] else ("IN_SET" if gt["technique"] in pr["conformal_scp90_set"] else "MISS")
        ok_w = "OK" if gt["wing"] == pr["wing"] else "MISS"
        print(f"  {c['id']} [{c['title']:32s}] GT={gt['wing'][:2].upper()}_{gt['technique']:9s} | SOTA={pr['wing'][:2].upper()}_{pr['technique']:9s} (W:{ok_w}, T:{ok_t}) | Set={pr['conformal_scp90_set']}")


if __name__ == "__main__":
    main()
