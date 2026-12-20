"""
Forensic Wing (Forehand vs. Backhand) Error Audit on Unseen Test Videos (`test_1..7`, N=323).
==============================================================================================
Diagnoses every single Wing misclassification made by the Step 3h `Zoom + Pose` SOTA model:
  1. Per-stroke probabilities from all 3 visual/pose streams (`Full-Table`, `Player-Zoom`, `TemPose-TT v2`)
  2. Unsupervised match-level handedness score (`dom_ratio`), wrist visibility/confidence, and ROI crop size
  3. High-res 3-frame contact sheets (`t=4, 8, 12`) with `ViTPose` skeletons + ROI boxes for manual human audit
  4. Tests whether match-level handedness conditioning / label noise / side-view occlusion explains the ~8% gap
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
from sklearn.metrics import accuracy_score

from tt_epv.vision.distill_videomae_to_mobile import (
    ARTIFACTS_DIR,
    MANIFEST_PATH,
    STRIPS_DIR,
    WING_TO_IDX,
)
from tt_epv.vision.extract_vitpose_2d import COCO_EDGES, POSE_DIR, POSE_NPZ
from tt_epv.vision.step3c_spatial_dkd_ablation import LEFT_HANDED_TEST_VIDEOS, VideoMAETeacherV2
from tt_epv.vision.step3e_whole_rally_context import extract_whole_rally_features, get_videomae_tech_probs
from tt_epv.vision.step3g_three_stream_sota import TemPoseTTTransformer, compute_unsupervised_match_handedness
from tt_epv.vision.step3h_dual_crop_sota import (
    BOXES_NPY,
    ZOOM_CKPT,
    PlayerZoomStrokeDataset,
    compute_clip_square_roi,
    fuse_log_pool,
    predict_tempose_v2,
    predict_videomae_dataset,
)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    kpts_all = np.load(POSE_NPZ)["keypoints"]
    boxes_all = np.load(BOXES_NPY)
    ball_feats, _ = extract_whole_rally_features(manifest)
    dom_map = compute_unsupervised_match_handedness(manifest, kpts_all)
    test_idx = [i for i, r in enumerate(manifest) if r["official_split"] == "test"]
    y_te_w = np.array([WING_TO_IDX[manifest[i]["wing"]] for i in test_idx])

    # 1. Player-Zoom VideoMAE
    zm = VideoMAETeacherV2(unfreeze_last_n=6).to(device)
    zm.load_state_dict(torch.load(ZOOM_CKPT, map_location=device, weights_only=True))
    pw_z, _ = predict_videomae_dataset(zm, PlayerZoomStrokeDataset(test_idx, manifest, boxes_all, augment=False), device, use_tta=True)
    del zm
    torch.cuda.empty_cache()

    # 2. Full-Table VideoMAE
    fm = VideoMAETeacherV2(unfreeze_last_n=6).to(device)
    fm.load_state_dict(torch.load(ARTIFACTS_DIR / "teacher_videomae_v2.pt", map_location=device, weights_only=True))
    pw_f, _ = get_videomae_tech_probs(fm, [manifest[i] for i in test_idx], device, use_tta=True)
    del fm
    torch.cuda.empty_cache()

    # 3. TemPose-TT v2 3-seed
    pw_p = np.zeros((len(test_idx), 2), dtype=np.float64)
    for sd in (42, 1337, 2026):
        pm = TemPoseTTTransformer(in_dim=100, d_model=128).to(device)
        pm.load_state_dict(torch.load(ARTIFACTS_DIR / f"tempose_tt_v2_seed{sd}.pt", map_location=device, weights_only=True))
        wt, _ = predict_tempose_v2(pm, test_idx, manifest, kpts_all, dom_map, ball_feats, device)
        pw_p += wt / 3.0

    pw_fused = fuse_log_pool([pw_f, pw_z, pw_p], [0.0, 1.0, 0.5])
    pred_w = pw_fused.argmax(1)
    err_local = np.where(pred_w != y_te_w)[0]

    print(f"Total Wing errors (Zoom+Pose): {len(err_local)} / {len(test_idx)} ({accuracy_score(y_te_w, pred_w)*100:.2f}% acc)")
    print(
        f"Stream rescue check on these {len(err_local)} errors: "
        f"Full-RGB right={int((pw_f[err_local].argmax(1)==y_te_w[err_local]).sum())}, "
        f"Zoom right={int((pw_z[err_local].argmax(1)==y_te_w[err_local]).sum())}, "
        f"Pose right={int((pw_p[err_local].argmax(1)==y_te_w[err_local]).sum())}"
    )

    # Check confidence calibration on Wing (if we flag uncertain strokes!)
    conf_w = pw_fused.max(1)
    for thr in (0.70, 0.80, 0.85, 0.90, 0.95):
        keep = conf_w >= thr
        if keep.any():
            print(f"  Selective Wing @ p>={thr:.2f}: acc={accuracy_score(y_te_w[keep], pred_w[keep])*100:.2f}% on {int(keep.sum())}/{len(test_idx)} ({keep.mean()*100:.1f}% auto-tagged)")

    print("\nID | Video       | Side  | LH? | Frame  | True         | Pred | pFH_Full | pFH_Zoom | pFH_Pose | pFH_Fus | dom   | wConf | BoxWH")
    print("-" * 126)

    rows_img: list[np.ndarray] = []
    err_records: list[dict[str, Any]] = []
    for ei, li in enumerate(err_local):
        gi = test_idx[li]
        r = manifest[gi]
        side = "right" if r.get("player_side") == "xright" else r["player_side"]
        is_lh = "LH" if r["video_id"] in LEFT_HANDED_TEST_VIDEOS else "RH"
        dom = dom_map[(r["video_id"], side)]
        kp = kpts_all[gi]
        wconf = float(kp[4:13, [9, 10], 2].mean())
        x1, y1, x2, y2 = compute_clip_square_roi(boxes_all[gi])
        tw = "FH" if y_te_w[li] == 0 else "BH"
        pw_lbl = "FH" if pred_w[li] == 0 else "BH"
        vid = r["video_id"]
        tech = r["technique"]
        fr_num = r["frame"]
        print(
            f"{ei+1:2d} | {vid:11s} | {side:5s} | {is_lh:3s} | {fr_num:6d} | {tw}_{tech:9s} | {pw_lbl:4s} | "
            f"{pw_f[li,0]:8.2f} | {pw_z[li,0]:8.2f} | {pw_p[li,0]:8.2f} | {pw_fused[li,0]:7.2f} | {dom:+.2f} | {wconf:5.2f} | {x2-x1}x{y2-y1}"
        )
        err_records.append(
            {
                "id": ei + 1,
                "gi": gi,
                "video": vid,
                "side": side,
                "lh_video": is_lh == "LH",
                "frame": fr_num,
                "true_wing": tw,
                "true_tech": tech,
                "pred_wing": pw_lbl,
                "pFH_full": round(float(pw_f[li, 0]), 3),
                "pFH_zoom": round(float(pw_z[li, 0]), 3),
                "pFH_pose": round(float(pw_p[li, 0]), 3),
                "pFH_fused": round(float(pw_fused[li, 0]), 3),
                "dom_ratio": round(float(dom), 3),
                "wrist_conf": round(wconf, 3),
                "roi_wh": f"{x2-x1}x{y2-y1}",
            }
        )

        img = np.asarray(Image.open(STRIPS_DIR / r["strip_rel_path"]).convert("RGB"))
        trip = []
        for t in (4, 8, 12):
            fr = img[:, t * 224 : (t + 1) * 224, :].copy()
            cv2.rectangle(fr, (x1, y1), (x2, y2), (255, 210, 0), 1)
            kpt = kp[t]
            for a, b in COCO_EDGES:
                if kpt[a, 2] > 0.25 and kpt[b, 2] > 0.25:
                    col = (0, 255, 140) if a in (5, 7) or b in (7, 9) else (255, 90, 60)
                    cv2.line(fr, (int(kpt[a, 0]), int(kpt[a, 1])), (int(kpt[b, 0]), int(kpt[b, 1])), col, 1)
            for j in (9, 10):
                if kpt[j, 2] > 0.25:
                    # Cyan = Right wrist (10), Magenta = Left wrist (9)
                    cv2.circle(fr, (int(kpt[j, 0]), int(kpt[j, 1])), 3, (0, 255, 255) if j == 10 else (255, 0, 255), -1)
            fr = cv2.resize(fr, (160, 160))
            if t == 4:
                cv2.putText(fr, f"#{ei+1} {vid.split('/')[-1]} ({side[0].upper()})", (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(fr, f"GT:{tw}_{tech[:5]} P:{pw_lbl}", (3, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (255, 240, 80), 1, cv2.LINE_AA)
            trip.append(fr)
        rows_img.append(np.hstack(trip))

    for sheet_i, chunk in enumerate([rows_img[:14], rows_img[14:]], start=1):
        while len(chunk) % 2 != 0:
            chunk.append(np.zeros_like(chunk[0]))
        grid_rows = [np.hstack([chunk[i], chunk[i + 1]]) for i in range(0, len(chunk), 2)]
        grid = np.vstack(grid_rows)
        out_p = POSE_DIR / f"wing_errors_audit_sheet{sheet_i}.png"
        Image.fromarray(grid).save(out_p)
        print(f"Saved {out_p}")

    (ARTIFACTS_DIR / "wing_errors_audit.json").write_text(json.dumps(err_records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
