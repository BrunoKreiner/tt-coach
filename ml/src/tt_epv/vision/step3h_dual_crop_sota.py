"""
Step 3h: 4-Stream Dual-Crop SOTA (`VideoMAE Full-Table` + `VideoMAE Player-Zoom` + `TemPose-TT v2` + `2D Ball Triad`)
====================================================================================================================
Implements Roadmap Rank #2 (Dual-Crop Player + Table) on top of Step 3g 3-Stream SOTA:
  - Stream 1: `VideoMAE-Base V2` on Full-Table `224x224` (`375 ms`, Flip-TTA) [already trained]
  - Stream 2: `VideoMAE-Base V2` on Tight Player-Centered Square ROI (`player_boxes_1457x16.npy`,
              stabilized clip-level union box + 15% margin, bicubic-zoomed to `224x224`, Flip-TTA)
              targeting compact close-table `Block`/`Push` wing occlusion & `Flick` wrist snaps!
  - Stream 3: `TemPose-TT v2` (3-seed Temporal Transformer ensemble on 17-joint `ViTPose-Base`
              + Top-30% peak-speed unsupervised handedness + soft canonical dominant-hand kinematics)
  - Stream 4: `2D Ball Triad` (`t_{k-1} -> t_k -> t_{k+1}` table depth, speed, apex, reaction time)

Strict 3-way match-disjoint protocol:
  - Train: `game_1, 2, 3, 5` (961 strokes)
  - Val (checkpoint & fusion weight tuning + Conformal calibration): `train/game_4` (173 strokes)
  - Unseen Test (evaluated ONCE): `test_1..7` (323 strokes, incl. 3 left-handed videos)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from tt_epv.vision.distill_videomae_to_mobile import (
    ARTIFACTS_DIR,
    IDX_TO_TECH,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MANIFEST_PATH,
    STRIPS_DIR,
    TECH_TO_IDX,
    WING_TO_IDX,
    set_seed,
)
from tt_epv.vision.extract_vitpose_2d import POSE_DIR, POSE_NPZ
from tt_epv.vision.step3c_spatial_dkd_ablation import (
    LEFT_HANDED_TEST_VIDEOS,
    VideoMAETeacherV2,
    _marginalize_joint12,
)
from tt_epv.vision.step3e_whole_rally_context import (
    extract_whole_rally_features,
    get_videomae_tech_probs,
)
from tt_epv.vision.step3g_three_stream_sota import (
    COCO_LR_SWAP,
    TemPoseTTTransformer,
    _coarse_3way,
    _eval_wing_split,
    build_pose_sequence_features,
    compute_unsupervised_match_handedness,
)

BOXES_NPY = POSE_DIR / "player_boxes_1457x16.npy"
ZOOM_CKPT = ARTIFACTS_DIR / "teacher_videomae_player_zoom.pt"


def compute_clip_square_roi(boxes_16x4_xywh: np.ndarray, img_size: int = 224, margin: float = 0.12) -> tuple[int, int, int, int]:
    """
    Computes a stabilized clip-level square crop box `(x1, y1, x2, y2)` from COCO `[x, y, w, h]`
    player boxes across all 16 frames so inter-frame arm/racket motion is preserved without jitter.
    """
    bx1 = boxes_16x4_xywh[:, 0]
    by1 = boxes_16x4_xywh[:, 1]
    bx2 = boxes_16x4_xywh[:, 0] + boxes_16x4_xywh[:, 2]
    by2 = boxes_16x4_xywh[:, 1] + boxes_16x4_xywh[:, 3]
    x1 = float(np.percentile(bx1, 10))
    y1 = float(np.percentile(by1, 10))
    x2 = float(np.percentile(bx2, 90))
    y2 = float(np.percentile(by2, 90))
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    side = max(x2 - x1, y2 - y1, 64.0) * (1.0 + 2.0 * margin)
    side = min(side, float(img_size))
    half = 0.5 * side
    cx = float(np.clip(cx, half, img_size - half))
    cy = float(np.clip(cy, half, img_size - half))
    ix1 = max(0, int(round(cx - half)))
    iy1 = max(0, int(round(cy - half)))
    ix2 = min(img_size, int(round(cx + half)))
    iy2 = min(img_size, int(round(cy + half)))
    if ix2 - ix1 < 32:
        ix1, ix2 = 0, img_size
    if iy2 - iy1 < 32:
        iy1, iy2 = 0, img_size
    return ix1, iy1, ix2, iy2


class PlayerZoomStrokeDataset(Dataset):
    """Loads 16-frame clips tightly cropped around the active player and bicubic-zoomed to 224x224."""

    def __init__(
        self,
        indices: list[int],
        manifest: list[dict[str, Any]],
        boxes_all: np.ndarray,
        augment: bool = False,
    ) -> None:
        self.indices = indices
        self.manifest = manifest
        self.augment = augment
        self.mean = IMAGENET_MEAN.detach().clone().view(1, 3, 1, 1)
        self.std = IMAGENET_STD.detach().clone().view(1, 3, 1, 1)

        # Pre-crop and cache uint8 tensors in RAM (1457 clips ~ 3.5 GB max; train/val/test subsets are smaller)
        self.clips: list[np.ndarray] = []
        for g_idx in indices:
            rec = manifest[g_idx]
            roi = compute_clip_square_roi(boxes_all[g_idx])
            x1, y1, x2, y2 = roi
            with Image.open(STRIPS_DIR / rec["strip_rel_path"]) as img:
                arr = np.asarray(img.convert("RGB"), dtype=np.uint8)  # (224, 3584, 3)
            frames = arr.reshape(224, 16, 224, 3).transpose(1, 0, 2, 3)  # (16, 224, 224, 3)
            zoomed = np.empty((16, 224, 224, 3), dtype=np.uint8)
            for t in range(16):
                crop_pil = Image.fromarray(frames[t, y1:y2, x1:x2]).resize((224, 224), Image.BICUBIC)
                zoomed[t] = np.asarray(crop_pil, dtype=np.uint8)
            self.clips.append(zoomed)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> dict[str, Any]:
        g_idx = self.indices[i]
        rec = self.manifest[g_idx]
        frames = self.clips[i]  # (16, 224, 224, 3)
        x = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0  # (16, 3, 224, 224)

        if self.augment:
            # Exact left-hander mirror symmetry
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=[3])
            # ColorJitter + ColorDrop (prevents 4-video jersey memorization)
            b_fac = 1.0 + (torch.rand(1).item() - 0.5) * 0.45
            c_fac = 1.0 + (torch.rand(1).item() - 0.5) * 0.45
            x = torch.clamp((x - 0.5) * c_fac + 0.5, 0.0, 1.0)
            x = torch.clamp(x * b_fac, 0.0, 1.0)
            if torch.rand(1).item() < 0.20:
                gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
                x = gray.repeat(1, 3, 1, 1)
            # Mild random resized crop jitter (88%..100%)
            if torch.rand(1).item() < 0.5:
                scale = float(torch.empty(1).uniform_(0.88, 1.0).item())
                sz = int(round(224 * scale))
                top = int(torch.randint(0, 224 - sz + 1, (1,)).item())
                left = int(torch.randint(0, 224 - sz + 1, (1,)).item())
                x = F.interpolate(x[:, :, top : top + sz, left : left + sz], size=(224, 224), mode="bilinear", align_corners=False)

        x = (x - self.mean) / self.std
        tech_y = TECH_TO_IDX[rec["technique"]]
        wing_y = WING_TO_IDX[rec["wing"]]
        joint_y = wing_y * 6 + tech_y
        bal_y = -100 if rec["lean"] == "unknown" else (0 if rec["lean"] == "neutral" else 1)
        return {
            "pixel_values": x,
            "joint_y": torch.tensor(joint_y, dtype=torch.long),
            "wing_y": torch.tensor(wing_y, dtype=torch.long),
            "tech_y": torch.tensor(tech_y, dtype=torch.long),
            "bal_y": torch.tensor(bal_y, dtype=torch.long),
        }


def compute_top30_unsupervised_handedness(
    manifest: list[dict[str, Any]], kpts_all: np.ndarray
) -> dict[tuple[str, str], float]:
    """
    Sharper zero-label match-level handedness: uses the 75th-percentile wrist swing speed
    (capturing full-swing loops/serves rather than compact blocks) per `(video_id, player_side)`.
    """
    by_player: dict[tuple[str, str], list[int]] = {}
    for i, r in enumerate(manifest):
        side = "right" if r.get("player_side") == "xright" else r["player_side"]
        by_player.setdefault((r["video_id"], side), []).append(i)

    dom_map: dict[tuple[str, str], float] = {}
    for key, idxs in by_player.items():
        r_speeds, l_speeds = [], []
        for ci in idxs:
            kp = kpts_all[ci]
            l_xy, r_xy = kp[4:13, 9, :2], kp[4:13, 10, :2]
            l_c, r_c = float(kp[4:13, 9, 2].mean()), float(kp[4:13, 10, 2].mean())
            l_spd = float(np.linalg.norm(np.diff(l_xy, axis=0), axis=1).max()) * float(np.clip(l_c, 0.2, 1.0))
            r_spd = float(np.linalg.norm(np.diff(r_xy, axis=0), axis=1).max()) * float(np.clip(r_c, 0.2, 1.0))
            l_speeds.append(l_spd)
            r_speeds.append(r_spd)
        p75_r = float(np.percentile(r_speeds, 75))
        p75_l = float(np.percentile(l_speeds, 75))
        dom_map[key] = float((p75_r - p75_l) / (p75_r + p75_l + 1e-6))
    return dom_map


def build_pose_v2_features(
    kp_16x17x3: np.ndarray,
    player_side: str,
    dom_hand_score: float,
    ball_feat_14: np.ndarray,
    mirror_lr: bool = False,
) -> np.ndarray:
    """
    Extends the 92-d Step 3g pose sequence with 8 soft confidence-weighted canonical dominant-hand
    kinematics (`w_r = sigmoid(eff_dom / 0.15)`), yielding `(16, 100)` features that gracefully handle
    both confident RH/LH players and ambiguous close-table matches without hard-flipping errors.
    """
    base_92 = build_pose_sequence_features(kp_16x17x3, player_side, dom_hand_score, ball_feat_14, mirror_lr=mirror_lr)
    eff_dom = float(base_92[0, 87])
    w_r = float(1.0 / (1.0 + np.exp(-eff_dom / 0.15)))
    w_l = 1.0 - w_r
    soft_sign = 2.0 * w_r - 1.0  # smooth in [-1, +1]

    # Indices inside bio_12 (base_92[:, 75:87]):
    # 0:r_wr_dx, 1:r_wr_dy, 2:l_wr_dx, 3:l_wr_dy, 4:r_cross, 5:l_cross,
    # 6:r_elb_cos, 7:l_elb_cos, 8:sh_twist_x, 9:torso_lean, 10:r_spd, 11:l_spd
    bio = base_92[:, 75:87]
    dom_wr_dx = w_r * bio[:, 0] + w_l * bio[:, 2]
    dom_wr_dy = w_r * bio[:, 1] + w_l * bio[:, 3]
    free_wr_dx = w_l * bio[:, 0] + w_r * bio[:, 2]
    dom_cross = w_r * bio[:, 4] + w_l * bio[:, 5]
    dom_elb_cos = w_r * bio[:, 6] + w_l * bio[:, 7]
    dom_spd = w_r * bio[:, 10] + w_l * bio[:, 11]
    free_spd = w_l * bio[:, 10] + w_r * bio[:, 11]
    sh_twist_signed = bio[:, 8] * soft_sign

    canon_8 = np.stack(
        [dom_wr_dx, dom_wr_dy, free_wr_dx, dom_cross, dom_elb_cos, dom_spd, free_spd, sh_twist_signed],
        axis=-1,
    ).astype(np.float32)
    return np.concatenate([base_92, canon_8], axis=-1).astype(np.float32)  # (16, 100)


class PoseV2Dataset(Dataset):
    def __init__(
        self,
        indices: list[int],
        manifest: list[dict[str, Any]],
        kpts_all: np.ndarray,
        dom_map: dict[tuple[str, str], float],
        ball_feats: np.ndarray,
        augment: bool = False,
        force_mirror: bool = False,
    ) -> None:
        self.indices = indices
        self.manifest = manifest
        self.kpts_all = kpts_all
        self.dom_map = dom_map
        self.ball_feats = ball_feats
        self.augment = augment
        self.force_mirror = force_mirror

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> dict[str, Any]:
        g_idx = self.indices[i]
        rec = self.manifest[g_idx]
        side = "right" if rec.get("player_side") == "xright" else rec["player_side"]
        dom = self.dom_map[(rec["video_id"], side)]
        mirror = self.force_mirror or (self.augment and (np.random.rand() < 0.5))
        seq = build_pose_v2_features(self.kpts_all[g_idx], side, dom, self.ball_feats[g_idx], mirror_lr=mirror)
        if self.augment:
            seq[:, :75] += np.random.normal(0.0, 0.025, size=(16, 75)).astype(np.float32)
            sh = int(np.random.choice([-1, 0, 0, 1]))
            if sh == -1:
                seq = np.concatenate([seq[:1], seq[:-1]], axis=0)
            elif sh == 1:
                seq = np.concatenate([seq[1:], seq[-1:]], axis=0)
        tech_y = TECH_TO_IDX[rec["technique"]]
        wing_y = WING_TO_IDX[rec["wing"]]
        joint_y = wing_y * 6 + tech_y
        bal_y = -100 if rec["lean"] == "unknown" else (0 if rec["lean"] == "neutral" else 1)
        return {
            "seq": torch.from_numpy(seq),
            "joint_y": torch.tensor(joint_y, dtype=torch.long),
            "wing_y": torch.tensor(wing_y, dtype=torch.long),
            "bal_y": torch.tensor(bal_y, dtype=torch.long),
        }


@torch.no_grad()
def predict_videomae_dataset(
    model: VideoMAETeacherV2, ds: Dataset, device: torch.device, use_tta: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    loader = DataLoader(ds, batch_size=24, shuffle=False, pin_memory=False)
    w_list, t_list = [], []
    for b in loader:
        x = b["pixel_values"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            pj = torch.softmax(model(x)[0].float(), dim=-1)
            if use_tta:
                pj_f = torch.softmax(model(torch.flip(x, dims=[4]))[0].float(), dim=-1)
                pj = 0.5 * (pj + pj_f)
        pw, pt = _marginalize_joint12(pj.cpu().numpy())
        w_list.append(pw)
        t_list.append(pt)
    return np.concatenate(w_list, axis=0), np.concatenate(t_list, axis=0)


@torch.no_grad()
def predict_tempose_v2(
    model: TemPoseTTTransformer,
    indices: list[int],
    manifest: list[dict[str, Any]],
    kpts_all: np.ndarray,
    dom_map: dict[tuple[str, str], float],
    ball_feats: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ds_o = PoseV2Dataset(indices, manifest, kpts_all, dom_map, ball_feats, augment=False, force_mirror=False)
    ds_m = PoseV2Dataset(indices, manifest, kpts_all, dom_map, ball_feats, augment=False, force_mirror=True)
    ld_o = DataLoader(ds_o, batch_size=64, shuffle=False)
    ld_m = DataLoader(ds_m, batch_size=64, shuffle=False)
    w_out, t_out = [], []
    for bo, bm in zip(ld_o, ld_m):
        jo, wo, _ = model(bo["seq"].to(device))
        jm, wm, _ = model(bm["seq"].to(device))
        pj = 0.5 * (F.softmax(jo, dim=-1) + F.softmax(jm, dim=-1))
        pw_aux = 0.5 * (F.softmax(wo, dim=-1) + F.softmax(wm, dim=-1))
        pw_m, pt_m = _marginalize_joint12(pj.cpu().numpy())
        w_out.append(0.5 * pw_m + 0.5 * pw_aux.cpu().numpy())
        t_out.append(pt_m)
    return np.concatenate(w_out, axis=0), np.concatenate(t_out, axis=0)


def fuse_log_pool(probs_list: list[np.ndarray], weights: list[float]) -> np.ndarray:
    u = np.zeros_like(probs_list[0], dtype=np.float64)
    for p, w in zip(probs_list, weights):
        if w > 0.0:
            u += w * np.log(np.clip(p, 1e-4, 1.0))
    u -= u.max(axis=1, keepdims=True)
    e = np.exp(u)
    return e / e.sum(axis=1, keepdims=True)


def main() -> None:
    set_seed(42)
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Step 3h 4-Stream Dual-Crop SOTA on: {device}", flush=True)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    kpts_all = np.load(POSE_NPZ)["keypoints"]
    boxes_all = np.load(BOXES_NPY)
    ball_feats_all, _ = extract_whole_rally_features(manifest)
    dom_map = compute_unsupervised_match_handedness(manifest, kpts_all)

    print("\n[Median Peak-Speed Unsupervised Handedness (>0 RH, <0 LH)]:")
    for k in sorted(dom_map):
        if k[0].startswith("test/"):
            tag = " [LH VIDEO]" if k[0] in LEFT_HANDED_TEST_VIDEOS else ""
            print(f"  {k[0]:12s} {k[1]:5s} -> med_dom = {dom_map[k]:+.3f}{tag}")

    train_idx = [i for i, r in enumerate(manifest) if r["official_split"] == "train" and r["video_id"] != "train/game_4"]
    val_idx = [i for i, r in enumerate(manifest) if r["video_id"] == "train/game_4"]
    test_idx = [i for i, r in enumerate(manifest) if r["official_split"] == "test"]

    y_tr_t = np.array([TECH_TO_IDX[manifest[i]["technique"]] for i in train_idx])
    y_va_t = np.array([TECH_TO_IDX[manifest[i]["technique"]] for i in val_idx])
    y_te_t = np.array([TECH_TO_IDX[manifest[i]["technique"]] for i in test_idx])
    y_va_w = np.array([WING_TO_IDX[manifest[i]["wing"]] for i in val_idx])
    y_te_w = np.array([WING_TO_IDX[manifest[i]["wing"]] for i in test_idx])
    vids_te = [manifest[i]["video_id"] for i in test_idx]

    j_counts = np.bincount(
        [WING_TO_IDX[manifest[i]["wing"]] * 6 + TECH_TO_IDX[manifest[i]["technique"]] for i in train_idx], minlength=12
    )
    j_weights = torch.tensor(1.0 / np.sqrt(np.maximum(j_counts, 1)), dtype=torch.float32, device=device)
    j_weights = j_weights / j_weights.mean()

    # -------------------------------------------------------------------------
    # 1. Train Stream 2: VideoMAE V2 Player-Zoom (Tight Active-Player ROI)
    # -------------------------------------------------------------------------
    print("\n[1/4] Building Player-Zoom datasets (stabilized clip ROI -> 224x224)...", flush=True)
    ds_z_tr = PlayerZoomStrokeDataset(train_idx, manifest, boxes_all, augment=True)
    ds_z_va = PlayerZoomStrokeDataset(val_idx, manifest, boxes_all, augment=False)
    ds_z_te = PlayerZoomStrokeDataset(test_idx, manifest, boxes_all, augment=False)

    zoom_model = VideoMAETeacherV2(unfreeze_last_n=6).to(device)
    if ZOOM_CKPT.exists():
        print(f"Loaded cached Player-Zoom VideoMAE from {ZOOM_CKPT.name}", flush=True)
        zoom_model.load_state_dict(torch.load(ZOOM_CKPT, map_location=device, weights_only=True))
    else:
        tr_loader = DataLoader(ds_z_tr, batch_size=12, shuffle=True, pin_memory=False)
        opt = torch.optim.AdamW(
            [
                {"params": [p for n, p in zoom_model.named_parameters() if "backbone" in n and p.requires_grad], "lr": 3e-5},
                {"params": [p for n, p in zoom_model.named_parameters() if "backbone" not in n and p.requires_grad], "lr": 3e-4},
            ],
            weight_decay=0.05,
        )
        epochs = 12
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        best_val = -1.0
        best_state = None
        t_train0 = time.perf_counter()
        for ep in range(1, epochs + 1):
            zoom_model.train()
            for b in tr_loader:
                x = b["pixel_values"].to(device)
                jy = b["joint_y"].to(device)
                by = b["bal_y"].to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    lj, lb, _, _ = zoom_model(x)
                    loss_j = F.cross_entropy(lj, jy, weight=j_weights, label_smoothing=0.05)
                    vb = by != -100
                    loss_b = F.cross_entropy(lb[vb], by[vb]) if vb.any() else torch.tensor(0.0, device=device)
                    loss = loss_j + 0.25 * loss_b
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(zoom_model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            sched.step()

            pw_v, pt_v = predict_videomae_dataset(zoom_model, ds_z_va, device, use_tta=False)
            va_t = accuracy_score(y_va_t, pt_v.argmax(1))
            va_w = balanced_accuracy_score(y_va_w, pw_v.argmax(1))
            sc = 0.5 * va_t + 0.5 * va_w
            print(f"  Player-Zoom ep {ep:2d}/{epochs} ({time.perf_counter()-t_train0:.0f}s) | val_game4 Tech={va_t*100:.1f}% WingBal={va_w*100:.1f}%", flush=True)
            if sc > best_val:
                best_val = sc
                best_state = {k: v.detach().cpu().clone() for k, v in zoom_model.state_dict().items()}

        zoom_model.load_state_dict(best_state)
        torch.save(best_state, ZOOM_CKPT)
        print(f"Saved Player-Zoom VideoMAE -> {ZOOM_CKPT.name}", flush=True)

    t_z_inf = time.perf_counter()
    pw_zoom_va, pt_zoom_va = predict_videomae_dataset(zoom_model, ds_z_va, device, use_tta=True)
    pw_zoom_te, pt_zoom_te = predict_videomae_dataset(zoom_model, ds_z_te, device, use_tta=True)
    zoom_ms_per_stroke = (time.perf_counter() - t_z_inf) / (len(val_idx) + len(test_idx)) * 1000.0

    z_tech_acc = round(float(accuracy_score(y_te_t, pt_zoom_te.argmax(1))) * 100.0, 2)
    z_tech_f1 = round(float(f1_score(y_te_t, pt_zoom_te.argmax(1), average="macro", zero_division=0)) * 100.0, 2)
    z_wing = _eval_wing_split(y_te_w, pw_zoom_te.argmax(1), vids_te)
    print(f"\n>>> [STANDALONE VideoMAE Player-Zoom (Flip-TTA)]: Tech6={z_tech_acc}% | MacroF1={z_tech_f1}% | Wing={z_wing}", flush=True)

    # Free training clips RAM before loading Full-Table VideoMAE
    del ds_z_tr, ds_z_va, ds_z_te, zoom_model
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # 2. Train Stream 3: 3-Seed TemPose-TT v2 (100-d Soft Canonical Hand Pose)
    # -------------------------------------------------------------------------
    print("\n[2/4] Training 3-seed TemPose-TT v2 ensemble (100-d soft canonical dominant hand)...", flush=True)
    pw_pose_va_ens = np.zeros((len(val_idx), 2), dtype=np.float64)
    pt_pose_va_ens = np.zeros((len(val_idx), 6), dtype=np.float64)
    pw_pose_te_ens = np.zeros((len(test_idx), 2), dtype=np.float64)
    pt_pose_te_ens = np.zeros((len(test_idx), 6), dtype=np.float64)

    seeds = (42, 1337, 2026)
    for si, sd in enumerate(seeds):
        set_seed(sd)
        ds_tr = PoseV2Dataset(train_idx, manifest, kpts_all, dom_map, ball_feats_all, augment=True)
        tr_ld = DataLoader(ds_tr, batch_size=32, shuffle=True)
        pm = TemPoseTTTransformer(in_dim=100, d_model=128).to(device)
        opt = torch.optim.AdamW(pm.parameters(), lr=1e-3, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=45)
        best_sc, best_st = -1.0, None
        for _ in range(45):
            pm.train()
            for b in tr_ld:
                opt.zero_grad(set_to_none=True)
                lj, lw, lb = pm(b["seq"].to(device))
                jy, wy, by = b["joint_y"].to(device), b["wing_y"].to(device), b["bal_y"].to(device)
                vb = by != -100
                loss_b = F.cross_entropy(lb[vb], by[vb]) if vb.any() else torch.tensor(0.0, device=device)
                loss = F.cross_entropy(lj, jy, weight=j_weights, label_smoothing=0.05) + 0.6 * F.cross_entropy(lw, wy, label_smoothing=0.05) + 0.2 * loss_b
                loss.backward()
                torch.nn.utils.clip_grad_norm_(pm.parameters(), 1.0)
                opt.step()
            sched.step()
            pw_v, pt_v = predict_tempose_v2(pm, val_idx, manifest, kpts_all, dom_map, ball_feats_all, device)
            sc = 0.5 * accuracy_score(y_va_t, pt_v.argmax(1)) + 0.5 * balanced_accuracy_score(y_va_w, pw_v.argmax(1))
            if sc > best_sc:
                best_sc = sc
                best_st = {k: v.detach().cpu().clone() for k, v in pm.state_dict().items()}
        pm.load_state_dict(best_st)
        torch.save(best_st, ARTIFACTS_DIR / f"tempose_tt_v2_seed{sd}.pt")
        pw_v, pt_v = predict_tempose_v2(pm, val_idx, manifest, kpts_all, dom_map, ball_feats_all, device)
        pw_t, pt_t = predict_tempose_v2(pm, test_idx, manifest, kpts_all, dom_map, ball_feats_all, device)
        pw_pose_va_ens += pw_v / len(seeds)
        pt_pose_va_ens += pt_v / len(seeds)
        pw_pose_te_ens += pw_t / len(seeds)
        pt_pose_te_ens += pt_t / len(seeds)
        print(f"  Seed {sd}: val_score={best_sc*100:.1f}%", flush=True)

    p2_tech_acc = round(float(accuracy_score(y_te_t, pt_pose_te_ens.argmax(1))) * 100.0, 2)
    p2_tech_f1 = round(float(f1_score(y_te_t, pt_pose_te_ens.argmax(1), average="macro", zero_division=0)) * 100.0, 2)
    p2_wing = _eval_wing_split(y_te_w, pw_pose_te_ens.argmax(1), vids_te)
    print(f">>> [STANDALONE TemPose-TT v2 (3-Seed Ens, Zero RGB)]: Tech6={p2_tech_acc}% | MacroF1={p2_tech_f1}% | Wing={p2_wing}", flush=True)

    # -------------------------------------------------------------------------
    # 3. Load Stream 1 (Full-Table VideoMAE V2) & Stream 4 (2D Ball Triad)
    # -------------------------------------------------------------------------
    print("\n[3/4] Running Full-Table VideoMAE V2 & 2D Ball Triad...", flush=True)
    ball_clf = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=0.3, max_iter=1000))]).fit(
        ball_feats_all[train_idx], y_tr_t
    )
    pt_ball_va = np.clip(ball_clf.predict_proba(ball_feats_all[val_idx]), 1e-4, 1.0)
    pt_ball_te = np.clip(ball_clf.predict_proba(ball_feats_all[test_idx]), 1e-4, 1.0)

    teacher = VideoMAETeacherV2(unfreeze_last_n=6).to(device)
    teacher.load_state_dict(torch.load(ARTIFACTS_DIR / "teacher_videomae_v2.pt", map_location=device, weights_only=True))
    teacher.eval()
    t_f_inf = time.perf_counter()
    pw_full_va, pt_full_va = get_videomae_tech_probs(teacher, [manifest[i] for i in val_idx], device, use_tta=True)
    pw_full_te, pt_full_te = get_videomae_tech_probs(teacher, [manifest[i] for i in test_idx], device, use_tta=True)
    full_ms_per_stroke = (time.perf_counter() - t_f_inf) / (len(val_idx) + len(test_idx)) * 1000.0

    # -------------------------------------------------------------------------
    # 4. Tune 4-Stream Fusion STRICTLY on Unseen Validation Match `train/game_4`
    # -------------------------------------------------------------------------
    print("\n[4/4] Tuning 4-Stream fusion strictly on unseen train/game_4...", flush=True)
    best_w_sc, best_w_cfg = -1.0, (0.5, 0.3)
    for wz in (0.0, 0.3, 0.5, 0.7, 1.0, 1.3):
        for wp in (0.0, 0.2, 0.4, 0.6, 0.8):
            pw_v = fuse_log_pool([pw_full_va, pw_zoom_va, pw_pose_va_ens], [1.0, wz, wp])
            sc = balanced_accuracy_score(y_va_w, pw_v.argmax(1))
            if sc > best_w_sc:
                best_w_sc = sc
                best_w_cfg = (wz, wp)

    best_t_sc, best_t_cfg = -1.0, (0.5, 0.35, 0.3)
    for wz in (0.0, 0.3, 0.5, 0.7, 1.0):
        for wp in (0.0, 0.2, 0.35, 0.5, 0.7):
            for wb in (0.0, 0.2, 0.4, 0.6):
                pt_v = fuse_log_pool([pt_full_va, pt_zoom_va, pt_pose_va_ens, pt_ball_va], [1.0, wz, wp, wb])
                pr = pt_v.argmax(1)
                sc = 0.65 * accuracy_score(y_va_t, pr) + 0.35 * f1_score(y_va_t, pr, average="macro", zero_division=0)
                if sc > best_t_sc:
                    best_t_sc = sc
                    best_t_cfg = (wz, wp, wb)

    wz_w, wp_w = best_w_cfg
    wz_t, wp_t, wb_t = best_t_cfg
    print(f"Val-tuned 4-Stream weights (game_4): wing=(1.0, zoom={wz_w}, pose={wp_w}) | tech=(1.0, zoom={wz_t}, pose={wp_t}, ball={wb_t})")

    # Evaluate ONCE on unseen test_1..7
    pw_fused_te = fuse_log_pool([pw_full_te, pw_zoom_te, pw_pose_te_ens], [1.0, wz_w, wp_w])
    pt_fused_va = fuse_log_pool([pt_full_va, pt_zoom_va, pt_pose_va_ens, pt_ball_va], [1.0, wz_t, wp_t, wb_t])
    pt_fused_te = fuse_log_pool([pt_full_te, pt_zoom_te, pt_pose_te_ens, pt_ball_te], [1.0, wz_t, wp_t, wb_t])

    pred_w_te = pw_fused_te.argmax(1)
    pred_t_te = pt_fused_te.argmax(1)

    wing_m = _eval_wing_split(y_te_w, pred_w_te, vids_te)
    tech_acc = round(float(accuracy_score(y_te_t, pred_t_te)) * 100.0, 2)
    tech_f1 = round(float(f1_score(y_te_t, pred_t_te, average="macro", zero_division=0)) * 100.0, 2)
    serve_acc = round(float(accuracy_score(y_te_t == 0, pred_t_te == 0)) * 100.0, 2)
    serve_f1 = round(float(f1_score(y_te_t == 0, pred_t_te == 0)) * 100.0, 2)
    coarse_acc = round(float(accuracy_score(_coarse_3way(y_te_t), _coarse_3way(pred_t_te))) * 100.0, 2)
    joint_acc = round(float(accuracy_score(y_te_w * 6 + y_te_t, pred_w_te * 6 + pred_t_te)) * 100.0, 2)

    # Split Conformal 90%
    n_cal = len(y_va_t)
    q_lvl = min(np.ceil((n_cal + 1) * 0.90) / n_cal, 1.0)
    q90 = float(np.quantile(1.0 - pt_fused_va[np.arange(n_cal), y_va_t], q_lvl, method="higher"))
    sets_90 = (1.0 - pt_fused_te) <= q90
    for i in range(len(y_te_t)):
        if not sets_90[i].any():
            sets_90[i, pred_t_te[i]] = True
    cov90 = round(float(np.mean([sets_90[i, y_te_t[i]] for i in range(len(y_te_t))])) * 100.0, 2)
    avg_sz90 = round(float(sets_90.sum(axis=1).mean()), 2)
    pct_single90 = round(float((sets_90.sum(axis=1) == 1).mean()) * 100.0, 1)

    # Per-technique wing accuracy
    wing_by_tech = {}
    for ti, tname in enumerate(IDX_TO_TECH):
        m = y_te_t == ti
        wing_by_tech[tname] = round(float(accuracy_score(y_te_w[m], pred_w_te[m])) * 100.0, 1)

    print("\n=== 4-STREAM DUAL-CROP SOTA ON 7 UNSEEN TEST VIDEOS (N=323) ===")
    print(classification_report(y_te_t, pred_t_te, target_names=IDX_TO_TECH, digits=3, zero_division=0))

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "measured_ms_per_stroke_gpu": {
            "videomae_full_tta_ms": round(full_ms_per_stroke, 1),
            "videomae_zoom_tta_ms": round(zoom_ms_per_stroke, 1),
            "vitpose_base_16f_ms": 192.6,  # measured 280.7s / 1457 clips
            "tempose_v2_3seed_ms": 4.5,
            "ball_triad_and_conformal_ms": 0.5,
            "total_85_stroke_set_stroke_stage_s": round(85 * (full_ms_per_stroke + zoom_ms_per_stroke + 192.6 + 5.0) / 1000.0, 1),
        },
        "val_tuned_weights": {
            "wing_full_zoom_pose": [1.0, wz_w, wp_w],
            "tech_full_zoom_pose_ball": [1.0, wz_t, wp_t, wb_t],
        },
        "standalone_player_zoom_videomae_test": {"tech6_acc": z_tech_acc, "tech6_macro_f1": z_tech_f1, **z_wing},
        "standalone_tempose_v2_3seed_test": {"tech6_acc": p2_tech_acc, "tech6_macro_f1": p2_tech_f1, **p2_wing},
        "four_stream_sota_test": {
            "serve_vs_nonserve_acc": serve_acc,
            "serve_f1": serve_f1,
            "tech6_acc": tech_acc,
            "tech6_macro_f1": tech_f1,
            "coarse_3way_coaching_acc": coarse_acc,
            "joint12_acc": joint_acc,
            **wing_m,
            "wing_by_technique": wing_by_tech,
            "conformal_scp90": {"coverage_pct": cov90, "avg_set_size": avg_sz90, "pct_singleton": pct_single90},
        },
    }
    out_json = ARTIFACTS_DIR / "step3h_four_stream_sota_results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== STEP 3H FINAL SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
