"""
Step 3g-2: 3-Stream SOTA (`VideoMAE V2` + `TemPose-TT` 2D Skeleton Transformer + `2D Ball Triad`)
==================================================================================================
Clean-room MIT implementation inspired by `TemPose` (Ibh et al., CVPRW 2023) & `BST` (2024-2025):
  - Stream 1: `VideoMAE-Base Teacher V2` (`375 ms` RGB tubelet transformer, Flip-TTA)
  - Stream 2: `TemPose-TT` (2-layer Temporal Transformer on 17-joint `ViTPose-Base` 2D skeletons
              + explicit cross-torso / shoulder-twist / elbow kinematics + Unsupervised Match-Level
              Dominant-Hand Inference + exact 50% Horizontal-Mirror & L/R-Joint-Swap Augmentation!)
  - Stream 3: `2D Ball Triad` (`t_{k-1} -> t_k -> t_{k+1}` table depth, speed, apex, reaction time)

Strict 3-way match-disjoint protocol:
  - Train: `game_1, 2, 3, 5` (961 strokes)
  - Val (checkpoint & fusion weight tuning): `train/game_4` (173 strokes)
  - Unseen Test (evaluated ONCE): `test_1..7` (323 strokes, incl. 3 left-handed videos)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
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
    MANIFEST_PATH,
    TECH_TO_IDX,
    WING_TO_IDX,
    set_seed,
)
from tt_epv.vision.extract_vitpose_2d import POSE_NPZ
from tt_epv.vision.step3c_spatial_dkd_ablation import (
    LEFT_HANDED_TEST_VIDEOS,
    VideoMAETeacherV2,
    _marginalize_joint12,
)
from tt_epv.vision.step3e_whole_rally_context import (
    extract_whole_rally_features,
    get_videomae_tech_probs,
)

# COCO 17-keypoint L/R swap permutation for exact horizontal-mirror left-hander synthesis
COCO_LR_SWAP = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15], dtype=np.int64)


def compute_unsupervised_match_handedness(
    manifest: list[dict[str, Any]], kpts_all: np.ndarray
) -> dict[tuple[str, str], float]:
    """
    Zero-label match-level dominant-hand score per `(video_id, player_side)`.
    Across all strokes of a player in a video, the racket hand exhibits higher peak swing
    speed around impact (frames 4..12) than the free hand.
    Returns `dom_score in [-1, +1]` where >0 indicates Right-Handed, <0 indicates Left-Handed.
    """
    by_player: dict[tuple[str, str], list[int]] = {}
    for i, r in enumerate(manifest):
        side = "right" if r.get("player_side") == "xright" else r["player_side"]
        by_player.setdefault((r["video_id"], side), []).append(i)

    dom_map: dict[tuple[str, str], float] = {}
    for key, idxs in by_player.items():
        r_speeds, l_speeds = [], []
        for ci in idxs:
            kp = kpts_all[ci]  # (16, 17, 3)
            # Frame-to-frame wrist displacement during active swing window [4..12]
            l_xy = kp[4:13, 9, :2]
            r_xy = kp[4:13, 10, :2]
            l_c = kp[4:13, 9, 2].mean()
            r_c = kp[4:13, 10, 2].mean()
            l_spd = float(np.linalg.norm(np.diff(l_xy, axis=0), axis=1).max()) * float(np.clip(l_c, 0.2, 1.0))
            r_spd = float(np.linalg.norm(np.diff(r_xy, axis=0), axis=1).max()) * float(np.clip(r_c, 0.2, 1.0))
            l_speeds.append(l_spd)
            r_speeds.append(r_spd)
        med_r = float(np.median(r_speeds))
        med_l = float(np.median(l_speeds))
        dom_map[key] = float((med_r - med_l) / (med_r + med_l + 1e-6))
    return dom_map


def build_pose_sequence_features(
    kp_16x17x3: np.ndarray,
    player_side: str,
    dom_hand_score: float,
    ball_feat_14: np.ndarray,
    mirror_lr: bool = False,
) -> np.ndarray:
    """
    Converts a `(16, 17, 3)` 2D COCO skeleton clip into a camera-position-invariant `(16, 92)`
    kinematic feature sequence.
    When `mirror_lr=True`, swaps COCO Left<->Right joints and negates `dom_hand_score` while
    preserving table-facing `x_forward` — producing an exact synthetic opposite-handed player!
    """
    kp = kp_16x17x3.copy()
    if mirror_lr:
        kp = kp[:, COCO_LR_SWAP, :]
        kp[:, :, 0] = 224.0 - kp[:, :, 0]
        eff_side = "right" if player_side == "left" else "left"
        eff_dom = -dom_hand_score
    else:
        eff_side = player_side
        eff_dom = dom_hand_score

    # Table-facing horizontal sign: +1 means "forward toward net/table" for BOTH left & right players
    fwd_sign = 1.0 if eff_side == "left" else -1.0

    # Pelvis center & torso height scale (median across clip for temporal stability)
    mid_hip = 0.5 * (kp[:, 11, :2] + kp[:, 12, :2])      # (16, 2)
    mid_sh = 0.5 * (kp[:, 5, :2] + kp[:, 6, :2])         # (16, 2)
    c_hip = np.median(mid_hip, axis=0)                   # (2,)
    torso_h = float(np.median(np.linalg.norm(mid_sh - mid_hip, axis=1)))
    scale = max(torso_h, 18.0)

    # Normalized coordinates: x_fwd (toward table > 0), y_up (upward > 0), conf
    x_fwd = ((kp[:, :, 0] - c_hip[0]) * fwd_sign) / scale
    y_up = (c_hip[1] - kp[:, :, 1]) / scale
    conf = kp[:, :, 2]

    coords_51 = np.stack([x_fwd, y_up, conf], axis=-1).reshape(16, 51)  # (16, 51)

    # Frame-to-frame velocities for body joints 5..16 (12 joints x 2 = 24 dims)
    vx = np.zeros((16, 12), dtype=np.float32)
    vy = np.zeros((16, 12), dtype=np.float32)
    vx[1:] = np.diff(x_fwd[:, 5:17], axis=0)
    vy[1:] = np.diff(y_up[:, 5:17], axis=0)
    vel_24 = np.concatenate([vx, vy], axis=-1)  # (16, 24)

    # 12 explicit biomechanical stroke & FH/BH occlusion descriptors per frame
    def _angle_cos(a_idx: int, b_idx: int, c_idx: int) -> np.ndarray:
        v1 = np.stack([x_fwd[:, a_idx] - x_fwd[:, b_idx], y_up[:, a_idx] - y_up[:, b_idx]], axis=-1)
        v2 = np.stack([x_fwd[:, c_idx] - x_fwd[:, b_idx], y_up[:, c_idx] - y_up[:, b_idx]], axis=-1)
        num = (v1 * v2).sum(axis=-1)
        den = (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1)) + 1e-6
        return num / den

    r_wr_dx = x_fwd[:, 10] - x_fwd[:, 6]
    r_wr_dy = y_up[:, 10] - y_up[:, 6]
    l_wr_dx = x_fwd[:, 9] - x_fwd[:, 5]
    l_wr_dy = y_up[:, 9] - y_up[:, 5]
    # Cross-torso signal: does wrist cross in front of opposite shoulder?
    r_cross = x_fwd[:, 10] - x_fwd[:, 5]
    l_cross = x_fwd[:, 9] - x_fwd[:, 6]
    r_elb_cos = _angle_cos(6, 8, 10)
    l_elb_cos = _angle_cos(5, 7, 9)
    # Shoulder line orientation in side view (reveals chest rotation: open FH vs square BH!)
    sh_twist_x = x_fwd[:, 6] - x_fwd[:, 5]
    torso_lean = 0.5 * (x_fwd[:, 5] + x_fwd[:, 6]) - 0.5 * (x_fwd[:, 11] + x_fwd[:, 12])
    r_spd = np.sqrt(vx[:, 5] ** 2 + vy[:, 5] ** 2)  # joint 10 is index 5 in 5..16
    l_spd = np.sqrt(vx[:, 4] ** 2 + vy[:, 4] ** 2)  # joint 9 is index 4 in 5..16

    bio_12 = np.stack(
        [r_wr_dx, r_wr_dy, l_wr_dx, l_wr_dy, r_cross, l_cross, r_elb_cos, l_elb_cos, sh_twist_x, torso_lean, r_spd, l_spd],
        axis=-1,
    )

    # 5 broadcast context scalars (match-level handedness + key ball-triad timing/depth)
    ctx_5 = np.tile(
        np.array(
            [
                eff_dom,
                float(ball_feat_14[0]),  # is_rally_start_by_gap
                float(ball_feat_14[4]),  # dt_prev
                float(ball_feat_14[8]),  # signed_table_depth (over-table vs behind-endline)
                float(ball_feat_14[10]), # incoming ball speed
            ],
            dtype=np.float32,
        ),
        (16, 1),
    )

    return np.concatenate([coords_51, vel_24, bio_12, ctx_5], axis=-1).astype(np.float32)  # (16, 92)


class PoseStrokeDataset(Dataset):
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
        seq = build_pose_sequence_features(self.kpts_all[g_idx], side, dom, self.ball_feats[g_idx], mirror_lr=mirror)

        if self.augment:
            # Mild Gaussian coordinate jitter + random temporal shift (+/-1 frame)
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
            "tech_y": torch.tensor(tech_y, dtype=torch.long),
            "wing_y": torch.tensor(wing_y, dtype=torch.long),
            "joint_y": torch.tensor(joint_y, dtype=torch.long),
            "bal_y": torch.tensor(bal_y, dtype=torch.long),
            "video_id": rec["video_id"],
        }


class TemPoseTTTransformer(nn.Module):
    """Compact clean-room TemPose/BST-inspired 2-layer Temporal Transformer for 2D Skeleton + Kinematics."""

    def __init__(self, in_dim: int = 92, d_model: int = 128, n_frames: int = 16) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.pos_emb = nn.Parameter(torch.zeros(1, n_frames, d_model))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 2,
            dropout=0.25,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.attn_pool = nn.Linear(d_model, 1)
        self.drop = nn.Dropout(0.30)
        self.head_joint = nn.Linear(d_model, 12)
        self.head_wing = nn.Linear(d_model, 2)
        self.head_bal = nn.Linear(d_model, 2)

    def forward(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.in_proj(seq) + self.pos_emb
        h = self.encoder(h)
        w = torch.softmax(self.attn_pool(h), dim=1)
        pooled = self.drop((h * w).sum(dim=1))
        return self.head_joint(pooled), self.head_wing(pooled), self.head_bal(pooled)


@torch.no_grad()
def predict_tempose(
    model: TemPoseTTTransformer,
    indices: list[int],
    manifest: list[dict[str, Any]],
    kpts_all: np.ndarray,
    dom_map: dict[tuple[str, str], float],
    ball_feats: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Runs Mirror-TTA inference on TemPose-TT, returning (wing_probs (N,2), tech_probs (N,6))."""
    model.eval()
    ds_orig = PoseStrokeDataset(indices, manifest, kpts_all, dom_map, ball_feats, augment=False, force_mirror=False)
    ds_mirr = PoseStrokeDataset(indices, manifest, kpts_all, dom_map, ball_feats, augment=False, force_mirror=True)
    ld_orig = DataLoader(ds_orig, batch_size=64, shuffle=False)
    ld_mirr = DataLoader(ds_mirr, batch_size=64, shuffle=False)

    w_out, t_out = [], []
    for bo, bm in zip(ld_orig, ld_mirr):
        jo, wo, _ = model(bo["seq"].to(device))
        jm, wm, _ = model(bm["seq"].to(device))
        pj = 0.5 * (F.softmax(jo, dim=-1) + F.softmax(jm, dim=-1))
        pw_aux = 0.5 * (F.softmax(wo, dim=-1) + F.softmax(wm, dim=-1))
        pw_m, pt_m = _marginalize_joint12(pj.cpu().numpy())
        pw = 0.5 * pw_m + 0.5 * pw_aux.cpu().numpy()
        w_out.append(pw)
        t_out.append(pt_m)
    return np.concatenate(w_out, axis=0), np.concatenate(t_out, axis=0)


def _eval_wing_split(y_wing: np.ndarray, pred_wing: np.ndarray, vids: list[str]) -> dict[str, Any]:
    lh_m = np.array([v in LEFT_HANDED_TEST_VIDEOS for v in vids])
    rh_m = ~lh_m
    return {
        "wing_acc": round(float(accuracy_score(y_wing, pred_wing)) * 100.0, 2),
        "wing_balanced_acc": round(float(balanced_accuracy_score(y_wing, pred_wing)) * 100.0, 2),
        "wing_rh_acc": round(float(accuracy_score(y_wing[rh_m], pred_wing[rh_m])) * 100.0, 2),
        "wing_lh_acc": round(float(accuracy_score(y_wing[lh_m], pred_wing[lh_m])) * 100.0, 2),
    }


def _coarse_3way(y_tech: np.ndarray) -> np.ndarray:
    """Maps 6 classes -> 3 coaching buckets: 0=Serve, 1=Control(Push/Block), 2=Attack(Loop/Flick/LobSmash)."""
    mapping = np.array([0, 1, 2, 2, 1, 2], dtype=np.int64)
    return mapping[y_tech]


def main() -> None:
    set_seed(42)
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Step 3g-2 3-Stream SOTA (VideoMAE + ViTPose TemPose-TT + 2D Ball) on: {device}", flush=True)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    pose_data = np.load(POSE_NPZ)
    kpts_all = pose_data["keypoints"]  # (1457, 16, 17, 3)

    # Extract leak-free 2D ball triad features across all records
    ball_feats_all, _ = extract_whole_rally_features(manifest)

    # Unsupervised match-level handedness check (zero labels!)
    dom_map = compute_unsupervised_match_handedness(manifest, kpts_all)
    print("\n[Unsupervised Match-Level Dominant-Hand Ratio (>0 RH, <0 LH)]:")
    for k in sorted(dom_map):
        if k[0].startswith("test/"):
            tag = " [LH VIDEO]" if k[0] in LEFT_HANDED_TEST_VIDEOS else ""
            print(f"  {k[0]:12s} {k[1]:5s} -> dom_ratio = {dom_map[k]:+.3f}{tag}")

    train_idx = [i for i, r in enumerate(manifest) if r["official_split"] == "train" and r["video_id"] != "train/game_4"]
    val_idx = [i for i, r in enumerate(manifest) if r["video_id"] == "train/game_4"]
    test_idx = [i for i, r in enumerate(manifest) if r["official_split"] == "test"]

    y_tr_t = np.array([TECH_TO_IDX[manifest[i]["technique"]] for i in train_idx])
    y_va_t = np.array([TECH_TO_IDX[manifest[i]["technique"]] for i in val_idx])
    y_te_t = np.array([TECH_TO_IDX[manifest[i]["technique"]] for i in test_idx])
    y_va_w = np.array([WING_TO_IDX[manifest[i]["wing"]] for i in val_idx])
    y_te_w = np.array([WING_TO_IDX[manifest[i]["wing"]] for i in test_idx])
    vids_te = [manifest[i]["video_id"] for i in test_idx]

    # -----------------------------------------------------------------------
    # 1. Train Stream 2: Clean-Room TemPose-TT (2D ViTPose Skeleton Transformer)
    # -----------------------------------------------------------------------
    ds_tr = PoseStrokeDataset(train_idx, manifest, kpts_all, dom_map, ball_feats_all, augment=True)
    tr_loader = DataLoader(ds_tr, batch_size=32, shuffle=True)

    j_counts = np.bincount(
        [WING_TO_IDX[manifest[i]["wing"]] * 6 + TECH_TO_IDX[manifest[i]["technique"]] for i in train_idx], minlength=12
    )
    j_weights = torch.tensor(1.0 / np.sqrt(np.maximum(j_counts, 1)), dtype=torch.float32, device=device)
    j_weights = j_weights / j_weights.mean()

    pose_model = TemPoseTTTransformer(in_dim=92, d_model=128).to(device)
    opt = torch.optim.AdamW(pose_model.parameters(), lr=1e-3, weight_decay=0.05)
    epochs = 45
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val = -1.0
    best_state = None
    for ep in range(1, epochs + 1):
        pose_model.train()
        for b in tr_loader:
            seq = b["seq"].to(device)
            jy = b["joint_y"].to(device)
            wy = b["wing_y"].to(device)
            by = b["bal_y"].to(device)
            opt.zero_grad(set_to_none=True)
            lj, lw, lb = pose_model(seq)
            loss_j = F.cross_entropy(lj, jy, weight=j_weights, label_smoothing=0.05)
            loss_w = F.cross_entropy(lw, wy, label_smoothing=0.05)
            vb = by != -100
            loss_b = F.cross_entropy(lb[vb], by[vb]) if vb.any() else torch.tensor(0.0, device=device)
            loss = loss_j + 0.6 * loss_w + 0.2 * loss_b
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pose_model.parameters(), 1.0)
            opt.step()
        sched.step()

        pw_v, pt_v = predict_tempose(pose_model, val_idx, manifest, kpts_all, dom_map, ball_feats_all, device)
        val_acc_t = accuracy_score(y_va_t, pt_v.argmax(axis=1))
        val_bal_w = balanced_accuracy_score(y_va_w, pw_v.argmax(axis=1))
        sc = 0.5 * val_acc_t + 0.5 * val_bal_w
        if sc > best_val:
            best_val = sc
            best_state = {k: v.detach().cpu().clone() for k, v in pose_model.state_dict().items()}

    pose_model.load_state_dict(best_state)
    torch.save(best_state, ARTIFACTS_DIR / "tempose_tt_2d_best.pt")

    pw_pose_va, pt_pose_va = predict_tempose(pose_model, val_idx, manifest, kpts_all, dom_map, ball_feats_all, device)
    pw_pose_te, pt_pose_te = predict_tempose(pose_model, test_idx, manifest, kpts_all, dom_map, ball_feats_all, device)

    pose_only_tech_acc = round(float(accuracy_score(y_te_t, pt_pose_te.argmax(axis=1))) * 100.0, 2)
    pose_only_tech_f1 = round(float(f1_score(y_te_t, pt_pose_te.argmax(axis=1), average="macro", zero_division=0)) * 100.0, 2)
    pose_only_wing = _eval_wing_split(y_te_w, pw_pose_te.argmax(axis=1), vids_te)
    print(f"\n>>> [STANDALONE TemPose-TT (2D ViTPose + Ball Context, Zero RGB)]:")
    print(f"    Tech-6 Acc={pose_only_tech_acc}% | Macro-F1={pose_only_tech_f1}% | Wing={pose_only_wing}", flush=True)

    # -----------------------------------------------------------------------
    # 2. Load Stream 1 (VideoMAE V2) & Stream 3 (2D Ball Triad)
    # -----------------------------------------------------------------------
    ball_clf = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=0.3, max_iter=1000))]).fit(
        ball_feats_all[train_idx], y_tr_t
    )
    pt_ball_va = np.clip(ball_clf.predict_proba(ball_feats_all[val_idx]), 1e-4, 1.0)
    pt_ball_te = np.clip(ball_clf.predict_proba(ball_feats_all[test_idx]), 1e-4, 1.0)

    teacher = VideoMAETeacherV2(unfreeze_last_n=6).to(device)
    teacher.load_state_dict(torch.load(ARTIFACTS_DIR / "teacher_videomae_v2.pt", map_location=device, weights_only=True))
    teacher.eval()
    pw_vis_va, pt_vis_va = get_videomae_tech_probs(teacher, [manifest[i] for i in val_idx], device, use_tta=True)
    pw_vis_te, pt_vis_te = get_videomae_tech_probs(teacher, [manifest[i] for i in test_idx], device, use_tta=True)

    # -----------------------------------------------------------------------
    # 3. Tune 3-Stream Fusion Weights STRICTLY on Unseen Validation Video `train/game_4`
    # -----------------------------------------------------------------------
    def fuse3(p1: np.ndarray, p2: np.ndarray, w2: float, p3: np.ndarray | None = None, w3: float = 0.0) -> np.ndarray:
        u = np.log(np.clip(p1, 1e-4, 1.0)) + w2 * np.log(np.clip(p2, 1e-4, 1.0))
        if p3 is not None and w3 > 0.0:
            u = u + w3 * np.log(np.clip(p3, 1e-4, 1.0))
        u -= u.max(axis=1, keepdims=True)
        e = np.exp(u)
        return e / e.sum(axis=1, keepdims=True)

    # Tune Wing fusion weight (VideoMAE + TemPose-TT) on game_4
    best_w_sc, best_w_pose = -1.0, 0.0
    for wp in (0.0, 0.2, 0.35, 0.5, 0.7, 1.0):
        pw_v = fuse3(pw_vis_va, pw_pose_va, wp)
        sc = balanced_accuracy_score(y_va_w, pw_v.argmax(axis=1))
        if sc > best_w_sc:
            best_w_sc = sc
            best_w_pose = wp

    # Tune Tech-6 fusion weights (VideoMAE + TemPose-TT + 2D Ball Triad) on game_4
    best_t_sc, best_t_cfg = -1.0, (0.0, 0.6)
    for wp in (0.0, 0.2, 0.35, 0.5, 0.7, 1.0):
        for wb in (0.0, 0.3, 0.5, 0.7):
            pt_v = fuse3(pt_vis_va, pt_pose_va, wp, pt_ball_va, wb)
            pr = pt_v.argmax(axis=1)
            sc = 0.65 * accuracy_score(y_va_t, pr) + 0.35 * f1_score(y_va_t, pr, average="macro", zero_division=0)
            if sc > best_t_sc:
                best_t_sc = sc
                best_t_cfg = (wp, wb)

    wp_tech_opt, wb_tech_opt = best_t_cfg
    print(f"\nVal-tuned 3-Stream weights (game_4): wing w_pose={best_w_pose} | tech w_pose={wp_tech_opt}, w_ball={wb_tech_opt}")

    # -----------------------------------------------------------------------
    # 4. Evaluate ONCE on the 7 Unseen Test Videos (`test_1..7`, N=323)
    # -----------------------------------------------------------------------
    pw_fused_te = fuse3(pw_vis_te, pw_pose_te, best_w_pose)
    pt_fused_va = fuse3(pt_vis_va, pt_pose_va, wp_tech_opt, pt_ball_va, wb_tech_opt)
    pt_fused_te = fuse3(pt_vis_te, pt_pose_te, wp_tech_opt, pt_ball_te, wb_tech_opt)

    pred_w_te = pw_fused_te.argmax(axis=1)
    pred_t_te = pt_fused_te.argmax(axis=1)

    wing_fused_metrics = _eval_wing_split(y_te_w, pred_w_te, vids_te)
    tech_acc = round(float(accuracy_score(y_te_t, pred_t_te)) * 100.0, 2)
    tech_f1 = round(float(f1_score(y_te_t, pred_t_te, average="macro", zero_division=0)) * 100.0, 2)
    serve_f1 = round(float(f1_score(y_te_t == 0, pred_t_te == 0)) * 100.0, 2)
    serve_acc = round(float(accuracy_score(y_te_t == 0, pred_t_te == 0)) * 100.0, 2)
    coarse_3way_acc = round(float(accuracy_score(_coarse_3way(y_te_t), _coarse_3way(pred_t_te))) * 100.0, 2)
    joint_12_acc = round(float(accuracy_score(y_te_w * 6 + y_te_t, pred_w_te * 6 + pred_t_te)) * 100.0, 2)

    # Split Conformal 90% on 3-Stream SOTA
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

    print("\n=== 3-STREAM SOTA (VideoMAE V2 + ViTPose TemPose-TT + 2D Ball Triad) ON 7 UNSEEN TEST VIDEOS ===")
    print(classification_report(y_te_t, pred_t_te, target_names=IDX_TO_TECH, digits=3, zero_division=0))

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "val_tuned_weights": {"wing_w_pose": best_w_pose, "tech_w_pose": wp_tech_opt, "tech_w_ball": wb_tech_opt},
        "tempose_2d_standalone_test": {
            "tech6_acc": pose_only_tech_acc,
            "tech6_macro_f1": pose_only_tech_f1,
            **pose_only_wing,
        },
        "three_stream_sota_test": {
            "serve_vs_nonserve_acc": serve_acc,
            "serve_f1": serve_f1,
            "tech6_acc": tech_acc,
            "tech6_macro_f1": tech_f1,
            "coarse_3way_coaching_acc": coarse_3way_acc,
            "joint12_acc": joint_12_acc,
            **wing_fused_metrics,
            "conformal_scp90": {"coverage_pct": cov90, "avg_set_size": avg_sz90, "pct_singleton": pct_single90},
        },
    }
    out_json = ARTIFACTS_DIR / "step3g_three_stream_sota_results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== STEP 3G FINAL SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
