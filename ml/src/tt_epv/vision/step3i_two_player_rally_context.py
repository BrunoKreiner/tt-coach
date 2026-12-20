"""
Step 3i: Two-Player Joint Rally Context Transformer (`[Opponent k-1 <-> Hitter k <-> Opponent k+1]`)
====================================================================================================
Tests the hypothesis that jointly labeling ALL strokes in a rally across BOTH players improves
context-dependent strokes (`Flick` after short serve/push, `Block` after opponent `Loop`,
`Lob/Smash` exchanges) without shrinking the `224x224` player crop resolution.

Architecture (Anti-Overfit Residual Masked-Rally Transformer):
  - Keeps high-resolution per-stroke predictions from Step 3h (`VideoMAE Full-Table`,
    `VideoMAE Player-Zoom`, 3-seed `TemPose-TT v2`, `2D Ball Triad`).
  - Groups strokes into unlabeled rally clusters (`delta_frame > 190` = 1.58 s, zero label leakage).
  - Represents every stroke `k` in a rally `1..M` by:
      * Calibrated base stroke probabilities (6-d Tech + 2-d Wing)
      * 14-d 2D Ball Triad physics (table depth, incoming/outgoing speed, apex, dt_prev/next)
      * 8-d Pose stance kinematics (lean, wrist peak speed, torso twist, wrist confidence)
      * Relative rally turn / side-alternation indicators (2-d)
  - Trains a 2-layer Bidirectional Rally Transformer with **35% BERT-style self-probability
    masking + temperature softening** on `train/game_1,2,3,5`, forcing the model to learn true
    cross-player rally physics (`opponent k-1` & `opponent k+1`) instead of copying `p_self`.
  - Adds a learned residual `alpha * delta_rally` tuned STRICTLY on unseen `train/game_4` (173 strokes),
    and evaluates ONCE on the 7 unseen test videos (`test_1..7`, 323 strokes).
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

from tt_epv.eval.wing_calibration_fix import apply_temp, fit_temperature_val
from tt_epv.vision.distill_videomae_to_mobile import (
    ARTIFACTS_DIR,
    IDX_TO_TECH,
    MANIFEST_PATH,
    TECH_TO_IDX,
    WING_TO_IDX,
    set_seed,
)
from tt_epv.vision.extract_vitpose_2d import POSE_NPZ
from tt_epv.vision.step3c_spatial_dkd_ablation import VideoMAETeacherV2
from tt_epv.vision.step3e_whole_rally_context import (
    extract_whole_rally_features,
    get_videomae_tech_probs,
)
from tt_epv.vision.step3g_three_stream_sota import (
    TemPoseTTTransformer,
    _coarse_3way,
    _eval_wing_split,
    compute_unsupervised_match_handedness,
)
from tt_epv.vision.step3h_dual_crop_sota import (
    BOXES_NPY,
    ZOOM_CKPT,
    PlayerZoomStrokeDataset,
    fuse_log_pool,
    predict_tempose_v2,
    predict_videomae_dataset,
)

PROBS_CACHE_NPZ = ARTIFACTS_DIR / "step3i_all_splits_probs_cache.npz"


def _extract_pose_summary_8(kpts_all: np.ndarray, manifest: list[dict[str, Any]]) -> np.ndarray:
    """8-d distribution-invariant per-stroke stance & swing summary from 2D ViTPose skeletons."""
    n = len(manifest)
    out = np.zeros((n, 8), dtype=np.float32)
    for i, r in enumerate(manifest):
        kp = kpts_all[i]  # (16, 17, 3)
        side = "right" if r.get("player_side") == "xright" else r["player_side"]
        fwd = 1.0 if side == "left" else -1.0
        mid_hip = 0.5 * (kp[:, 11, :2] + kp[:, 12, :2])
        mid_sh = 0.5 * (kp[:, 5, :2] + kp[:, 6, :2])
        torso_h = max(float(np.median(np.linalg.norm(mid_sh - mid_hip, axis=1))), 18.0)

        # Forward torso lean (positive = leaning over table for push/flick; negative = leaning back for lob)
        lean = float(np.median((mid_sh[:, 0] - mid_hip[:, 0]) * fwd) / torso_h)
        # Peak wrist speed (max of left/right) normalized by torso height
        r_v = np.linalg.norm(np.diff(kp[3:14, 10, :2], axis=0), axis=1) / torso_h
        l_v = np.linalg.norm(np.diff(kp[3:14, 9, :2], axis=0), axis=1) / torso_h
        max_spd = float(max(r_v.max(), l_v.max()))
        mean_spd = float(max(r_v.mean(), l_v.mean()))
        # Vertical wrist rise during swing (positive = upward topspin/loop/lob; negative = downward chop/smash)
        r_dy = float((kp[4, 10, 1] - kp[12, 10, 1]) / torso_h)
        l_dy = float((kp[4, 9, 1] - kp[12, 9, 1]) / torso_h)
        swing_up = r_dy if r_v.max() >= l_v.max() else l_dy
        # Contact height of active wrist relative to shoulder (overhead smash vs low chop!)
        act_j = 10 if r_v.max() >= l_v.max() else 9
        wr_rel_sh = float((mid_sh[8, 1] - kp[8, act_j, 1]) / torso_h)
        # Forward reach of active wrist relative to hip
        wr_fwd = float(((kp[8, act_j, 0] - mid_hip[8, 0]) * fwd) / torso_h)
        # Wrist confidence & player scale (smaller torso_h = deeper behind table!)
        wconf = float(kp[4:13, [9, 10], 2].mean())
        depth_scale = float(np.clip(torso_h / 60.0, 0.2, 2.5))
        out[i] = [lean, max_spd, mean_spd, swing_up, wr_rel_sh, wr_fwd, wconf, depth_scale]
    return out


def _get_or_compute_all_probs(
    manifest: list[dict[str, Any]],
    kpts_all: np.ndarray,
    boxes_all: np.ndarray,
    ball_feats: np.ndarray,
    dom_map: dict[tuple[str, str], float],
    device: torch.device,
) -> dict[str, np.ndarray]:
    if PROBS_CACHE_NPZ.exists():
        d = np.load(PROBS_CACHE_NPZ)
        return {k: d[k] for k in d.files}

    all_idx = list(range(len(manifest)))
    print("Computing and caching Step 3h 4-stream probabilities across all 1,457 strokes...", flush=True)

    # 1. Player-Zoom VideoMAE
    zm = VideoMAETeacherV2(unfreeze_last_n=6).to(device)
    zm.load_state_dict(torch.load(ZOOM_CKPT, map_location=device, weights_only=True))
    pw_z, pt_z = predict_videomae_dataset(zm, PlayerZoomStrokeDataset(all_idx, manifest, boxes_all, augment=False), device, use_tta=True)
    del zm
    torch.cuda.empty_cache()

    # 2. Full-Table VideoMAE
    fm = VideoMAETeacherV2(unfreeze_last_n=6).to(device)
    fm.load_state_dict(torch.load(ARTIFACTS_DIR / "teacher_videomae_v2.pt", map_location=device, weights_only=True))
    pw_f, pt_f = get_videomae_tech_probs(fm, manifest, device, use_tta=True)
    del fm
    torch.cuda.empty_cache()

    # 3. TemPose-TT v2 3-seed
    pw_p = np.zeros((len(manifest), 2), dtype=np.float64)
    pt_p = np.zeros((len(manifest), 6), dtype=np.float64)
    for sd in (42, 1337, 2026):
        pm = TemPoseTTTransformer(in_dim=100, d_model=128).to(device)
        pm.load_state_dict(torch.load(ARTIFACTS_DIR / f"tempose_tt_v2_seed{sd}.pt", map_location=device, weights_only=True))
        w, t = predict_tempose_v2(pm, all_idx, manifest, kpts_all, dom_map, ball_feats, device)
        pw_p += w / 3.0
        pt_p += t / 3.0

    # 4. 2D Ball Triad (fit strictly on train/game_1,2,3,5)
    tr_idx = [i for i, r in enumerate(manifest) if r["official_split"] == "train" and r["video_id"] != "train/game_4"]
    y_tr_t = np.array([TECH_TO_IDX[manifest[i]["technique"]] for i in tr_idx])
    ball_clf = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=0.3, max_iter=1000))]).fit(ball_feats[tr_idx], y_tr_t)
    pt_b = np.clip(ball_clf.predict_proba(ball_feats), 1e-4, 1.0)

    payload = {
        "pw_full": pw_f.astype(np.float32),
        "pt_full": pt_f.astype(np.float32),
        "pw_zoom": pw_z.astype(np.float32),
        "pt_zoom": pt_z.astype(np.float32),
        "pw_pose": pw_p.astype(np.float32),
        "pt_pose": pt_p.astype(np.float32),
        "pt_ball": pt_b.astype(np.float32),
    }
    np.savez_compressed(PROBS_CACHE_NPZ, **payload)
    print(f"Cached all-split probs -> {PROBS_CACHE_NPZ.name}", flush=True)
    return payload


class TwoPlayerRallyTransformer(nn.Module):
    """
    Bidirectional Rally Transformer that processes an entire rally `[s_1, s_2, ..., s_M]`
    alternating across BOTH players, outputting contextual residual log-odds for Tech-6 and Wing-2.
    """

    def __init__(self, in_dim: int = 32, d_model: int = 96, max_len: int = 40) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.pos_emb = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 2,
            dropout=0.30,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head_tech = nn.Sequential(nn.Dropout(0.30), nn.Linear(d_model, 6))
        self.head_wing = nn.Sequential(nn.Dropout(0.30), nn.Linear(d_model, 2))

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        L = x.size(1)
        h = self.in_proj(x) + self.pos_emb[:, :L, :]
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        return self.head_tech(h), self.head_wing(h)


def _soften_probs(p: np.ndarray, temp: float = 1.6) -> np.ndarray:
    lp = np.log(np.clip(p, 1e-4, 1.0)) / temp
    lp -= lp.max(axis=-1, keepdims=True)
    e = np.exp(lp)
    return (e / e.sum(axis=-1, keepdims=True)).astype(np.float32)


def main() -> None:
    set_seed(42)
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Step 3i Two-Player Joint Rally Context Transformer on: {device}", flush=True)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    kpts_all = np.load(POSE_NPZ)["keypoints"]
    boxes_all = np.load(BOXES_NPY)
    ball_feats, rally_clusters = extract_whole_rally_features(manifest)
    dom_map = compute_unsupervised_match_handedness(manifest, kpts_all)
    pose_sum8 = _extract_pose_summary_8(kpts_all, manifest)

    probs = _get_or_compute_all_probs(manifest, kpts_all, boxes_all, ball_feats, dom_map, device)

    # Standardize physical features (14-d ball + 8-d pose summary) strictly on train/game_1,2,3,5
    train_idx = [i for i, r in enumerate(manifest) if r["official_split"] == "train" and r["video_id"] != "train/game_4"]
    val_idx = [i for i, r in enumerate(manifest) if r["video_id"] == "train/game_4"]
    test_idx = [i for i, r in enumerate(manifest) if r["official_split"] == "test"]

    phys_raw = np.concatenate([ball_feats, pose_sum8], axis=1)  # (N, 22)
    phys_scaler = StandardScaler().fit(phys_raw[train_idx])
    phys_norm = np.clip(phys_scaler.transform(phys_raw), -5.0, 5.0).astype(np.float32)

    # Base Step 3h probabilities (Equal-Weight 4-Stream for Tech; Calibrated Zoom+WristGated Pose for Wing)
    pt_base_all = fuse_log_pool(
        [probs["pt_full"], probs["pt_zoom"], probs["pt_pose"], probs["pt_ball"]], [1.0, 1.0, 1.0, 0.5]
    ).astype(np.float32)

    y_va_w = np.array([WING_TO_IDX[manifest[i]["wing"]] for i in val_idx])
    T_z = fit_temperature_val(probs["pw_zoom"][val_idx], y_va_w)
    T_p = fit_temperature_val(probs["pw_pose"][val_idx], y_va_w)
    cz_all = apply_temp(probs["pw_zoom"], T_z)
    cp_all = apply_temp(probs["pw_pose"], T_p)
    wconf_all = pose_sum8[:, 6]
    gate_all = np.clip((wconf_all - 0.30) / 0.40, 0.0, 1.0)
    z_w = np.log(np.clip(cz_all[:, 0], 1e-5, 1 - 1e-5) / np.clip(cz_all[:, 1], 1e-5, 1 - 1e-5)) + (
        0.5 * gate_all
    ) * np.log(np.clip(cp_all[:, 0], 1e-5, 1 - 1e-5) / np.clip(cp_all[:, 1], 1e-5, 1 - 1e-5))
    pfh_base = 1.0 / (1.0 + np.exp(-np.clip(z_w, -30.0, 30.0)))
    pw_base_all = np.stack([pfh_base, 1.0 - pfh_base], axis=1).astype(np.float32)

    # Split rally clusters cleanly by match split (guaranteed match-disjoint since clusters never cross videos!)
    tr_set, va_set, te_set = set(train_idx), set(val_idx), set(test_idx)
    tr_rallies = [c for c in rally_clusters if c[0] in tr_set]
    va_rallies = [c for c in rally_clusters if c[0] in va_set]
    te_rallies = [c for c in rally_clusters if c[0] in te_set]
    print(f"Rally clusters: train={len(tr_rallies)} rallies | val(game_4)={len(va_rallies)} rallies | test={len(te_rallies)} rallies")

    def build_rally_tensor(cl: list[int], mask_self_prob: float = 0.0, soften_T: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        L = len(cl)
        feats = np.zeros((L, 32), dtype=np.float32)
        yt = np.zeros(L, dtype=np.int64)
        yw = np.zeros(L, dtype=np.int64)
        for pos, gi in enumerate(cl):
            pt_k = _soften_probs(pt_base_all[gi], temp=soften_T) if soften_T > 1.0 else pt_base_all[gi].copy()
            pw_k = _soften_probs(pw_base_all[gi], temp=soften_T) if soften_T > 1.0 else pw_base_all[gi].copy()
            # BERT-style self-probability masking forces reading opponent k-1 / k+1 + physical stance!
            if mask_self_prob > 0.0 and np.random.rand() < mask_self_prob:
                pt_k = np.full(6, 1.0 / 6.0, dtype=np.float32)
                pw_k = np.full(2, 0.5, dtype=np.float32)
            # 2-d turn / player-parity indicators (even vs odd turn in rally, is_last_shot_in_rally)
            turn_feat = np.array([float(pos % 2), 1.0 if pos == L - 1 else 0.0], dtype=np.float32)
            feats[pos] = np.concatenate([pt_k, pw_k, phys_norm[gi], turn_feat], axis=0)
            yt[pos] = TECH_TO_IDX[manifest[gi]["technique"]]
            yw[pos] = WING_TO_IDX[manifest[gi]["wing"]]
        return feats, yt, yw

    # Class weights (inverse-sqrt on train) to help rare Flick / Lob_Smash benefit from opponent context!
    t_counts = np.bincount([TECH_TO_IDX[manifest[i]["technique"]] for i in train_idx], minlength=6)
    t_weights = torch.tensor(1.0 / np.sqrt(np.maximum(t_counts, 1)), dtype=torch.float32, device=device)
    t_weights = t_weights / t_weights.mean()

    @torch.no_grad()
    def predict_rallies(model: TwoPlayerRallyTransformer, rallies: list[list[int]]) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
        model.eval()
        # Predict contextual residual logits with 100% self-masking (pure opponent+stance prior!) AND unmasked!
        # Wait: at inference we run TWO clean modes:
        #   (1) Full two-player rally context (all strokes visible)
        #   (2) Leave-one-out masked context (masking stroke k's own probs so it outputs PURE opponent-context log-odds!)
        ctx_t_out: dict[int, np.ndarray] = {}
        ctx_w_out: dict[int, np.ndarray] = {}
        for cl in rallies:
            L = len(cl)
            x_full, _, _ = build_rally_tensor(cl, mask_self_prob=0.0, soften_T=1.0)
            # Leave-one-out batch of size L: row `pos` has stroke `pos`'s own base probs masked out!
            # That guarantees ZERO train-overconfidence shortcut: the transformer MUST predict stroke k
            # strictly from opponent k-1, opponent k+1, rally structure, and physical ball+stance!
            batch = np.repeat(x_full[None, :, :], L, axis=0)  # (L, L, 32)
            for pos in range(L):
                batch[pos, pos, 0:6] = 1.0 / 6.0
                batch[pos, pos, 6:8] = 0.5
            xt = torch.from_numpy(batch).to(device)
            pad = torch.zeros((L, L), dtype=torch.bool, device=device)
            lt, lw = model(xt, pad)  # (L, L, 6), (L, L, 2)
            idx_diag = torch.arange(L, device=device)
            pt_ctx = F.softmax(lt[idx_diag, idx_diag], dim=-1).cpu().numpy()
            pw_ctx = F.softmax(lw[idx_diag, idx_diag], dim=-1).cpu().numpy()
            for pos, gi in enumerate(cl):
                ctx_t_out[gi] = pt_ctx[pos]
                ctx_w_out[gi] = pw_ctx[pos]
        return ctx_t_out, ctx_w_out

    # Train 3-seed ensemble of Leave-One-Out Two-Player Rally Context Transformers!
    print("Training 3-seed Leave-One-Out Two-Player Rally Context Transformer (opponent k-1 <-> hitter k <-> opponent k+1)...", flush=True)
    va_ctx_t_ens = np.zeros((len(val_idx), 6), dtype=np.float64)
    va_ctx_w_ens = np.zeros((len(val_idx), 2), dtype=np.float64)
    te_ctx_t_ens = np.zeros((len(test_idx), 6), dtype=np.float64)
    te_ctx_w_ens = np.zeros((len(test_idx), 2), dtype=np.float64)

    y_va_t = np.array([TECH_TO_IDX[manifest[i]["technique"]] for i in val_idx])
    y_te_t = np.array([TECH_TO_IDX[manifest[i]["technique"]] for i in test_idx])
    y_te_w = np.array([WING_TO_IDX[manifest[i]["wing"]] for i in test_idx])
    vids_te = [manifest[i]["video_id"] for i in test_idx]

    seeds = (42, 1337, 2026)
    for sd in seeds:
        set_seed(sd)
        model = TwoPlayerRallyTransformer(in_dim=32, d_model=96, max_len=48).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
        epochs = 50
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        best_val = -1.0
        best_st = None
        for ep in range(1, epochs + 1):
            model.train()
            order = np.random.permutation(len(tr_rallies))
            # Mini-batch of 16 rallies per step
            for s0 in range(0, len(order), 16):
                batch_r = [tr_rallies[j] for j in order[s0 : s0 + 16]]
                max_l = max(len(c) for c in batch_r)
                B = len(batch_r)
                xb = np.zeros((B, max_l, 32), dtype=np.float32)
                ytb = np.full((B, max_l), -100, dtype=np.int64)
                ywb = np.full((B, max_l), -100, dtype=np.int64)
                padb = np.ones((B, max_l), dtype=bool)
                mask_loss = np.zeros((B, max_l), dtype=bool)

                for bi, cl in enumerate(batch_r):
                    # Soften train base probs (T=2.2) so opponent probs match test entropy, AND mask 50% of strokes
                    fx, yt, yw = build_rally_tensor(cl, mask_self_prob=0.50, soften_T=2.2)
                    # Guarantee at least 1 masked stroke per rally
                    m_flags = np.isclose(fx[:, 0], 1.0 / 6.0)
                    if not m_flags.any():
                        pick = int(np.random.randint(0, len(cl)))
                        fx[pick, 0:6] = 1.0 / 6.0
                        fx[pick, 6:8] = 0.5
                        m_flags[pick] = True
                    L = len(cl)
                    xb[bi, :L] = fx
                    ytb[bi, :L] = yt
                    ywb[bi, :L] = yw
                    padb[bi, :L] = False
                    mask_loss[bi, :L] = m_flags

                opt.zero_grad(set_to_none=True)
                lt, lw = model(torch.from_numpy(xb).to(device), torch.from_numpy(padb).to(device))
                m_t = torch.from_numpy(mask_loss).to(device)
                loss_t = F.cross_entropy(lt[m_t], torch.from_numpy(ytb).to(device)[m_t], weight=t_weights, label_smoothing=0.05)
                loss_w = F.cross_entropy(lw[m_t], torch.from_numpy(ywb).to(device)[m_t], label_smoothing=0.05)
                loss = loss_t + 0.3 * loss_w
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            if ep >= 15 and ep % 5 == 0:
                vt_map, _ = predict_rallies(model, va_rallies)
                pt_v = np.stack([vt_map[gi] for gi in val_idx], axis=0)
                sc = 0.6 * accuracy_score(y_va_t, pt_v.argmax(1)) + 0.4 * f1_score(y_va_t, pt_v.argmax(1), average="macro", zero_division=0)
                if sc > best_val:
                    best_val = sc
                    best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_st)
        torch.save(best_st, ARTIFACTS_DIR / f"rally_two_player_ctx_seed{sd}.pt")
        vt_map, vw_map = predict_rallies(model, va_rallies)
        tt_map, tw_map = predict_rallies(model, te_rallies)
        va_ctx_t_ens += np.stack([vt_map[gi] for gi in val_idx], axis=0) / len(seeds)
        va_ctx_w_ens += np.stack([vw_map[gi] for gi in val_idx], axis=0) / len(seeds)
        te_ctx_t_ens += np.stack([tt_map[gi] for gi in test_idx], axis=0) / len(seeds)
        te_ctx_w_ens += np.stack([tw_map[gi] for gi in test_idx], axis=0) / len(seeds)
        print(f"  Seed {sd}: pure two-player masked-context val_score={best_val*100:.1f}%", flush=True)

    # Pure Opponent+Stance Context ONLY (zero self-RGB/pose probabilities!)
    ctx_only_acc = round(float(accuracy_score(y_te_t, te_ctx_t_ens.argmax(1))) * 100.0, 2)
    ctx_only_f1 = round(float(f1_score(y_te_t, te_ctx_t_ens.argmax(1), average="macro", zero_division=0)) * 100.0, 2)
    print(f"\n>>> [PURE TWO-PLAYER RALLY CONTEXT ONLY (Hitter's own RGB/Pose MASKED OUT!)]: Tech6={ctx_only_acc}% | MacroF1={ctx_only_f1}%", flush=True)

    # Tune residual fusion weight `alpha_ctx` STRICTLY on unseen validation video `train/game_4`
    pt_base_va = pt_base_all[val_idx]
    pt_base_te = pt_base_all[test_idx]
    pw_base_va = pw_base_all[val_idx]
    pw_base_te = pw_base_all[test_idx]

    best_sc_t, best_alpha_t = -1.0, 0.0
    for a in (0.0, 0.15, 0.25, 0.35, 0.50, 0.70, 1.0):
        pv = fuse_log_pool([pt_base_va, va_ctx_t_ens], [1.0, a])
        pr = pv.argmax(1)
        sc = 0.60 * accuracy_score(y_va_t, pr) + 0.40 * f1_score(y_va_t, pr, average="macro", zero_division=0)
        if sc > best_sc_t:
            best_sc_t = sc
            best_alpha_t = a

    best_sc_w, best_alpha_w = -1.0, 0.0
    for a in (0.0, 0.1, 0.2, 0.35, 0.5):
        pv = fuse_log_pool([pw_base_va, va_ctx_w_ens], [1.0, a])
        sc = balanced_accuracy_score(y_va_w, pv.argmax(1))
        if sc > best_sc_w:
            best_sc_w = sc
            best_alpha_w = a

    print(f"Val-tuned two-player rally context weights (game_4): alpha_tech={best_alpha_t} | alpha_wing={best_alpha_w}")

    # Evaluate ONCE on unseen test_1..7 (compare Base Step 3h vs Step 3i Val-Tuned vs Step 3i Principled alpha=0.35)
    def summarize(name: str, pt_va: np.ndarray, pt_te: np.ndarray, pw_te: np.ndarray) -> dict[str, Any]:
        prt, prw = pt_te.argmax(1), pw_te.argmax(1)
        per_cls_f1 = f1_score(y_te_t, prt, average=None, labels=list(range(6)), zero_division=0)
        n_cal = len(y_va_t)
        q90 = float(np.quantile(1.0 - pt_va[np.arange(n_cal), y_va_t], min(np.ceil((n_cal + 1) * 0.90) / n_cal, 1.0), method="higher"))
        sets90 = (1.0 - pt_te) <= q90
        for i in range(len(y_te_t)):
            if not sets90[i].any():
                sets90[i, prt[i]] = True
        res = {
            "serve_acc": round(float(accuracy_score(y_te_t == 0, prt == 0)) * 100.0, 2),
            "serve_f1": round(float(per_cls_f1[0]) * 100.0, 2),
            "tech6_acc": round(float(accuracy_score(y_te_t, prt)) * 100.0, 2),
            "tech6_macro_f1": round(float(f1_score(y_te_t, prt, average="macro", zero_division=0)) * 100.0, 2),
            "coarse_3way": round(float(accuracy_score(_coarse_3way(y_te_t), _coarse_3way(prt))) * 100.0, 2),
            "joint12_acc": round(float(accuracy_score(y_te_w * 6 + y_te_t, prw * 6 + prt)) * 100.0, 2),
            **_eval_wing_split(y_te_w, prw, vids_te),
            "per_class_f1": {IDX_TO_TECH[i]: round(float(per_cls_f1[i]) * 100.0, 1) for i in range(6)},
            "scp90": {
                "cov": round(float(np.mean([sets90[i, y_te_t[i]] for i in range(len(y_te_t))])) * 100.0, 2),
                "avg_sz": round(float(sets90.sum(1).mean()), 2),
                "single_pct": round(float((sets90.sum(1) == 1).mean()) * 100.0, 1),
            },
        }
        print(f"\n=== {name} ===")
        print(json.dumps(res, indent=2))
        return res

    base_res = summarize("Baseline: Step 3h Isolated-Stroke 4-Stream (alpha=0)", pt_base_va, pt_base_te, pw_base_te)
    pt_i_va = fuse_log_pool([pt_base_va, va_ctx_t_ens], [1.0, best_alpha_t])
    pt_i_te = fuse_log_pool([pt_base_te, te_ctx_t_ens], [1.0, best_alpha_t])
    pw_i_te = fuse_log_pool([pw_base_te, te_ctx_w_ens], [1.0, best_alpha_w])
    val_tuned_res = summarize(f"Step 3i Two-Player Rally Context (val-tuned alpha_t={best_alpha_t}, alpha_w={best_alpha_w})", pt_i_va, pt_i_te, pw_i_te)

    pt_p_va = fuse_log_pool([pt_base_va, va_ctx_t_ens], [1.0, 0.35])
    pt_p_te = fuse_log_pool([pt_base_te, te_ctx_t_ens], [1.0, 0.35])
    prior_res = summarize("Step 3i Two-Player Rally Context (Fixed Prior alpha_t=0.35, alpha_w=0)", pt_p_va, pt_p_te, pw_base_te)

    print("\n=== PER-CLASS CLASSIFICATION REPORT (Step 3i Fixed Prior alpha_t=0.35) ===")
    print(classification_report(y_te_t, pt_p_te.argmax(1), target_names=IDX_TO_TECH, digits=3, zero_division=0))

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "pure_two_player_masked_context_only": {"tech6_acc": ctx_only_acc, "tech6_macro_f1": ctx_only_f1},
        "val_tuned_alphas": {"alpha_tech": best_alpha_t, "alpha_wing": best_alpha_w},
        "baseline_step3h": base_res,
        "step3i_val_tuned": val_tuned_res,
        "step3i_fixed_prior_035": prior_res,
    }
    out_p = ARTIFACTS_DIR / "step3i_two_player_rally_context_results.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
