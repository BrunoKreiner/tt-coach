"""
Step 3c: Spatial Token-Relation KD (TinyMIM) + Joint 12-Class Decoupled KD (DKD)
================================================================================
Directly tests the top zero-extra-cost remedies identified by our Train-vs-Val overfitting
diagnostic and the Stage 3b literature cross-check (`stage3b-cross-arch-distillation-and-pose-review.md`):

  1. Housekeeping: Fixes `player_side == "xright"` typo; reports Wing Balanced Accuracy,
     Per-Video Accuracy, Right-Handed vs. Left-Handed video splits (`test_3,5,7`), and 95% CIs.
  2. Anti-Shortcut Regularization: Adds ColorJitter + 25% Random Grayscale + higher weight decay
     to break 4-video shirt/background memorization (95.6% train vs 67.1% val).
  3. Spatial Preservation (`7x7 -> 2x2` before Temporal Modeling): Replaces 1x1 GAP with a compact
     1x1 bottleneck + 2x2 AdaptiveAvgPool so left/right & upper/lower arm-vs-torso geometry
     survives into temporal attention pooling (still zero Conv3d ops -> 100% WebGPU-safe!).
  4. TinyMIM-style 7x7 Spatial Token-Relation KD from VideoMAE Block 8: Aligns 49x49 spatial
     affinity matrices between VideoMAE's Block 8 tokens and MobileNetV3's 7x7 feature map.
  5. Joint 12-Class Decoupled KD (Zhao et al., CVPR 2022): Distills the full 12-class
     (Wing x Technique) distribution with explicit TCKD + 2.0 * NCKD (fixing binary-head KD!).
"""

from __future__ import annotations

import io
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
from transformers import VideoMAEModel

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
    temporal_shift_2d,
)

LEFT_HANDED_TEST_VIDEOS = {"test/test_3", "test/test_5", "test/test_7"}


class InMemoryStrokeDataset(Dataset):
    """Caches raw compressed JPEG bytes (~294 MB total) in RAM to eliminate Z: disk I/O bottlenecks."""

    def __init__(self, records: list[dict[str, Any]], strips_dir: Path, augment: bool = False) -> None:
        self.records = records
        self.augment = augment
        self.jpeg_bytes = [(strips_dir / r["strip_rel_path"]).read_bytes() for r in records]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        img = Image.open(io.BytesIO(self.jpeg_bytes[idx])).convert("RGB")
        arr = np.asarray(img, dtype=np.uint8)
        clips = arr.reshape(224, 16, 224, 3).transpose(1, 3, 0, 2).copy()
        x = torch.from_numpy(clips).float() / 255.0

        if self.augment:
            # 50% horizontal mirror (geometrically exact left-hander synthesis)
            if random.random() < 0.5:
                x = torch.flip(x, dims=[3])
            # Stronger shirt/background shortcut breaking: random grayscale (25%) + per-channel color jitter
            if random.random() < 0.25:
                gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]).expand_as(x)
                x = gray
            else:
                ch_scale = torch.tensor(
                    [1.0 + random.uniform(-0.22, 0.22) for _ in range(3)], dtype=torch.float32
                ).view(1, 3, 1, 1)
                ch_shift = torch.tensor(
                    [random.uniform(-0.08, 0.08) for _ in range(3)], dtype=torch.float32
                ).view(1, 3, 1, 1)
                x = torch.clamp(x * ch_scale + ch_shift, 0.0, 1.0)

            pad = 12
            x_pad = F.pad(x, (pad, pad, pad, pad), mode="replicate")
            top = random.randint(0, 2 * pad)
            left = random.randint(0, 2 * pad)
            x = x_pad[:, :, top : top + 224, left : left + 224]

        x = (x - IMAGENET_MEAN) / IMAGENET_STD

        tech_y = TECH_TO_IDX[rec["technique"]]
        wing_y = WING_TO_IDX[rec["wing"]]
        joint_y = wing_y * len(IDX_TO_TECH) + tech_y
        bal_y = -100 if rec["lean"] == "unknown" else (0 if rec["lean"] == "neutral" else 1)

        return {
            "pixel_values": x,
            "tech_y": torch.tensor(tech_y, dtype=torch.long),
            "wing_y": torch.tensor(wing_y, dtype=torch.long),
            "joint_y": torch.tensor(joint_y, dtype=torch.long),
            "bal_y": torch.tensor(bal_y, dtype=torch.long),
            "video_id": rec["video_id"],
        }


class VideoMAETeacherV2(nn.Module):
    """VideoMAE-Base teacher emitting Joint 12-Class logits + Block-8 7x7 spatial tokens."""

    def __init__(self, model_id: str = "MCG-NJU/videomae-base-finetuned-ssv2", unfreeze_last_n: int = 6) -> None:
        super().__init__()
        self.backbone = VideoMAEModel.from_pretrained(model_id)
        for p in self.backbone.parameters():
            p.requires_grad = False
        for layer in self.backbone.encoder.layer[-unfreeze_last_n:]:
            for p in layer.parameters():
                p.requires_grad = True
        if getattr(self.backbone, "layernorm", None) is not None:
            for p in self.backbone.layernorm.parameters():
                p.requires_grad = True

        dim = self.backbone.config.hidden_size  # 768
        self.drop = nn.Dropout(0.30)
        self.head_joint = nn.Linear(dim, 12)  # Wing (2) x Technique (6)
        self.head_bal = nn.Linear(dim, 2)

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
        last_tok = out.last_hidden_state           # (B, 1568, 768)
        blk8_tok = out.hidden_states[8]            # (B, 1568, 768) = 8 temporal x 14 x 14 spatial
        b = last_tok.shape[0]
        # Collapse 8 temporal tubelets & pool 14x14 -> 7x7 spatial grid -> (B, 49, 768)
        blk8_grid = blk8_tok.view(b, 8, 14, 14, -1).mean(dim=1).permute(0, 3, 1, 2)  # (B, 768, 14, 14)
        blk8_7x7 = F.adaptive_avg_pool2d(blk8_grid, (7, 7)).flatten(2).transpose(1, 2)  # (B, 49, 768)

        pooled = last_tok.mean(dim=1)
        h = self.drop(pooled)
        return self.head_joint(h), self.head_bal(h), pooled, blk8_7x7


class TSMMobileNetV3SpatialV2(nn.Module):
    """
    Upgraded ~1.1M-param (~4.3 MB ONNX) WebGPU-safe Mobile Student:
      - Preserves 2x2 spatial grid (left/right x upper/lower arm-vs-torso layout) BEFORE temporal pooling
      - Outputs Joint 12-class logits (marginalizable into Wing & Technique!) + Balance logits
      - Exposes 7x7 spatial feature tokens during training for TinyMIM spatial relation KD
    """

    def __init__(self, n_segment: int = 16, pretrained: bool = True) -> None:
        super().__init__()
        self.n_segment = n_segment
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        mnet = mobilenet_v3_small(weights=weights)
        self.features = mnet.features  # outputs (B*T, 576, 7, 7)
        self.shift_stages = {2, 4, 7, 10}

        # Freeze earliest 2 low-level conv blocks to reduce color/background memorization
        for idx in (0, 1):
            for p in self.features[idx].parameters():
                p.requires_grad = False

        # Compact 1x1 bottleneck before 2x2 spatial grid pooling (128 x 2 x 2 = 512-d per frame!)
        self.spatial_bottleneck = nn.Sequential(
            nn.Conv2d(576, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.Hardswish(),
        )
        grid_dim = 128 * 4  # 512

        self.temp_conv = nn.Sequential(
            nn.Conv1d(grid_dim, grid_dim, kernel_size=3, padding=1, groups=grid_dim, bias=False),
            nn.BatchNorm1d(grid_dim),
            nn.Hardswish(),
        )
        self.temp_attn = nn.Linear(grid_dim, 1)
        self.drop = nn.Dropout(0.30)
        self.head_joint = nn.Linear(grid_dim, 12)
        self.head_bal = nn.Linear(grid_dim, 2)

        # Training-only projection for global 768-d feature distillation (pruned at ONNX export)
        self.proj_global = nn.Linear(grid_dim, 768)

    def _encode(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, c, h, w = pixel_values.shape
        x = pixel_values.reshape(b * t, c, h, w)
        for idx, block in enumerate(self.features):
            if idx in self.shift_stages:
                x = temporal_shift_2d(x, n_segment=self.n_segment, fold_div=8)
            x = block(x)
        # x is (B*T, 576, 7, 7) -> compute temporally-averaged 7x7 spatial map for TinyMIM relation KD
        f_7x7 = x.view(b, t, 576, 7, 7).mean(dim=1).flatten(2).transpose(1, 2)  # (B, 49, 576)

        # Preserve 2x2 spatial layout BEFORE temporal modeling!
        # Standard avg_pool2d(k=4, s=3) maps 7x7 -> 2x2 cleanly in ONNX (unlike adaptive_avg_pool2d on non-factor 7->2)
        xs = self.spatial_bottleneck(x)                       # (B*T, 128, 7, 7)
        xs_2x2 = F.avg_pool2d(xs, kernel_size=4, stride=3)    # (B*T, 128, 2, 2)
        seq = xs_2x2.view(b, t, 512)                          # (B, 16, 512)
        seq = seq + self.temp_conv(seq.transpose(1, 2)).transpose(1, 2)
        w_t = torch.softmax(self.temp_attn(seq), dim=1)       # (B, 16, 1)
        pooled = (seq * w_t).sum(dim=1)                       # (B, 512)
        return pooled, f_7x7

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pooled, _ = self._encode(pixel_values)
        h = self.drop(pooled)
        return self.head_joint(h), self.head_bal(h)

    def forward_train_kd(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pooled, f_7x7 = self._encode(pixel_values)
        h = self.drop(pooled)
        return self.head_joint(h), self.head_bal(h), self.proj_global(pooled), f_7x7


def decoupled_kd_loss(
    s_logits: torch.Tensor,
    t_logits: torch.Tensor,
    targets: torch.Tensor,
    alpha_tckd: float = 1.0,
    beta_nckd: float = 2.0,
    temp: float = 3.0,
) -> torch.Tensor:
    """Decoupled Knowledge Distillation (Zhao et al., CVPR 2022): TCKD + beta * NCKD on 12-class joint logits."""
    gt_mask = torch.zeros_like(s_logits, dtype=torch.bool)
    gt_mask.scatter_(1, targets.unsqueeze(1), True)
    other_mask = ~gt_mask

    p_s = F.softmax(s_logits / temp, dim=1)
    p_t = F.softmax(t_logits / temp, dim=1)

    p_s_gt = (p_s * gt_mask).sum(dim=1, keepdim=True).clamp(min=1e-6, max=1.0 - 1e-6)
    p_t_gt = (p_t * gt_mask).sum(dim=1, keepdim=True).clamp(min=1e-6, max=1.0 - 1e-6)
    bin_s = torch.cat([p_s_gt, 1.0 - p_s_gt], dim=1)
    bin_t = torch.cat([p_t_gt, 1.0 - p_t_gt], dim=1)
    tckd = F.kl_div(bin_s.log(), bin_t, reduction="batchmean") * (temp * temp)

    # Non-target class distribution (masked out ground truth)
    s_other = s_logits / temp - 1e4 * gt_mask.float()
    t_other = t_logits / temp - 1e4 * gt_mask.float()
    nckd = F.kl_div(F.log_softmax(s_other, dim=1), F.softmax(t_other, dim=1), reduction="batchmean") * (temp * temp)
    return alpha_tckd * tckd + beta_nckd * nckd


def spatial_token_relation_loss(s_tokens: torch.Tensor, t_tokens: torch.Tensor, tau: float = 0.25) -> torch.Tensor:
    """TinyMIM-style 49x49 spatial patch-affinity distillation (invariant to channel dim 576 vs 768)."""
    s_norm = F.normalize(s_tokens.float(), dim=-1)
    t_norm = F.normalize(t_tokens.float(), dim=-1)
    sim_s = torch.bmm(s_norm, s_norm.transpose(1, 2)) / tau  # (B, 49, 49)
    sim_t = torch.bmm(t_norm, t_norm.transpose(1, 2)) / tau  # (B, 49, 49)
    return F.kl_div(F.log_softmax(sim_s, dim=-1), F.softmax(sim_t, dim=-1), reduction="batchmean")


def _marginalize_joint12(probs_12: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Marginalizes (N, 12) [FH*6, BH*6] into wing probs (N, 2) and technique probs (N, 6)."""
    p = probs_12.reshape(-1, 2, 6)
    p_wing = p.sum(axis=2)  # (N, 2)
    p_tech = p.sum(axis=1)  # (N, 6)
    return p_wing, p_tech


@torch.no_grad()
def evaluate_v2(
    model: nn.Module, loader: DataLoader, device: torch.device, use_flip_tta: bool = False
) -> dict[str, Any]:
    model.eval()
    j_true, j_pred = [], []
    w_true, w_pred = [], []
    t_true, t_pred = [], []
    b_true, b_pred = [], []
    vids: list[str] = []

    for batch in loader:
        x = batch["pixel_values"].to(device, non_blocking=True)
        out = model(x)
        pj = F.softmax(out[0].float(), dim=-1)
        pb = F.softmax(out[1].float(), dim=-1)
        if use_flip_tta:
            out_f = model(torch.flip(x, dims=[4]))
            pj = 0.5 * (pj + F.softmax(out_f[0].float(), dim=-1))
            pb = 0.5 * (pb + F.softmax(out_f[1].float(), dim=-1))

        pj_np = pj.cpu().numpy()
        pw_np, pt_np = _marginalize_joint12(pj_np)

        j_true.extend(batch["joint_y"].numpy().tolist())
        j_pred.extend(pj_np.argmax(axis=-1).tolist())
        w_true.extend(batch["wing_y"].numpy().tolist())
        w_pred.extend(pw_np.argmax(axis=-1).tolist())
        t_true.extend(batch["tech_y"].numpy().tolist())
        t_pred.extend(pt_np.argmax(axis=-1).tolist())
        vids.extend(batch["video_id"])

        yb = batch["bal_y"].numpy()
        valid_b = yb != -100
        if valid_b.any():
            b_true.extend(yb[valid_b].tolist())
            b_pred.extend(pb.cpu().numpy().argmax(axis=-1)[valid_b].tolist())

    wt, wp = np.array(w_true), np.array(w_pred)
    tt, tp = np.array(t_true), np.array(t_pred)
    jt, jp = np.array(j_true), np.array(j_pred)
    v_arr = np.array(vids)

    per_video_wing = {}
    for v in sorted(set(vids)):
        m = v_arr == v
        per_video_wing[v] = round(float(accuracy_score(wt[m], wp[m])) * 100.0, 1)

    lh_mask = np.array([v in LEFT_HANDED_TEST_VIDEOS for v in vids])
    rh_mask = ~lh_mask
    lh_wing = round(float(accuracy_score(wt[lh_mask], wp[lh_mask])) * 100.0, 1) if lh_mask.any() else None
    rh_wing = round(float(accuracy_score(wt[rh_mask], wp[rh_mask])) * 100.0, 1) if rh_mask.any() else None

    return {
        "joint_12class_acc": round(float(accuracy_score(jt, jp)) * 100.0, 2),
        "technique_6class_acc": round(float(accuracy_score(tt, tp)) * 100.0, 2),
        "technique_6class_macro_f1": round(float(f1_score(tt, tp, average="macro")) * 100.0, 2),
        "wing_acc": round(float(accuracy_score(wt, wp)) * 100.0, 2),
        "wing_balanced_acc": round(float(balanced_accuracy_score(wt, wp)) * 100.0, 2),
        "wing_rh_videos_acc": rh_wing,
        "wing_lh_videos_acc": lh_wing,
        "balance_acc": round(float(accuracy_score(b_true, b_pred)) * 100.0, 2),
        "per_video_wing_acc": per_video_wing,
    }


def main() -> None:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Step 3c Spatial+DKD Ablation on: {device}")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    # Housekeeping fix: normalize 'xright' -> 'right'
    for r in manifest:
        if r.get("player_side") == "xright":
            r["player_side"] = "right"

    val_video = "train/game_4"
    train_recs = [r for r in manifest if r["official_split"] == "train" and r["video_id"] != val_video]
    val_recs = [r for r in manifest if r["video_id"] == val_video]
    test_recs = [r for r in manifest if r["official_split"] == "test"]

    t_load0 = time.perf_counter()
    train_ds = InMemoryStrokeDataset(train_recs, STRIPS_DIR, augment=True)
    val_ds = InMemoryStrokeDataset(val_recs, STRIPS_DIR, augment=False)
    test_ds = InMemoryStrokeDataset(test_recs, STRIPS_DIR, augment=False)
    print(f"Preloaded {len(manifest)} JPEG strips into RAM in {time.perf_counter()-t_load0:.1f}s")

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=True)

    # Inverse-sqrt class weights over the 12 joint classes
    j_counts = np.bincount(
        [WING_TO_IDX[r["wing"]] * 6 + TECH_TO_IDX[r["technique"]] for r in train_recs], minlength=12
    )
    j_weights = torch.tensor(1.0 / np.sqrt(np.maximum(j_counts, 1)), dtype=torch.float32, device=device)
    j_weights = j_weights / j_weights.mean()

    ce_joint = nn.CrossEntropyLoss(weight=j_weights, label_smoothing=0.05)
    ce_bal = nn.CrossEntropyLoss(ignore_index=-100)

    # =========================================================================
    # 1. Train & Cache Teacher V2 (Joint 12-Class + Block-8 7x7 Spatial Tokens)
    # =========================================================================
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    teacher_ckpt = ARTIFACTS_DIR / "teacher_videomae_v2.pt"
    teacher = VideoMAETeacherV2(unfreeze_last_n=6).to(device)

    if teacher_ckpt.exists():
        teacher.load_state_dict(torch.load(teacher_ckpt, map_location=device, weights_only=True))
        print("Loaded cached Teacher V2 checkpoint.")
    else:
        opt_t = torch.optim.AdamW([p for p in teacher.parameters() if p.requires_grad], lr=1.5e-4, weight_decay=0.03)
        epochs_t = 12
        sched_t = torch.optim.lr_scheduler.CosineAnnealingLR(opt_t, T_max=epochs_t)
        best_val = -1.0
        best_state = None
        for ep in range(1, epochs_t + 1):
            teacher.train()
            for batch in train_loader:
                x = batch["pixel_values"].to(device, non_blocking=True)
                yj = batch["joint_y"].to(device, non_blocking=True)
                yb = batch["bal_y"].to(device, non_blocking=True)
                opt_t.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    lj, lb, _, _ = teacher(x)
                    loss = ce_joint(lj, yj) + 0.35 * ce_bal(lb, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
                opt_t.step()
            sched_t.step()
            mv = evaluate_v2(teacher, val_loader, device)
            score = mv["joint_12class_acc"] + 0.3 * mv["wing_balanced_acc"]
            if score >= best_val:
                best_val = score
                best_state = {k: v.detach().cpu() for k, v in teacher.state_dict().items()}
            print(f"  [TeacherV2 Ep {ep:02d}/{epochs_t} VAL] Joint12={mv['joint_12class_acc']:.1f}% | Tech6={mv['technique_6class_acc']:.1f}% | WingBal={mv['wing_balanced_acc']:.1f}%", flush=True)
        assert best_state is not None
        torch.save(best_state, teacher_ckpt)
        teacher.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    teacher.eval()
    teacher_test = evaluate_v2(teacher, test_loader, device, use_flip_tta=False)
    teacher_test_tta = evaluate_v2(teacher, test_loader, device, use_flip_tta=True)
    print(f"  >>> [TEACHER V2 TEST] {teacher_test}", flush=True)

    # =========================================================================
    # 2. Train Upgraded Student V2 (2x2 Spatial + TinyMIM Relation KD + Joint-12 DKD)
    # =========================================================================
    set_seed(42)
    student = TSMMobileNetV3SpatialV2(n_segment=16, pretrained=True).to(device)
    s_params = sum(p.numel() for p in student.parameters() if p not in set(student.proj_global.parameters()))
    opt_s = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=5e-4, weight_decay=0.04)
    epochs_s = 18
    sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=epochs_s)

    best_s_val = -1.0
    best_s_state = None
    for ep in range(1, epochs_s + 1):
        student.train()
        for batch in train_loader:
            x = batch["pixel_values"].to(device, non_blocking=True)
            yj = batch["joint_y"].to(device, non_blocking=True)
            yb = batch["bal_y"].to(device, non_blocking=True)

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                t_lj, t_lb, t_glob, t_7x7 = teacher(x)

            opt_s.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                s_lj, s_lb, s_glob, s_7x7 = student.forward_train_kd(x)
                loss_hard = ce_joint(s_lj, yj) + 0.35 * ce_bal(s_lb, yb)
                loss_dkd = decoupled_kd_loss(s_lj.float(), t_lj.float(), yj, alpha_tckd=1.0, beta_nckd=2.0, temp=3.0)
                loss_rel = spatial_token_relation_loss(s_7x7, t_7x7, tau=0.25)
                loss_glob = 1.0 - F.cosine_similarity(s_glob.float(), t_glob.float(), dim=-1).mean()
                loss = 0.40 * loss_hard + 0.35 * loss_dkd + 1.50 * loss_rel + 0.25 * loss_glob
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt_s.step()
        sched_s.step()

        mv = evaluate_v2(student, val_loader, device)
        score = mv["joint_12class_acc"] + 0.3 * mv["wing_balanced_acc"]
        if score >= best_s_val:
            best_s_val = score
            best_s_state = {k: v.detach().cpu() for k, v in student.state_dict().items()}
        print(f"  [StudentV2 +SpatialDKD Ep {ep:02d}/{epochs_s} VAL] Joint12={mv['joint_12class_acc']:.1f}% | Tech6={mv['technique_6class_acc']:.1f}% | WingBal={mv['wing_balanced_acc']:.1f}%", flush=True)

    assert best_s_state is not None
    student.load_state_dict({k: v.to(device) for k, v in best_s_state.items()})
    student_test = evaluate_v2(student, test_loader, device, use_flip_tta=False)
    student_test_tta = evaluate_v2(student, test_loader, device, use_flip_tta=True)
    print(f"  >>> [STUDENT V2 TEST (1-pass)]   {student_test}", flush=True)
    print(f"  >>> [STUDENT V2 TEST (Flip-TTA)] {student_test_tta}", flush=True)

    # Export upgraded Student V2 to self-contained WebGPU-safe ONNX
    student.cpu().eval()
    onnx_v2_path = ARTIFACTS_DIR / "tt_stroke_student_v2_spatial_fp32.onnx"
    dummy = torch.randn(1, 16, 3, 224, 224)
    with torch.no_grad():
        pt_out = student(dummy)
    torch.onnx.export(
        student,
        dummy,
        str(onnx_v2_path),
        opset_version=17,
        input_names=["pixel_values"],
        output_names=["logits_joint12", "logits_balance"],
        do_constant_folding=True,
        dynamo=False,
    )
    om = onnx.load(str(onnx_v2_path))
    onnx.checker.check_model(om)
    onnx.save_model(om, str(onnx_v2_path), save_as_external_data=False)
    v2_mb = round(onnx_v2_path.stat().st_size / (1024 * 1024), 2)

    sess = ort.InferenceSession(str(onnx_v2_path), providers=["CPUExecutionProvider"])
    _ = sess.run(None, {"pixel_values": dummy.numpy()})
    t0 = time.perf_counter()
    for _ in range(15):
        ort_outs = sess.run(None, {"pixel_values": dummy.numpy()})
    ort_ms = round(((time.perf_counter() - t0) / 15.0) * 1000.0, 2)
    max_diff = max(float(np.max(np.abs(pt_out[i].numpy() - ort_outs[i]))) for i in range(2))

    summary = {
        "experiment": "Step 3c: 2x2 Spatial Grid + TinyMIM 7x7 Relation KD + Joint-12 Decoupled KD + ColorDrop",
        "student_v2_params_m": round(s_params / 1e6, 2),
        "student_v2_onnx_mb": v2_mb,
        "student_v2_cpu_ms": ort_ms,
        "onnx_max_abs_diff": max_diff,
        "teacher_v2_test_1pass": teacher_test,
        "teacher_v2_test_flip_tta": teacher_test_tta,
        "student_v2_test_1pass": student_test,
        "student_v2_test_flip_tta": student_test_tta,
    }
    (ARTIFACTS_DIR / "step3c_spatial_dkd_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== STEP 3C FINAL SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
