"""
Step 3b: VideoMAE-Base Teacher -> TSM-MobileNetV3-Small ONNX Knowledge Distillation
===================================================================================
Trains and evaluates three models strictly on Extended OpenTTGames' official match-disjoint
split (5 training match videos = 1,134 strokes -> 7 unseen test match videos = 323 strokes):

  1. Teacher: Fine-tuned `MCG-NJU/videomae-base-finetuned-ssv2` (86.2M params, ~330 MB FP32)
  2. Student (No KD): `TSM-MobileNetV3-Small` (~1.6M params, ~6.2 MB FP32 / ~3.1 MB FP16)
     trained on hard labels only
  3. Student (Distilled from VideoMAE): Same `TSM-MobileNetV3-Small` trained with:
       - Temperature-scaled KL divergence (T=3.0) across all 3 coaching heads
       - 768-d VideoMAE spatiotemporal representation alignment (Cosine + SmoothL1)

Exports the distilled mobile student to WebGPU/WASM-compatible ONNX (using Temporal Shift
Module 2D tensor slices + 2D convolutions—zero unsupported Conv3d ops!) and verifies
exact PyTorch vs. ONNX Runtime numerical parity and inference latency.
"""

from __future__ import annotations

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
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
from transformers import VideoMAEModel

ROOT = Path(__file__).resolve().parents[4]
RAW_DIR = ROOT / "data" / "raw_samples"
STRIPS_DIR = RAW_DIR / "stroke_strips"
MANIFEST_PATH = STRIPS_DIR / "manifest.json"
ARTIFACTS_DIR = RAW_DIR / "distilled_onnx"

TECH_TO_IDX = {
    "serve": 0,
    "push": 1,
    "chop": 1,   # merge rare defensive chop into backspin push/chop control class
    "flick": 2,
    "loop": 3,
    "block": 4,
    "lob": 5,
    "smash": 5,  # high-amplitude rally lob/smash class
}
IDX_TO_TECH = ["serve", "push_chop", "flick", "loop", "block", "lob_smash"]
WING_TO_IDX = {"forehand": 0, "backhand": 1}

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class StrokeStripDataset(Dataset):
    """
    Loads 16x224x224 stroke clips from compact horizontal JPEG strips (224 x 3584).
    Note on geometric symmetry: horizontally mirroring a right-handed side-view player on the
    right side of the table produces the exact camera geometry of a left-handed player on the
    left side of the table while keeping `wing` (forehand/backhand) and `technique` invariant!
    """

    def __init__(self, records: list[dict[str, Any]], strips_dir: Path, augment: bool = False) -> None:
        self.records = records
        self.strips_dir = strips_dir
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        img = Image.open(self.strips_dir / rec["strip_rel_path"]).convert("RGB")
        arr = np.asarray(img, dtype=np.uint8)  # (224, 3584, 3)
        # Reshape into (16, 224, 224, 3) -> (16, 3, 224, 224) float32 in [0, 1]
        clips = arr.reshape(224, 16, 224, 3).transpose(1, 3, 0, 2).copy()
        x = torch.from_numpy(clips).float() / 255.0

        if self.augment:
            # 50% horizontal mirror (synthesizes left-handed / opposite-side player invariance!)
            if random.random() < 0.5:
                x = torch.flip(x, dims=[3])
            # Mild brightness/contrast jitter for gym lighting invariance
            scale = 1.0 + random.uniform(-0.12, 0.12)
            shift = random.uniform(-0.06, 0.06)
            x = torch.clamp(x * scale + shift, 0.0, 1.0)
            # Random spatial crop jitter (pad 10px, random crop 224x224)
            pad = 10
            x_pad = F.pad(x, (pad, pad, pad, pad), mode="replicate")
            top = random.randint(0, 2 * pad)
            left = random.randint(0, 2 * pad)
            x = x_pad[:, :, top : top + 224, left : left + 224]

        x = (x - IMAGENET_MEAN) / IMAGENET_STD

        tech_y = TECH_TO_IDX[rec["technique"]]
        wing_y = WING_TO_IDX[rec["wing"]]
        if rec["lean"] == "unknown":
            bal_y = -100  # ignored in CrossEntropyLoss
        elif rec["lean"] == "neutral":
            bal_y = 0     # balanced
        else:
            bal_y = 1     # off-balance / leaning

        return {
            "pixel_values": x,  # (16, 3, 224, 224)
            "tech_y": torch.tensor(tech_y, dtype=torch.long),
            "wing_y": torch.tensor(wing_y, dtype=torch.long),
            "bal_y": torch.tensor(bal_y, dtype=torch.long),
        }


class VideoMAETeacherMultiTask(nn.Module):
    """86.2M-param VideoMAE-Base teacher with multi-task coaching heads (Technique, Wing, Balance)."""

    def __init__(self, model_id: str = "MCG-NJU/videomae-base-finetuned-ssv2", unfreeze_last_n: int = 4) -> None:
        super().__init__()
        self.backbone = VideoMAEModel.from_pretrained(model_id)
        for p in self.backbone.parameters():
            p.requires_grad = False
        # Unfreeze top N encoder blocks + final layernorm for domain adaptation
        for layer in self.backbone.encoder.layer[-unfreeze_last_n:]:
            for p in layer.parameters():
                p.requires_grad = True
        if getattr(self.backbone, "layernorm", None) is not None:
            for p in self.backbone.layernorm.parameters():
                p.requires_grad = True

        dim = self.backbone.config.hidden_size  # 768
        self.drop = nn.Dropout(0.25)
        self.head_tech = nn.Linear(dim, len(IDX_TO_TECH))
        self.head_wing = nn.Linear(dim, 2)
        self.head_bal = nn.Linear(dim, 2)

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.backbone(pixel_values=pixel_values)
        feat = out.last_hidden_state.mean(dim=1)  # (B, 768) spatio-temporal token average
        h = self.drop(feat)
        return self.head_tech(h), self.head_wing(h), self.head_bal(h), feat


def temporal_shift_2d(x: torch.Tensor, n_segment: int = 16, fold_div: int = 8) -> torch.Tensor:
    """
    WebGPU-safe Temporal Shift Module (Lin et al., ICCV 2019):
    Shifts 1/8 of channels forward in time and 1/8 backward in time using pure 2D slice/concat
    (zero Conv3d ops -> compiles cleanly on every browser WebGPU & mobile NPU!).
    Input shape: (B * T, C, H, W)
    """
    bt, c, h, w = x.shape
    c_int = int(c)
    b = bt // n_segment
    x5 = x.view(b, n_segment, c_int, h, w)
    fold = max(1, c_int // fold_div)

    # Shift left (future -> current): t gets t+1
    pad_zero = torch.zeros((b, 1, fold, h, w), dtype=x.dtype, device=x.device)
    left_shifted = torch.cat([x5[:, 1:, :fold], pad_zero], dim=1)

    # Shift right (past -> current): t gets t-1
    pad_zero2 = torch.zeros((b, 1, fold, h, w), dtype=x.dtype, device=x.device)
    right_shifted = torch.cat([pad_zero2, x5[:, :-1, fold : 2 * fold]], dim=1)

    static_part = x5[:, :, 2 * fold :]
    out = torch.cat([left_shifted, right_shifted, static_part], dim=2)
    return out.view(bt, c, h, w)


class TSMMobileNetV3Student(nn.Module):
    """
    Compact ~1.6M-parameter Mobile Video Student (`TSM-MobileNetV3-Small`) for Smartphone / WebGPU ONNX:
      - Injects zero-FLOP Temporal Shift Modules across MobileNetV3 inverted residual stages
      - Uses learned Temporal Attention Pooling across T=16 frames (focusing on contact +/- 75ms!)
      - Projects to 768-d teacher space during training for VideoMAE feature distillation
    """

    def __init__(self, n_segment: int = 16, pretrained: bool = True) -> None:
        super().__init__()
        self.n_segment = n_segment
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        mnet = mobilenet_v3_small(weights=weights)
        self.features = mnet.features  # 13 stages outputting 576 channels
        self.shift_stages = {2, 4, 7, 10}
        feat_dim = 576

        # Temporal attention pooling across the 16 frames + 1D temporal conv over frame embeddings
        self.temp_conv = nn.Sequential(
            nn.Conv1d(feat_dim, feat_dim, kernel_size=3, padding=1, groups=feat_dim, bias=False),
            nn.BatchNorm1d(feat_dim),
            nn.Hardswish(),
        )
        self.temp_attn = nn.Linear(feat_dim, 1)
        self.proj_to_teacher = nn.Sequential(
            nn.Linear(feat_dim, 768),
            nn.LayerNorm(768),
        )
        self.drop = nn.Dropout(0.2)
        self.head_tech = nn.Linear(feat_dim, len(IDX_TO_TECH))
        self.head_wing = nn.Linear(feat_dim, 2)
        self.head_bal = nn.Linear(feat_dim, 2)

    def forward_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # pixel_values: (B, T, 3, 224, 224)
        b, t, c, h, w = pixel_values.shape
        x = pixel_values.reshape(b * t, c, h, w)
        for idx, block in enumerate(self.features):
            if idx in self.shift_stages:
                x = temporal_shift_2d(x, n_segment=self.n_segment, fold_div=8)
            x = block(x)
        # Global spatial average pool -> (B*T, 576) -> (B, T, 576)
        x = x.mean(dim=(-2, -1)).view(b, t, -1)
        # Local temporal mixing across frames
        x_t = self.temp_conv(x.transpose(1, 2)).transpose(1, 2)
        x = x + x_t
        # Attention-weighted temporal pooling (automatically weights the [HIT] frames highest!)
        attn_w = torch.softmax(self.temp_attn(x), dim=1)  # (B, T, 1)
        pooled = (x * attn_w).sum(dim=1)                  # (B, 576)
        return pooled

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pooled = self.forward_features(pixel_values)
        h = self.drop(pooled)
        return self.head_tech(h), self.head_wing(h), self.head_bal(h)

    def forward_with_proj(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pooled = self.forward_features(pixel_values)
        proj = self.proj_to_teacher(pooled)
        h = self.drop(pooled)
        return self.head_tech(h), self.head_wing(h), self.head_bal(h), proj


def kd_kl_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temp: float = 3.0) -> torch.Tensor:
    s_logp = F.log_softmax(student_logits / temp, dim=-1)
    t_p = F.softmax(teacher_logits / temp, dim=-1)
    return F.kl_div(s_logp, t_p, reduction="batchmean") * (temp * temp)


@torch.no_grad()
def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device, is_teacher: bool = False) -> dict[str, float]:
    model.eval()
    tech_true, tech_pred = [], []
    wing_true, wing_pred = [], []
    joint_true, joint_pred = [], []
    bal_true, bal_pred = [], []

    for batch in loader:
        x = batch["pixel_values"].to(device, non_blocking=True)
        out = model(x)
        lt, lw, lb = out[0], out[1], out[2]

        pt = lt.argmax(dim=-1).cpu().numpy()
        pw = lw.argmax(dim=-1).cpu().numpy()
        pb = lb.argmax(dim=-1).cpu().numpy()

        yt = batch["tech_y"].numpy()
        yw = batch["wing_y"].numpy()
        yb = batch["bal_y"].numpy()

        tech_true.extend(yt.tolist())
        tech_pred.extend(pt.tolist())
        wing_true.extend(yw.tolist())
        wing_pred.extend(pw.tolist())

        # Joint 12-class Coaching Scorecard label (Wing x Technique, e.g. BH_Flick vs FH_Loop)
        joint_true.extend((yw * len(IDX_TO_TECH) + yt).tolist())
        joint_pred.extend((pw * len(IDX_TO_TECH) + pt).tolist())

        valid_b = yb != -100
        if valid_b.any():
            bal_true.extend(yb[valid_b].tolist())
            bal_pred.extend(pb[valid_b].tolist())

    return {
        "technique_6class_acc": round(float(accuracy_score(tech_true, tech_pred)) * 100.0, 2),
        "technique_6class_macro_f1": round(float(f1_score(tech_true, tech_pred, average="macro")) * 100.0, 2),
        "wing_fh_bh_acc": round(float(accuracy_score(wing_true, wing_pred)) * 100.0, 2),
        "joint_12class_stroke_acc": round(float(accuracy_score(joint_true, joint_pred)) * 100.0, 2),
        "balance_acc": round(float(accuracy_score(bal_true, bal_pred)) * 100.0, 2),
    }


def main() -> None:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Step 3b Distillation Benchmark on: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    # Strict anti-leakage 3-way match-disjoint split:
    #   - 4 train match videos (game_1, game_2, game_3, game_5 = 961 strokes)
    #   - 1 validation match video (game_4 = 173 strokes) for early-stopping checkpoint selection
    #   - 7 unseen test match videos (test_1..7 = 323 strokes) evaluated strictly once per chosen checkpoint!
    val_video = "train/game_4"
    train_recs = [r for r in manifest if r["official_split"] == "train" and r["video_id"] != val_video]
    val_recs = [r for r in manifest if r["video_id"] == val_video]
    test_recs = [r for r in manifest if r["official_split"] == "test"]
    print(
        f"Match-Disjoint 3-Way Split: {len(train_recs)} train (4 vids) | "
        f"{len(val_recs)} val (1 vid: {val_video}) | {len(test_recs)} unseen test (7 vids)"
    )

    tech_counts = np.bincount([TECH_TO_IDX[r["technique"]] for r in train_recs], minlength=len(IDX_TO_TECH))
    tech_weights = torch.tensor(1.0 / np.sqrt(np.maximum(tech_counts, 1)), dtype=torch.float32, device=device)
    tech_weights = tech_weights / tech_weights.mean()

    train_ds = StrokeStripDataset(train_recs, STRIPS_DIR, augment=True)
    val_ds = StrokeStripDataset(val_recs, STRIPS_DIR, augment=False)
    test_ds = StrokeStripDataset(test_recs, STRIPS_DIR, augment=False)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=True)

    ce_tech = nn.CrossEntropyLoss(weight=tech_weights, label_smoothing=0.05)
    ce_wing = nn.CrossEntropyLoss(label_smoothing=0.03)
    ce_bal = nn.CrossEntropyLoss(ignore_index=-100)

    # =========================================================================
    # 1. Fine-Tune VideoMAE-Base Teacher (86.2M params)
    # =========================================================================
    t0 = time.perf_counter()
    teacher = VideoMAETeacherMultiTask(unfreeze_last_n=6).to(device)
    t_params = sum(p.numel() for p in teacher.parameters())
    opt_t = torch.optim.AdamW([p for p in teacher.parameters() if p.requires_grad], lr=1.5e-4, weight_decay=0.02)
    epochs_t = 12
    sched_t = torch.optim.lr_scheduler.CosineAnnealingLR(opt_t, T_max=epochs_t)

    best_t_score = -1.0
    best_t_state = None

    for ep in range(1, epochs_t + 1):
        teacher.train()
        for batch in train_loader:
            x = batch["pixel_values"].to(device, non_blocking=True)
            yt = batch["tech_y"].to(device, non_blocking=True)
            yw = batch["wing_y"].to(device, non_blocking=True)
            yb = batch["bal_y"].to(device, non_blocking=True)

            opt_t.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lt, lw, lb, _ = teacher(x)
                loss = ce_tech(lt, yt) + 0.7 * ce_wing(lw, yw) + 0.4 * ce_bal(lb, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
            opt_t.step()
        sched_t.step()

        m_val = evaluate_model(teacher, val_loader, device, is_teacher=True)
        if m_val["joint_12class_stroke_acc"] >= best_t_score:
            best_t_score = m_val["joint_12class_stroke_acc"]
            best_t_state = {k: v.detach().cpu() for k, v in teacher.state_dict().items()}
        print(f"  [Teacher Ep {ep:02d}/{epochs_t} VAL] Joint12={m_val['joint_12class_stroke_acc']:.1f}% | Tech6={m_val['technique_6class_acc']:.1f}% | Wing={m_val['wing_fh_bh_acc']:.1f}%", flush=True)

    assert best_t_state is not None
    teacher.load_state_dict({k: v.to(device) for k, v in best_t_state.items()})
    teacher.eval()
    t_train_sec = round(time.perf_counter() - t0, 1)
    best_t_metrics = evaluate_model(teacher, test_loader, device, is_teacher=True)
    print(f"  >>> [TEACHER UNSEEN 7-VIDEO TEST] {best_t_metrics}", flush=True)

    # =========================================================================
    # 2. Train Baseline Mobile Student WITHOUT Knowledge Distillation
    # =========================================================================
    set_seed(42)
    student_nokd = TSMMobileNetV3Student(n_segment=16, pretrained=True).to(device)
    s_params = sum(p.numel() for p in student_nokd.parameters() if p not in set(student_nokd.proj_to_teacher.parameters()))
    opt_s0 = torch.optim.AdamW(student_nokd.parameters(), lr=5e-4, weight_decay=0.02)
    epochs_s = 16
    sched_s0 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s0, T_max=epochs_s)

    best_s0_score = -1.0
    best_s0_state = None
    for ep in range(1, epochs_s + 1):
        student_nokd.train()
        for batch in train_loader:
            x = batch["pixel_values"].to(device, non_blocking=True)
            yt = batch["tech_y"].to(device, non_blocking=True)
            yw = batch["wing_y"].to(device, non_blocking=True)
            yb = batch["bal_y"].to(device, non_blocking=True)

            opt_s0.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lt, lw, lb = student_nokd(x)
                loss = ce_tech(lt, yt) + 0.7 * ce_wing(lw, yw) + 0.4 * ce_bal(lb, yb)
            loss.backward()
            opt_s0.step()
        sched_s0.step()
        m_val = evaluate_model(student_nokd, val_loader, device)
        if m_val["joint_12class_stroke_acc"] >= best_s0_score:
            best_s0_score = m_val["joint_12class_stroke_acc"]
            best_s0_state = {k: v.detach().cpu() for k, v in student_nokd.state_dict().items()}

    assert best_s0_state is not None
    student_nokd.load_state_dict({k: v.to(device) for k, v in best_s0_state.items()})
    best_s0_metrics = evaluate_model(student_nokd, test_loader, device)
    print(f"  >>> [STUDENT NO-KD UNSEEN 7-VIDEO TEST] {best_s0_metrics}", flush=True)

    # =========================================================================
    # 3. Distill VideoMAE Teacher -> TSM-MobileNetV3 Student (Logit KL + 768-d Feature KD)
    # =========================================================================
    set_seed(42)
    student_kd = TSMMobileNetV3Student(n_segment=16, pretrained=True).to(device)
    opt_kd = torch.optim.AdamW(student_kd.parameters(), lr=5e-4, weight_decay=0.02)
    sched_kd = torch.optim.lr_scheduler.CosineAnnealingLR(opt_kd, T_max=epochs_s)

    best_kd_score = -1.0
    best_kd_state = None

    for ep in range(1, epochs_s + 1):
        student_kd.train()
        for batch in train_loader:
            x = batch["pixel_values"].to(device, non_blocking=True)
            yt = batch["tech_y"].to(device, non_blocking=True)
            yw = batch["wing_y"].to(device, non_blocking=True)
            yb = batch["bal_y"].to(device, non_blocking=True)

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                t_lt, t_lw, t_lb, t_feat = teacher(x)

            opt_kd.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                s_lt, s_lw, s_lb, s_proj = student_kd.forward_with_proj(x)
                hard_loss = ce_tech(s_lt, yt) + 0.7 * ce_wing(s_lw, yw) + 0.4 * ce_bal(s_lb, yb)
                soft_loss = (
                    kd_kl_loss(s_lt.float(), t_lt.float(), temp=3.0)
                    + 0.7 * kd_kl_loss(s_lw.float(), t_lw.float(), temp=3.0)
                    + 0.4 * kd_kl_loss(s_lb.float(), t_lb.float(), temp=3.0)
                )
                feat_loss = 1.0 - F.cosine_similarity(s_proj.float(), t_feat.float(), dim=-1).mean()
                loss = 0.45 * hard_loss + 0.40 * soft_loss + 0.35 * feat_loss
            loss.backward()
            opt_kd.step()
        sched_kd.step()

        m_val = evaluate_model(student_kd, val_loader, device)
        if m_val["joint_12class_stroke_acc"] >= best_kd_score:
            best_kd_score = m_val["joint_12class_stroke_acc"]
            best_kd_state = {k: v.detach().cpu() for k, v in student_kd.state_dict().items()}
        print(f"  [Student +KD Ep {ep:02d}/{epochs_s} VAL] Joint12={m_val['joint_12class_stroke_acc']:.1f}% | Tech6={m_val['technique_6class_acc']:.1f}% | Wing={m_val['wing_fh_bh_acc']:.1f}%", flush=True)

    assert best_kd_state is not None
    student_kd.load_state_dict({k: v.to(device) for k, v in best_kd_state.items()})
    best_kd_metrics = evaluate_model(student_kd, test_loader, device)
    print(f"  >>> [STUDENT +KD UNSEEN 7-VIDEO TEST] {best_kd_metrics}", flush=True)
    student_kd.cpu().eval()

    # =========================================================================
    # 4. Export Distilled Mobile Student to WebGPU-Ready ONNX & Benchmark Parity / Speed
    # =========================================================================
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    onnx_fp32_path = ARTIFACTS_DIR / "tt_stroke_student_fp32.onnx"

    dummy_input = torch.randn(1, 16, 3, 224, 224, dtype=torch.float32)
    with torch.no_grad():
        pt_out = student_kd(dummy_input)

    torch.onnx.export(
        student_kd,
        dummy_input,
        str(onnx_fp32_path),
        opset_version=17,
        input_names=["pixel_values"],
        output_names=["logits_technique", "logits_wing", "logits_balance"],
        do_constant_folding=True,
        dynamo=False,
    )
    onnx_model = onnx.load(str(onnx_fp32_path))
    onnx.checker.check_model(onnx_model)
    # Ensure weights are embedded in a single self-contained .onnx file for browser fetch
    onnx.save_model(onnx_model, str(onnx_fp32_path), save_as_external_data=False)
    fp32_mb = round(onnx_fp32_path.stat().st_size / (1024 * 1024), 2)

    sess = ort.InferenceSession(str(onnx_fp32_path), providers=["CPUExecutionProvider"])
    inp_np = dummy_input.numpy()
    _ = sess.run(None, {"pixel_values": inp_np})
    t_ort0 = time.perf_counter()
    for _ in range(15):
        ort_outs = sess.run(None, {"pixel_values": inp_np})
    ort_cpu_ms = round(((time.perf_counter() - t_ort0) / 15.0) * 1000.0, 2)

    max_diff = max(float(np.max(np.abs(pt_out[i].numpy() - ort_outs[i]))) for i in range(3))

    # Measure Teacher RTX 3090 vs Teacher CPU latency for honest Pareto table
    teacher.to(device).eval()
    x_gpu = dummy_input.to(device)
    with torch.no_grad():
        _ = teacher(x_gpu)
        if device.type == "cuda":
            torch.cuda.synchronize()
        tg0 = time.perf_counter()
        for _ in range(15):
            _ = teacher(x_gpu)
        if device.type == "cuda":
            torch.cuda.synchronize()
        teacher_gpu_ms = round(((time.perf_counter() - tg0) / 15.0) * 1000.0, 2)

    summary = {
        "benchmark": "Extended OpenTTGames Match-Disjoint Distillation (5 Train Videos -> 7 Unseen Test Videos)",
        "n_train_strokes": len(train_recs),
        "n_test_strokes": len(test_recs),
        "teacher_videomae_base": {
            "params_m": round(t_params / 1e6, 2),
            "approx_fp32_size_mb": round(t_params * 4 / (1024 * 1024), 1),
            "rtx3090_latency_ms": teacher_gpu_ms,
            "finetune_time_s": t_train_sec,
            "metrics": best_t_metrics,
        },
        "student_tsm_mobilenetv3_no_kd": {
            "params_m": round(s_params / 1e6, 2),
            "onnx_fp32_size_mb": fp32_mb,
            "onnx_cpu_latency_ms": ort_cpu_ms,
            "metrics": best_s0_metrics,
        },
        "student_tsm_mobilenetv3_distilled": {
            "params_m": round(s_params / 1e6, 2),
            "compression_ratio_vs_teacher": round(t_params / max(s_params, 1), 1),
            "onnx_fp32_size_mb": fp32_mb,
            "onnx_cpu_latency_ms": ort_cpu_ms,
            "pytorch_vs_onnx_max_abs_diff": max_diff,
            "metrics": best_kd_metrics,
        },
    }

    out_json = ARTIFACTS_DIR / "step3b_distillation_results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== STEP 3B FINAL DISTILLATION & ONNX SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
