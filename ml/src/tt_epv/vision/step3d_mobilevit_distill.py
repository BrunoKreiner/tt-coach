"""
Step 3d: Hybrid CNN+Transformer Student (`MobileViT-XS` + 1-Layer Temporal Attention)
====================================================================================
Tests whether replacing the pure local 3x3 CNN (`MobileNetV3-Small`, 69.0% Wing ceiling)
with a compact hybrid spatial-attention backbone (`apple/mobilevit-x-small`, 1.93M params,
~9 MB FP32 ONNX) + 1-layer 16-frame Temporal Self-Attention breaks the side-view Wing gap
while staying 100% WebGPU-safe (zero Conv3d ops).

Reuses the cached `VideoMAE Teacher V2` checkpoint (`teacher_videomae_v2.pt`, 72.5% Tech-6 /
86.7% Wing Bal-Acc / 63.2% Joint-12) so no teacher retraining is needed (~4-5 min on RTX 3090).
"""

from __future__ import annotations

import gc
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
from transformers import MobileViTConfig, MobileViTModel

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
from tt_epv.vision.step3c_spatial_dkd_ablation import (
    LEFT_HANDED_TEST_VIDEOS,
    VideoMAETeacherV2,
    _marginalize_joint12,
    decoupled_kd_loss,
    spatial_token_relation_loss,
)


class Raw01StrokeDataset(Dataset):
    """Returns [0, 1] RGB clips so MobileViT uses native [0, 1] scale and VideoMAE applies ImageNet norm."""

    def __init__(self, records: list[dict[str, Any]], strips_dir: Path, augment: bool = False) -> None:
        self.records = records
        self.augment = augment
        self.jpeg_bytes = [(strips_dir / r["strip_rel_path"]).read_bytes() for r in records]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        with Image.open(io.BytesIO(self.jpeg_bytes[idx])) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        clips = arr.reshape(224, 16, 224, 3).transpose(1, 3, 0, 2).copy()
        x = torch.from_numpy(clips).float() / 255.0

        if self.augment:
            # 50% horizontal mirror (geometrically exact left-hander synthesis)
            if random.random() < 0.5:
                x = torch.flip(x, dims=[3])
            # Gentle color/brightness jitter (strong enough to deter shirt shortcuts, mild enough for 2M student)
            if random.random() < 0.10:
                x = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]).expand_as(x)
            else:
                ch_scale = torch.tensor(
                    [1.0 + random.uniform(-0.14, 0.14) for _ in range(3)], dtype=torch.float32
                ).view(1, 3, 1, 1)
                ch_shift = torch.tensor(
                    [random.uniform(-0.05, 0.05) for _ in range(3)], dtype=torch.float32
                ).view(1, 3, 1, 1)
                x = torch.clamp(x * ch_scale + ch_shift, 0.0, 1.0)

            pad = 10
            x_pad = F.pad(x, (pad, pad, pad, pad), mode="replicate")
            top = random.randint(0, 2 * pad)
            left = random.randint(0, 2 * pad)
            x = x_pad[:, :, top : top + 224, left : left + 224]

        tech_y = TECH_TO_IDX[rec["technique"]]
        wing_y = WING_TO_IDX[rec["wing"]]
        joint_y = wing_y * len(IDX_TO_TECH) + tech_y
        bal_y = -100 if rec["lean"] == "unknown" else (0 if rec["lean"] == "neutral" else 1)

        return {
            "pixel_values_01": x,
            "tech_y": torch.tensor(tech_y, dtype=torch.long),
            "wing_y": torch.tensor(wing_y, dtype=torch.long),
            "joint_y": torch.tensor(joint_y, dtype=torch.long),
            "bal_y": torch.tensor(bal_y, dtype=torch.long),
            "video_id": rec["video_id"],
        }


class MobileViTStrokeStudent(nn.Module):
    """
    ~2.5M-param (~10 MB FP32 ONNX) Hybrid CNN+Transformer Student:
      - Spatial backbone: `apple/mobilevit-x-small` (global spatial self-attention inside every frame!)
      - Spatial layout preservation: ONNX-safe `avg_pool2d(k=4, s=3)` (`7x7 -> 2x2`) before temporal modeling
      - Temporal backbone: 1-layer Pre-LN Temporal Self-Attention over 16 frames + learned temporal attention pool
      - Zero Conv3d ops -> 100% WebGPU/WASM compatible
    """

    def __init__(self, pretrained: bool = True, d_model: int = 256, n_frames: int = 16) -> None:
        super().__init__()
        if pretrained:
            self.backbone = MobileViTModel.from_pretrained("apple/mobilevit-x-small")
        else:
            # Tiny config matching apple/mobilevit-x-small for fast offline unit tests
            cfg = MobileViTConfig(
                num_channels=3,
                image_size=224,
                patch_size=2,
                hidden_sizes=[96, 120, 144],
                neck_hidden_sizes=[16, 32, 48, 64, 80, 96, 384],
                num_attention_heads=4,
            )
            self.backbone = MobileViTModel(cfg)

        # 384 -> 64 bottleneck, then 2x2 avg_pool2d => 64 * 4 = 256-d per frame
        self.spatial_bottleneck = nn.Sequential(
            nn.Conv2d(384, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(),
        )
        self.pos_emb = nn.Parameter(torch.zeros(1, n_frames, d_model))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

        # Explicit WebGPU/ONNX-clean 1-layer Temporal Self-Attention (no nn.TransformerEncoder fastpath issues)
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj_attn = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(d_model * 2, d_model),
        )
        self.n_heads = 4
        self.head_dim = d_model // self.n_heads
        self.scale = self.head_dim ** -0.5

        self.temp_pool = nn.Linear(d_model, 1)
        self.drop = nn.Dropout(0.25)
        self.head_joint = nn.Linear(d_model, 12)
        self.head_bal = nn.Linear(d_model, 2)

        # Training-only global projection for VideoMAE feature distillation (pruned at ONNX export)
        self.proj_global = nn.Linear(d_model, 768)

    def _temporal_block(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, d)
        x = x + self.proj_attn(out)
        x = x + self.mlp(self.norm2(x))
        return x

    def _encode(self, pixel_values_01: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, c, h, w = pixel_values_01.shape
        x = pixel_values_01.reshape(b * t, c, h, w)
        fmap = self.backbone(pixel_values=x).last_hidden_state  # (B*T, 384, 7, 7)

        # Temporally-averaged 7x7 spatial tokens for TinyMIM 49x49 affinity KD
        f_7x7 = fmap.view(b, t, 384, 7, 7).mean(dim=1).flatten(2).transpose(1, 2)  # (B, 49, 384)

        xs = self.spatial_bottleneck(fmap)                        # (B*T, 64, 7, 7)
        xs_2x2 = F.avg_pool2d(xs, kernel_size=4, stride=3)        # (B*T, 64, 2, 2) -> ONNX-safe!
        seq = xs_2x2.view(b, t, 256) + self.pos_emb               # (B, 16, 256)
        seq = self._temporal_block(seq)
        w_t = torch.softmax(self.temp_pool(seq), dim=1)           # (B, 16, 1)
        pooled = (seq * w_t).sum(dim=1)                           # (B, 256)
        return pooled, f_7x7

    def forward(self, pixel_values_01: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pooled, _ = self._encode(pixel_values_01)
        h = self.drop(pooled)
        return self.head_joint(h), self.head_bal(h)

    def forward_train_kd(self, pixel_values_01: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pooled, f_7x7 = self._encode(pixel_values_01)
        h = self.drop(pooled)
        return self.head_joint(h), self.head_bal(h), self.proj_global(pooled), f_7x7


@torch.no_grad()
def evaluate_mobilevit(
    model: nn.Module, loader: DataLoader, device: torch.device, use_flip_tta: bool = False
) -> dict[str, Any]:
    model.eval()
    j_true, j_pred = [], []
    w_true, w_pred = [], []
    t_true, t_pred = [], []
    b_true, b_pred = [], []
    vids: list[str] = []

    for batch in loader:
        x = batch["pixel_values_01"].to(device, non_blocking=True)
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
        "technique_6class_macro_f1": round(float(f1_score(tt, tp, average="macro", zero_division=0)) * 100.0, 2),
        "wing_acc": round(float(accuracy_score(wt, wp)) * 100.0, 2),
        "wing_balanced_acc": round(float(balanced_accuracy_score(wt, wp)) * 100.0, 2),
        "wing_rh_videos_acc": rh_wing,
        "wing_lh_videos_acc": lh_wing,
        "balance_acc": round(float(accuracy_score(b_true, b_pred)) * 100.0, 2) if b_true else 0.0,
        "per_video_wing_acc": per_video_wing,
    }


def main() -> None:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Step 3d MobileViT-XS Hybrid Student Distillation on: {device}", flush=True)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for r in manifest:
        if r.get("player_side") == "xright":
            r["player_side"] = "right"

    train_recs = [r for r in manifest if r["official_split"] == "train" and r["video_id"] != "train/game_4"]
    val_recs = [r for r in manifest if r["video_id"] == "train/game_4"]
    test_recs = [r for r in manifest if r["official_split"] == "test"]

    j_counts = np.bincount(
        [WING_TO_IDX[r["wing"]] * 6 + TECH_TO_IDX[r["technique"]] for r in train_recs], minlength=12
    )
    j_weights = torch.tensor(1.0 / np.sqrt(np.maximum(j_counts, 1)), dtype=torch.float32, device=device)
    j_weights = j_weights / j_weights.mean()

    t0 = time.perf_counter()
    ds_train = Raw01StrokeDataset(train_recs, STRIPS_DIR, augment=True)
    ds_val = Raw01StrokeDataset(val_recs, STRIPS_DIR, augment=False)
    ds_test = Raw01StrokeDataset(test_recs, STRIPS_DIR, augment=False)
    print(f"Preloaded {len(manifest)} JPEG strips into RAM in {time.perf_counter() - t0:.1f}s", flush=True)

    train_loader = DataLoader(ds_train, batch_size=12, shuffle=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(ds_val, batch_size=12, shuffle=False, num_workers=0, pin_memory=False)
    test_loader = DataLoader(ds_test, batch_size=12, shuffle=False, num_workers=0, pin_memory=False)

    # Load cached VideoMAE Teacher V2 (no retraining!)
    teacher_ckpt = ARTIFACTS_DIR / "teacher_videomae_v2.pt"
    if not teacher_ckpt.exists():
        raise FileNotFoundError(f"Expected cached teacher checkpoint at {teacher_ckpt}")

    teacher = VideoMAETeacherV2(unfreeze_last_n=6).to(device)
    teacher.load_state_dict(torch.load(teacher_ckpt, map_location=device, weights_only=True))
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    print(f"Loaded cached VideoMAE Teacher V2 from {teacher_ckpt.name}", flush=True)

    mean_dev = IMAGENET_MEAN.to(device).unsqueeze(0)  # (1, 1, 3, 1, 1)
    std_dev = IMAGENET_STD.to(device).unsqueeze(0)

    # Train MobileViT-XS Hybrid Student with Joint-12 DKD + TinyMIM 7x7 Relation KD + Global Cosine KD
    student = MobileViTStrokeStudent(pretrained=True).to(device)
    backbone_params = list(student.backbone.parameters())
    head_params = [p for n, p in student.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW(
        [{"params": backbone_params, "lr": 3e-4}, {"params": head_params, "lr": 1e-3}],
        weight_decay=0.05,
    )
    epochs = 16
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_val_score = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        student.train()
        for batch in train_loader:
            x01 = batch["pixel_values_01"].to(device, non_blocking=True)
            x_norm = (x01 - mean_dev) / std_dev
            jy = batch["joint_y"].to(device, non_blocking=True)
            by = batch["bal_y"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    tj, tb, t_glob, t_7x7 = teacher(x_norm)

            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                sj, sb, s_glob, s_7x7 = student.forward_train_kd(x01)
                loss_hard = F.cross_entropy(sj, jy, weight=j_weights, label_smoothing=0.05)
                loss_dkd = decoupled_kd_loss(sj, tj.detach(), jy, alpha_tckd=1.0, beta_nckd=2.0, temp=3.0)
                loss_rel = spatial_token_relation_loss(s_7x7, t_7x7.detach(), tau=0.25)
                loss_cos = (1.0 - F.cosine_similarity(s_glob.float(), t_glob.detach().float(), dim=-1)).mean()

                valid_b = by != -100
                loss_b = F.cross_entropy(sb[valid_b], by[valid_b]) if valid_b.any() else torch.tensor(0.0, device=device)
                loss_b_kd = F.kl_div(
                    F.log_softmax(sb / 3.0, dim=-1),
                    F.softmax(tb.detach() / 3.0, dim=-1),
                    reduction="batchmean",
                ) * 9.0

                loss = (
                    0.45 * loss_hard
                    + 0.30 * loss_dkd
                    + 0.45 * loss_rel
                    + 0.30 * loss_cos
                    + 0.15 * (loss_b + 0.5 * loss_b_kd)
                )

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        sched.step()

        val_m = evaluate_mobilevit(student, val_loader, device)
        val_score = 0.5 * val_m["joint_12class_acc"] + 0.5 * val_m["wing_balanced_acc"]
        print(
            f"  [MobileViT-XS Ep {ep:02d}/{epochs} VAL] Joint12={val_m['joint_12class_acc']:.1f}% | "
            f"Tech6={val_m['technique_6class_acc']:.1f}% | WingBal={val_m['wing_balanced_acc']:.1f}%",
            flush=True,
        )
        if val_score > best_val_score:
            best_val_score = val_score
            best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
            torch.save(best_state, ARTIFACTS_DIR / "student_mobilevit_xs_best.pt")
        gc.collect()

    student.load_state_dict(best_state)
    student_test = evaluate_mobilevit(student, test_loader, device, use_flip_tta=False)
    student_test_tta = evaluate_mobilevit(student, test_loader, device, use_flip_tta=True)
    print(f"  >>> [MOBILEVIT-XS TEST (1-pass)]   {student_test}", flush=True)
    print(f"  >>> [MOBILEVIT-XS TEST (Flip-TTA)] {student_test_tta}", flush=True)

    # Export clean FP32 ONNX (zero Conv3d, WebGPU/WASM ready)
    student_cpu = student.to("cpu").eval()
    dummy = torch.randn(1, 16, 3, 224, 224)
    onnx_path = ARTIFACTS_DIR / "tt_stroke_mobilevit_xs_fp32.onnx"
    torch.onnx.export(
        student_cpu,
        dummy,
        str(onnx_path),
        opset_version=17,
        input_names=["pixel_values_01"],
        output_names=["logits_joint12", "logits_balance"],
        dynamic_axes={"pixel_values_01": {0: "batch"}},
        dynamo=False,
    )
    onnx.checker.check_model(str(onnx_path))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        pt_out = student_cpu(dummy)
    ort_out = sess.run(None, {"pixel_values_01": dummy.numpy()})
    max_diff = max(float(np.max(np.abs(p.numpy() - o))) for p, o in zip(pt_out, ort_out))

    # Latency benchmark (CPU)
    for _ in range(3):
        sess.run(None, {"pixel_values_01": dummy.numpy()})
    t0 = time.perf_counter()
    for _ in range(15):
        sess.run(None, {"pixel_values_01": dummy.numpy()})
    cpu_ms = ((time.perf_counter() - t0) / 15.0) * 1000.0
    onnx_mb = onnx_path.stat().st_size / (1024.0 * 1024.0)
    params_m = sum(p.numel() for p in student_cpu.parameters()) / 1e6

    summary = {
        "experiment": "Step 3d: MobileViT-XS Hybrid Spatial-Attention + 1-Layer Temporal Attention + TinyMIM + DKD",
        "student_mobilevit_params_m": round(params_m, 2),
        "student_mobilevit_onnx_mb": round(onnx_mb, 2),
        "student_mobilevit_cpu_ms": round(cpu_ms, 2),
        "onnx_max_abs_diff": max_diff,
        "student_mobilevit_test_1pass": student_test,
        "student_mobilevit_test_flip_tta": student_test_tta,
    }
    out_json = ARTIFACTS_DIR / "step3d_mobilevit_results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== STEP 3D FINAL SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
