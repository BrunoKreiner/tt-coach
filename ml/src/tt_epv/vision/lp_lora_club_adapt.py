"""
Stage 8 Club Viewpoint Adaptation: 50-Stroke LP-LoRA + 50/50 Source Replay
==========================================================================
Implements the Stage 3j literature recommendation for adapting our locked Step 3h
`VideoMAE` teacher from 90-deg side-view (`Extended OpenTTGames`) to a user's
40-deg rear-corner club tripod using ONLY 50–100 coach-confirmed strokes:

  1. Pure-PyTorch `LoRALinear` wrapper (zero non-permissive dependencies) injected
     into the top-N Transformer attention `query`/`value` projections.
  2. Stage A (Linear-Probe warmup, `lp_epochs=3`): freezes backbone, trains the
     12-class joint head (`Wing x Technique`) so random/shifted gradients never
     corrupt pretrained spatiotemporal features (Kumar et al., ICLR 2022 LP-FT).
  3. Stage B (LoRA fine-tune, `lora_epochs=8`): unfreezes rank `r=8` LoRA adapters
     + head with 50/50 `Extended OpenTTGames` source replay to prevent catastrophic
     forgetting on unseen angles.
  4. Saves a lightweight adapter checkpoint (`club_lp_lora_adapter.pt`, <2 MB) AND
     exports calibrated club teacher soft-targets (`club_teacher_soft_targets.npz`)
     so the future Phase 3 phone/laptop distilled student learns directly from your
     adapted club teacher!

Usage:
  python -m tt_epv.vision.lp_lora_club_adapt \\
      --labels-json Z:\\tischtennis\\.tmp\\club_labels_export.json \\
      --strips-dir  Z:\\tischtennis\\.tmp\\jobs\\<job_id>\\strips
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from tt_epv.vision.distill_videomae_to_mobile import (
    ARTIFACTS_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MANIFEST_PATH,
    STRIPS_DIR,
    TECH_TO_IDX,
    WING_TO_IDX,
)


class LoRALinear(nn.Module):
    """Minimal clean-room rank-r LoRA adapter wrapping any frozen `nn.Linear` layer."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = int(rank)
        self.scaling = float(alpha) / float(max(rank, 1))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (self.drop(x) @ self.lora_a.t() @ self.lora_b.t()) * self.scaling


def inject_lora_into_model(
    model: nn.Module,
    target_substrings: tuple[str, ...] = ("query", "value"),
    rank: int = 8,
    alpha: float = 16.0,
    last_n_blocks: int = 4,
) -> list[str]:
    """
    Freezes all parameters in `model` and replaces matching `nn.Linear` modules inside
    the top `last_n_blocks` transformer layers (or all matching layers if flat) with `LoRALinear`.
    Returns the list of replaced module names.
    """
    for p in model.parameters():
        p.requires_grad = False

    candidates: list[tuple[nn.Module, str, str, nn.Linear]] = []
    for full_name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        if not any(sub in full_name.lower() for sub in target_substrings):
            continue
        parent_name, _, attr = full_name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        candidates.append((parent, attr, full_name, mod))

    # Keep only the final `last_n_blocks * len(target_substrings)` projections when deep
    keep_count = max(len(target_substrings), last_n_blocks * len(target_substrings))
    selected = candidates[-keep_count:] if len(candidates) > keep_count else candidates

    replaced: list[str] = []
    for parent, attr, full_name, lin in selected:
        setattr(parent, attr, LoRALinear(lin, rank=rank, alpha=alpha))
        replaced.append(full_name)
    return replaced


def set_lora_trainable(model: nn.Module, lora_enabled: bool, head_substrings: tuple[str, ...] = ("head", "classifier")) -> int:
    """Toggles Stage A (head-only linear probe) vs. Stage B (LoRA + head) trainability."""
    n_train = 0
    for name, p in model.named_parameters():
        is_lora = "lora_a" in name or "lora_b" in name
        is_head = any(h in name.lower() for h in head_substrings)
        p.requires_grad = bool(is_head or (lora_enabled and is_lora))
        if p.requires_grad:
            n_train += p.numel()
    return n_train


class ClubReplayDataset(Dataset):
    """Combines coach-confirmed club strips with 50/50 Extended OpenTTGames source replay."""

    def __init__(self, samples: list[dict[str, Any]], augment: bool = True) -> None:
        self.samples = samples
        self.augment = augment
        self.mean = IMAGENET_MEAN.detach().clone().view(1, 3, 1, 1)
        self.std = IMAGENET_STD.detach().clone().view(1, 3, 1, 1)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.samples[idx]
        with Image.open(rec["strip_path"]) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        frames = arr.reshape(224, 16, 224, 3).transpose(1, 0, 2, 3)
        x = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
        if self.augment and torch.rand(1).item() < 0.5:
            x = torch.flip(x, dims=[3])
        x = (x - self.mean) / self.std
        joint_y = WING_TO_IDX[rec["wing"]] * 6 + TECH_TO_IDX[rec["technique"]]
        return {"pixel_values": x, "joint_y": torch.tensor(joint_y, dtype=torch.long), "clip_id": rec["clip_id"]}


def run_lp_lora_adaptation(
    labels_json: Path,
    strips_dir: Path,
    out_adapter_path: Path,
    min_club_strokes: int = 50,
    rank: int = 8,
    lp_epochs: int = 3,
    lora_epochs: int = 8,
    replay_ratio: float = 1.0,
) -> dict[str, Any]:
    """Runs Stage A LP warmup + Stage B rank-r LoRA + 50/50 source replay on RTX 3090."""
    from tt_epv.vision.step3c_spatial_dkd_ablation import VideoMAETeacherV2

    raw = json.loads(labels_json.read_text(encoding="utf-8"))
    records = raw.get("records", raw if isinstance(raw, list) else [])

    club_samples: list[dict[str, Any]] = []
    for r in records:
        cid = str(r["clip_id"])
        sp = strips_dir / f"{cid}.jpg"
        if sp.exists() and r.get("confirmed_wing") in WING_TO_IDX and r.get("confirmed_technique") in TECH_TO_IDX:
            club_samples.append(
                {
                    "clip_id": cid,
                    "strip_path": sp,
                    "wing": r["confirmed_wing"],
                    "technique": r["confirmed_technique"],
                    "source": "club",
                }
            )

    if len(club_samples) < min_club_strokes:
        raise ValueError(
            f"Need at least {min_club_strokes} matched club strips for LP-LoRA (found {len(club_samples)})."
        )

    # 50/50 Source Replay from Extended OpenTTGames train split (prevents catastrophic forgetting)
    replay_samples: list[dict[str, Any]] = []
    if MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        tr_open = [r for r in manifest if r["official_split"] == "train" and r["video_id"] != "train/game_4"]
        n_rep = min(len(tr_open), int(round(len(club_samples) * replay_ratio)))
        rng = np.random.default_rng(42)
        for idx in rng.choice(len(tr_open), size=n_rep, replace=False):
            rec = tr_open[int(idx)]
            sp = STRIPS_DIR / rec["strip_rel_path"]
            if sp.exists():
                replay_samples.append(
                    {
                        "clip_id": f"open_{idx}",
                        "strip_path": sp,
                        "wing": rec["wing"],
                        "technique": rec["technique"],
                        "source": "opentt_replay",
                    }
                )

    combined = club_samples + replay_samples
    ds = ClubReplayDataset(combined, augment=True)
    loader = DataLoader(ds, batch_size=8, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VideoMAETeacherV2(unfreeze_last_n=0).to(device)
    base_ckpt = ARTIFACTS_DIR / "teacher_videomae_player_zoom.pt"
    if base_ckpt.exists():
        model.load_state_dict(torch.load(base_ckpt, map_location=device, weights_only=True))

    replaced = inject_lora_into_model(model, rank=rank, alpha=float(rank * 2), last_n_blocks=4)
    model.to(device)

    # Stage A: Linear Probe head warmup
    n_lp = set_lora_trainable(model, lora_enabled=False)
    opt_lp = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-4, weight_decay=0.01)
    for _ in range(lp_epochs):
        model.train()
        for b in loader:
            opt_lp.zero_grad(set_to_none=True)
            lj, _, _, _ = model(b["pixel_values"].to(device))
            loss = F.cross_entropy(lj, b["joint_y"].to(device), label_smoothing=0.05)
            loss.backward()
            opt_lp.step()

    # Stage B: LoRA + head fine-tuning
    n_lora = set_lora_trainable(model, lora_enabled=True)
    opt_lora = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.02)
    last_loss = 0.0
    for _ in range(lora_epochs):
        model.train()
        for b in loader:
            opt_lora.zero_grad(set_to_none=True)
            lj, _, _, _ = model(b["pixel_values"].to(device))
            loss = F.cross_entropy(lj, b["joint_y"].to(device), label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_lora.step()
            last_loss = float(loss.item())

    # Save compact LoRA + head adapter state dict only (<2 MB!)
    adapter_state = {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if ("lora_a" in k or "lora_b" in k or "head" in k.lower())
    }
    out_adapter_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"rank": rank, "replaced_layers": replaced, "state_dict": adapter_state}, out_adapter_path)

    # Export teacher soft-targets on club clips for future Phase 3 Phone/Laptop Student Distillation
    model.eval()
    club_ds_eval = ClubReplayDataset(club_samples, augment=False)
    club_logits: list[np.ndarray] = []
    club_ids: list[str] = []
    with torch.no_grad():
        for b in DataLoader(club_ds_eval, batch_size=8, shuffle=False):
            lj, _, _, _ = model(b["pixel_values"].to(device))
            club_logits.append(lj.cpu().numpy())
            club_ids.extend(b["clip_id"])
    soft_path = out_adapter_path.with_name("club_teacher_soft_targets.npz")
    np.savez_compressed(soft_path, clip_ids=np.array(club_ids), joint12_logits=np.concatenate(club_logits, axis=0))

    return {
        "n_club_strokes": len(club_samples),
        "n_replay_strokes": len(replay_samples),
        "lora_rank": rank,
        "replaced_layers": len(replaced),
        "trainable_params_lp": n_lp,
        "trainable_params_lora": n_lora,
        "final_loss": round(last_loss, 4),
        "adapter_path": str(out_adapter_path),
        "soft_targets_path": str(soft_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="50-Stroke Club LP-LoRA + Source Replay Adaptation")
    ap.add_argument("--labels-json", type=Path, required=True)
    ap.add_argument("--strips-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ARTIFACTS_DIR / "club_lp_lora_adapter.pt")
    ap.add_argument("--min-strokes", type=int, default=50)
    ap.add_argument("--rank", type=int, default=8)
    args = ap.parse_args()
    res = run_lp_lora_adaptation(args.labels_json, args.strips_dir, args.out, min_club_strokes=args.min_strokes, rank=args.rank)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
