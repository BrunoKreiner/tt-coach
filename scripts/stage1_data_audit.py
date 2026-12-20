"""
Stage 1 Empirical Data Audit Script (Zero-Assumption Dataset Inspection)
========================================================================
Inspects the actual bytes, schemas, sequence integrity, and missingness of:
  1. Extended OpenTTGames (moamal01/table_tennis_data, arXiv:2512.19327, CC BY-NC-SA 4.0)
  2. TT4D Sample Pickles (Rahmanian, Kienzle, Gossard et al., ACM MM 2026, CC BY-NC-SA 4.0)
  3. TTST Spin & Trajectory Benchmark (Kienzle et al., CVPRW 2025 / WACV 2026)

Goal: Verify what real empirical signals exist (and where data is noisy, small,
or incomplete) BEFORE locking ADR-001 and our Stage 2 modeling design.
"""

from __future__ import annotations

import io
import json
import pickle
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw_samples"
REPORT_PATH = RAW_DIR / "stage1_audit_summary.json"

EXT_OPENTT_BASE = "https://raw.githubusercontent.com/moamal01/table_tennis_data/main/data/raw"
TTST_URL = "https://mediastore.rz.uni-augsburg.de/get/jprwueaZYd/"

STROKE_KEYWORDS = ("serve", "loop", "block", "push", "flick", "lob", "chop", "smash")
ENDING_SUFFIXES = (
    "net",
    "out",
    "winner",
    "not_hitting_ball",
    "double_bounce",
    "miss_on_own_side",
)


class SafeStubObj:
    """Stub container allowing us to inspect TT4D pickle attributes without installing Detectron2/SMPL."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._init_args = args
        self._init_kwargs = kwargs


class StubUnpickler(pickle.Unpickler):
    """Redirects custom repo classes (ttg.*, rtt_utils.*) to SafeStubObj while keeping numpy/builtins intact."""

    def find_class(self, module: str, name: str) -> Any:
        if module.startswith(("ttg", "rtt_utils", "game_dynamics")):
            return type(f"{module}.{name}", (SafeStubObj,), {})
        return super().find_class(module, name)


def fetch_json_cached(url: str, cache_path: Path) -> dict[str, Any]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if not cache_path.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "tt-stage1-audit"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            cache_path.write_bytes(resp.read())
    return json.loads(cache_path.read_text(encoding="utf-8"))


def audit_extended_openttgames() -> dict[str, Any]:
    splits = [("train", f"game_{i}", f"train_{i}") for i in range(1, 6)] + [
        ("test", f"test_{i}", f"test_{i}") for i in range(1, 8)
    ]

    technique_counts: Counter[str] = Counter()
    lean_counts: Counter[str] = Counter()
    feet_counts: Counter[str] = Counter()
    ending_counts: Counter[str] = Counter()

    all_rallies: list[dict[str, Any]] = []
    per_video: list[dict[str, Any]] = []

    for split, game_name, ball_name in splits:
        g_url = f"{EXT_OPENTT_BASE}/game_data/{split}/{game_name}.json"
        b_url = f"{EXT_OPENTT_BASE}/ball_data/{split}/{ball_name}.json"
        game_data = fetch_json_cached(g_url, RAW_DIR / "ext_opentt" / split / f"{game_name}.json")
        ball_data = fetch_json_cached(b_url, RAW_DIR / "ext_opentt" / split / f"{ball_name}.json")

        # Sort events chronologically by integer frame number!
        # (Important catch: raw JSON keys in test_2.json are NOT sorted chronologically!)
        events = sorted(((int(k), str(v).strip()) for k, v in game_data.items()), key=lambda x: x[0])
        ball_frames = {int(k): v for k, v in ball_data.items()}

        current_strokes: list[tuple[int, str]] = []
        video_rallies = 0
        strokes_with_ball_xy_nearby = 0
        total_strokes_in_video = 0

        for frame_idx, label in events:
            parts = label.split()
            head = parts[0]

            is_ending = any(
                head == f"left_{suf}" or head == f"right_{suf}" for suf in ENDING_SUFFIXES
            )
            is_stroke = ("_forehand_" in head or "_backhand_" in head) and any(
                head.endswith(f"_{kw}") for kw in STROKE_KEYWORDS
            )

            if is_stroke:
                total_strokes_in_video += 1
                technique_counts[head] += 1
                lean_counts[parts[1] if len(parts) > 1 else "missing"] += 1
                feet_counts[parts[2] if len(parts) > 2 else "missing"] += 1

                # Check if 2D ball coordinates exist within +/- 5 frames (at 120fps = +/- 41ms)
                if any((frame_idx + df) in ball_frames for df in range(-5, 6)):
                    strokes_with_ball_xy_nearby += 1

                # If a new serve appears before an ending was logged, flush previous incomplete rally
                if head.endswith("_serve") and current_strokes:
                    all_rallies.append(
                        {
                            "video": f"{split}/{game_name}",
                            "strokes": current_strokes,
                            "ending": None,
                            "starts_with_serve": current_strokes[0][1].split()[0].endswith("_serve"),
                        }
                    )
                    current_strokes = []
                current_strokes.append((frame_idx, label))

            elif is_ending:
                ending_counts[head] += 1
                video_rallies += 1
                all_rallies.append(
                    {
                        "video": f"{split}/{game_name}",
                        "strokes": current_strokes,
                        "ending": (frame_idx, head),
                        "starts_with_serve": bool(current_strokes)
                        and current_strokes[0][1].split()[0].endswith("_serve"),
                    }
                )
                current_strokes = []

        if current_strokes:
            all_rallies.append(
                {
                    "video": f"{split}/{game_name}",
                    "strokes": current_strokes,
                    "ending": None,
                    "starts_with_serve": current_strokes[0][1].split()[0].endswith("_serve"),
                }
            )

        per_video.append(
            {
                "video": f"{split}/{game_name}",
                "strokes": total_strokes_in_video,
                "endings": video_rallies,
                "ball_xy_frames": len(ball_frames),
                "stroke_ball_xy_coverage_pm5f": round(
                    strokes_with_ball_xy_nearby / max(1, total_strokes_in_video), 4
                ),
            }
        )

    complete_rallies = [r for r in all_rallies if r["ending"] is not None and r["starts_with_serve"]]
    complete_3plus_ball = [r for r in complete_rallies if len(r["strokes"]) >= 3]
    ending_without_serve = [r for r in all_rallies if r["ending"] is not None and not r["starts_with_serve"]]
    serve_without_ending = [r for r in all_rallies if r["ending"] is None and len(r["strokes"]) > 0]

    return {
        "total_videos": len(splits),
        "total_strokes": sum(v["strokes"] for v in per_video),
        "total_logged_endings": sum(v["endings"] for v in per_video),
        "reconstructed_rallies_total_segments": len(all_rallies),
        "clean_rallies_with_serve_and_ending": len(complete_rallies),
        "clean_rallies_reaching_3rd_ball_or_more": len(complete_3plus_ball),
        "rallies_with_ending_but_missing_serve": len(ending_without_serve),
        "segments_with_strokes_but_missing_ending": len(serve_without_ending),
        "rally_length_distribution_clean": dict(
            sorted(Counter(len(r["strokes"]) for r in complete_rallies).items())
        ),
        "top_15_strokes": dict(technique_counts.most_common(15)),
        "lean_distribution": dict(lean_counts),
        "feet_distribution": dict(feet_counts),
        "ending_distribution": dict(ending_counts.most_common()),
        "per_video": per_video,
    }


def summarize_value(val: Any) -> Any:
    import numpy as np

    if isinstance(val, np.ndarray):
        finite_ratio = float(np.isfinite(val).mean()) if val.size > 0 and np.issubdtype(val.dtype, np.number) else None
        return {
            "type": "ndarray",
            "shape": list(val.shape),
            "dtype": str(val.dtype),
            "finite_ratio": round(finite_ratio, 4) if finite_ratio is not None else None,
        }
    if isinstance(val, (list, tuple)):
        return {
            "type": type(val).__name__,
            "len": len(val),
            "elem0": summarize_value(val[0]) if len(val) > 0 else None,
        }
    if isinstance(val, dict):
        return {"type": "dict", "keys": list(val.keys())[:15], "len": len(val)}
    if isinstance(val, (int, float, str, bool)) or val is None:
        return val
    return {"type": type(val).__name__, "attrs": list(getattr(val, "__dict__", {}).keys())[:20]}


def audit_tt4d_small() -> dict[str, Any]:
    import numpy as np

    zip_path = RAW_DIR / "tt4d_pickles_small.zip"
    if not zip_path.exists():
        return {"status": "missing_zip"}

    clips_summary: list[dict[str, Any]] = []
    per_clip_physics: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [n for n in zf.namelist() if n.endswith(".pkl")]
        for name in names:
            raw_bytes = zf.read(name)
            obj = StubUnpickler(io.BytesIO(raw_bytes)).load()
            d = getattr(obj, "__dict__", {})
            b3 = d.get("ball_3d")
            sp = d.get("spin_3d")
            per_clip_physics.append(
                {
                    "clip_name": d.get("clip_name"),
                    "label": d.get("label"),
                    "T": int(len(b3)) if b3 is not None else 0,
                    "fps": round(float(d.get("fps", 0.0)), 2),
                    "hit_indices": [int(x) for x in d.get("hit_indices", [])] if d.get("hit_indices") is not None else None,
                    "segments": [[int(a), int(b)] for a, b in d.get("segments", [])] if d.get("segments") is not None else None,
                    "handedness": d.get("handedness"),
                    "ball_3d_min_xyz_m": [round(float(v), 3) for v in b3.min(axis=0)] if b3 is not None else None,
                    "ball_3d_max_xyz_m": [round(float(v), 3) for v in b3.max(axis=0)] if b3 is not None else None,
                    "spin_3d_max_rad_s": round(float(np.linalg.norm(sp, axis=1).max()), 2) if sp is not None else None,
                    "spin_3d_rps_max": round(float(np.linalg.norm(sp, axis=1).max() / (2 * np.pi)), 2) if sp is not None else None,
                }
            )
            clip_info = {
                "file": Path(name).name,
                "size_kb": round(len(raw_bytes) / 1024, 1),
                "attributes": {k: summarize_value(v) for k, v in d.items()},
            }
            clips_summary.append(clip_info)

    return {
        "zip_size_mb": round(zip_path.stat().st_size / (1024 * 1024), 2),
        "num_pkl_files": len(clips_summary),
        "per_clip_physics": per_clip_physics,
        "sample_clip_0_schema": clips_summary[0] if clips_summary else None,
    }


def audit_ttst() -> dict[str, Any]:
    import numpy as np

    zip_path = RAW_DIR / "ttst_augsburg.zip"
    if not zip_path.exists():
        req = urllib.request.Request(TTST_URL, headers={"User-Agent": "tt-stage1-audit"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            zip_path.write_bytes(resp.read())

    with zipfile.ZipFile(zip_path, "r") as zf:
        namelist = zf.namelist()
        trajs = sorted(
            {
                p.split("/")[1]
                for p in namelist
                if len(p.split("/")) > 2 and p.split("/")[1].startswith("trajectory_")
            }
        )
        spin_classes: Counter[str] = Counter()
        sample_traj0: dict[str, Any] = {}
        for t in trajs:
            sc = np.load(io.BytesIO(zf.read(f"ttst/{t}/spin_class.npy")), allow_pickle=True)
            spin_classes[str(sc.item() if sc.ndim == 0 else sc.tolist())] += 1
        if trajs:
            for k in ("r_img.npy", "times.npy", "Mint.npy", "Mext.npy", "hits.npy", "spin_class.npy"):
                arr = np.load(io.BytesIO(zf.read(f"ttst/{trajs[0]}/{k}")), allow_pickle=True)
                sample_traj0[k] = {
                    "shape": list(arr.shape),
                    "dtype": str(arr.dtype),
                    "preview": arr[:3].tolist() if arr.ndim > 0 else arr.item(),
                }

    return {
        "zip_size_kb": round(zip_path.stat().st_size / 1024, 1),
        "num_trajectories": len(trajs),
        "spin_class_distribution": dict(spin_classes),
        "sample_trajectory_0000": sample_traj0,
    }


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "extended_openttgames": audit_extended_openttgames(),
        "tt4d_small_sample": audit_tt4d_small(),
        "ttst_augsburg": audit_ttst(),
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote audit report to {REPORT_PATH}")
    print(json.dumps(report["extended_openttgames"], indent=2)[:2500])
    print("\n--- TT4D sample summary ---")
    print(json.dumps(report["tt4d_small_sample"], indent=2)[:2500])
    print("\n--- TTST sample summary ---")
    print(json.dumps(report["ttst_augsburg"], indent=2)[:1500])


if __name__ == "__main__":
    main()
