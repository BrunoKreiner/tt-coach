# ADR-001: Empirical Dataset Selection, License Boundaries, and Research Question Framing

* **Status:** Proposed (Awaiting Human Review & Decision at Gate 1)
* **Date:** 2026-12-10
* **Author:** Bruno Baptista Kreiner
* **Verification Script:** `scripts/stage1_data_audit.py` (`data/raw_samples/stage1_audit_summary.json`)

---

## 1. Context & Problem Statement

Before building statistical/ML models or application pipelines for table tennis tactical analysis, we audited public datasets and repositories directly at the byte/file level rather than trusting paper abstracts. Our goal is to support:
1. A rigorous, reproducible empirical study comparing classical Chinese **Three-Phase / Logistic Regression** methods (Wu 1989; Xu & Zhu 2026) against sequential **Expected Point Value ($\text{EPV}$)** models incorporating spatial/3D physics and player posture.
2. A practical, **CHF 0/month** coaching & analytics system bridging courtside match tagging (`Points Won vs. Unforced Error` + qualitative notes) with [varia-chi.vercel.app/training-log](https://varia-chi.vercel.app/training-log).

---

## 2. Verified Empirical Dataset & Repository Audit (Ground Truth)

| Dataset / Repo | Venue & Year | Verified Access & Exact Scale | Verified Schema / Modalities | Verified License | Critical Traps Caught During Byte Audit |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Extended OpenTTGames** (`moamal01/table_tennis_data`) | `arXiv:2512.19327` (Dec 2025) | **Public on GitHub** (`~1.5 MB` JSONs; base 120 fps HD videos from `OpenTTGames`). **12 videos, 1,457 strokes, 281 endings -> 275 clean rallies (`216` reaching 3rd ball+)** | Frame-indexed `technique` (`serve, push, flick, loop, block, lob, chop, smash` x `FH/BH`), `lean`, `feet`, `ending` (`winner, net, out, ...`), + 120 fps 2D ball `(x, y)` (**96.5–100% coverage** within $\pm 5$ frames of contact). | `CC BY-NC-SA 4.0` | 1) Raw JSON keys are **not sorted chronologically** (`test_2.json` appends endings at EOF).<br/>2) Label typo (`"back_heavyn": 1`).<br/>3) $N=275$ rallies is too small to train deep sequence models alone without severe overfitting. |
| **TT4D** (`Nimsi123/tt4d`) | **ACM Multimedia 2026** (Berkeley, Augsburg, Tübingen) | **Public HTTP + HTTP 206 Range Support** at Berkeley EECS (`56.83 GB` full zip = **223,349 entries**; `31.04 MB` ZIP64 Central Directory streamable via `Range`; `5.13 MB` 10-clip sample verified locally). | Per-rally `.pkl`: `ball_3d` `(T,3)` meters (`z_min ~ 0.77m` on `0.76m` table), `spin_3d` `(T,3)` rad/s, `_processed_skeletons` `2 x (T,21,3)` 3D joints, `hit_indices`, `segments`, `initial_ball_states`, camera calibration, and filename scoreboard tag `<yt_id>_<f0>_<f1>_<sA>_<sB>_<pA>_<pB>`. | Dataset & repo: `CC BY-NC-SA 4.0`; vendored `ball_uplifting`: **`GPL-3.0`** | 1) **No explicit stroke-class string** (`push` vs `loop`) or explicit `winner` field inside a standalone clip.<br/>2) Clips end at the last valid hit-to-hit exchange (`hit_indices[-1]`), so **rally winner must be derived by diffing consecutive scoreboard tags** (`+1` point) within the same `<yt_id>` match!<br/>3) `spin_3d` magnitudes on 25–50 fps broadcast clips show heavy regularization shrinkage (`~6–15 rev/s` vs true `80+ rev/s` heavy loops)—treat as **relative topspin/backspin proxy**, not absolute laboratory RPM. |
| **Uplifting Table Tennis & TTST** (`KieDani/UpliftingTableTennis`) | **WACV 2026 / CVPRW 2025** (Univ. Augsburg) | **Public `torch.hub` weights** + `TTST` zip (`105.3 KB`, **50 trajectories** verified: **28 topspin, 22 backspin**) + `TTHQ` 2D annotations zip (`uni-augsburg.de`). | 2D image tracks `r_img (T,2)`, `times (T,)`, `Mint (3,4)`, `Mext (4,4)`, `hits`, binary `spin_class` (`1=topspin, 2=backspin`). RoPE Uplifter is ~1.6M params; front-end `Segformer++` requires 1080p GPU. | **`GPL-3.0`** | Viral `GPL-3.0` license prohibits copying source files into an MIT/Apache production codebase. Clean-room re-implementation from published paper equations or isolated offline benchmarking is required. |
| **T3Set** (`jima-cs/t3set`) | **KDD 2025** (Dataset & Benchmark Track) | **Public on Zenodo** (`doi:10.5281/zenodo.15516144`, ~26.6 GB multi-part zip). **32 amateur players, 380 multi-ball rounds, 8,655 strokes, 8,395 coach suggestions**. | 1080p@60fps 2-camera video, 100 Hz 9-axis racket IMU, 7 techniques, structured coaching feedback taxonomy. | `CC BY-NC-SA 4.0` | Multi-ball **training drills only**—contains zero competitive match rallies, zero serve/receive/3rd-ball tactical sequences, and zero point outcomes. Useful *only* as reference for coaching-feedback taxonomy. |
| **Xu & Zhu (2026)** (Target Paper Baseline) | *J. Strength Cond. Sci.* (2026) | Published summary tables & 31 binary combinations (**8 matches, 755 valid rallies**, Wang Chuqin vs. Hugo Calderano, 2016–2025). | Binary indicators: `Backspin`, `No-spin`, `Long serve`, `2nd-ball attack`, `3rd-ball attack` -> `Receiver scores`. | Published paper statistics | Raw rally-by-rally CSV is not published (only Table 1, Table 4 ORs/CIs, Fig 1 binary matrix, Fig 2–3 counts); excludes service errors and direct 2nd-ball points (selection bias). |

---

## 3. Architectural & Scientific Implications

1. **Why Combining `TT4D` (Selective HTTP-Range Subset) + `Extended OpenTTGames` Solves Both Scale and Semantics:**
   * Using **HTTP `206 Range` requests** against `TT4D`'s `31.04 MB` ZIP64 Central Directory, we can index all **223,349 clips** in seconds without downloading `56.8 GB`, filter strictly for **singles matches with clean consecutive `+1` scoreboard transitions** (yielding ground-truth rally winners + exact score pressure state!), and stream a reproducible **2,000–5,000 rally benchmark (`~1–2 GB`)** containing 3D trajectories, bounce placement, net clearance, speed, spin proxy, and 3D 21-joint player skeletons.
   * Simultaneously, **`Extended OpenTTGames` ($N=275$ clean rallies, $1,457$ strokes)** gives us human-labeled **stroke classes (`serve/push/flick/loop/block/...` x `FH/BH`), body lean/foot stance, and exact Winner vs. Unforced/Forced Error (`net/out/winner/...`)**—letting us validate tactical error taxonomies and train/calibrate lightweight kinematics-to-stroke mappings!
2. **Clean-Room Licensing Strategy:**
   * Our repository code (`ml/`, `services/api/`, `apps/web/`, `infra/`) is authored from scratch under **MIT License**.
   * External `CC BY-NC-SA 4.0` datasets (`TT4D`, `Extended OpenTTGames`) are never bundled as proprietary commercial data; reproducible scripts fetch them from their official academic hosts with full citation, and `GPL-3.0` repos (`KieDani/UpliftingTableTennis`) are never imported or vendored.
3. **Honest Hypothesis Testing in Stage 2 (No Forced Deep Learning):**
   * On tabular/sequential rally states ($N \in [275, 5000]$), **Hierarchical Bayesian Mixed Models** and **Gradient Boosted Decision Trees (`CatBoost` / `LightGBM`)** must be tested head-to-head against a **Sequence `EPV` Transformer**. Whichever achieves better **match-grouped cross-validated Brier Score, ECE, and ROC-AUC** wins on merit.

---

## 4. Candidate Research Framing Options for Decision Gate 1

* **Option 1A (Recommended — Dual-Dataset Physics & Sequence EPV Benchmark):**
  * *Primary Large-Scale Benchmark (`TT4D-Tactics`, ~3,000 singles rallies streamed via HTTP Range):* Link consecutive scoreboard transitions to 3D shot physics (landing depth/angle, net clearance, speed, spin proxy, player 3D court distance) to model **stroke-by-stroke Expected Point Value ($\text{EPV}_k$ and $\Delta\text{EPV}_k$)** across 1st, 2nd, 3rd, 4th, and 5+ balls.
  * *Secondary Fine-Grained Coaching Benchmark (`Extended OpenTTGames`, 275 rallies):* Evaluate classical Wu 3-Phase & Xu-Zhu (2026) 31-combination logistic regression vs. regularized/Bayesian & spatial models on human-labeled techniques (`push/flick/loop/block`) and **Winner vs. Unforced Error (`net/out`)** outcomes.
* **Option 1B (Kinematics-Guided Stroke Attribution on `TT4D` + EPV):**
  * Train a lightweight 3D-pose + 3D-ball stroke family classifier (`Serve / Control-Push / Flick / Loop-Drive / Block-Counter`) using `Extended OpenTTGames` + biomechanical kinematics rules so `TT4D` rallies also receive interpretable stroke-family tags alongside 3D physics.
* **Option 1C (Small-Data Statistical Critique Only — `Extended OpenTTGames` + Reconstructed `Xu & Zhu 2026`):**
  * Skip `TT4D` HTTP-Range streaming initially; focus Stage 2 purely on `Extended OpenTTGames` (275 rallies) + simulation/reconstruction of Xu & Zhu (2026) to study small-sample shrinkage and 2D ball kinetics before adding 3D trajectories.

---

## 5. Human Decision & Rationale

* **Selected Option:** **Option 1A — Dual-Dataset Physics & Sequence EPV Benchmark** (`TT4D-Tactics` selective HTTP-Range singles subset + `Extended OpenTTGames` 275-rally human-annotated stroke/error benchmark), preserving Option 1B (kinematics-to-stroke bridge) as a modular Stage 2/3 extension.
* **Key Insights from Stage 1 Empirical Audit:**
  * Byte-level inspection caught unsorted JSON frame keys and label typos in `Extended OpenTTGames`, `GPL-3.0` licensing on `UpliftingTableTennis` (`ball_uplifting`), broadcast spin magnitude shrinkage (`~6–15 rev/s`) in `TT4D`, and the absence of an explicit `winner` field inside standalone `TT4D` clips (requiring consecutive scoreboard-transition diffing).
* **Why This Choice Makes Sense (Bruno's Notes — Edit/Expand Anytime):**
  * Combining a selectively streamed `TT4D` singles benchmark (3D ball physics, spin proxy, 3D player skeletons, scoreboard pressure) with `Extended OpenTTGames` (exact human stroke labels and Winner vs. Unforced Error endings) avoids synthetic-data circularity while keeping our codebase 100% clean-room MIT.
