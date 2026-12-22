# Research & Engineering Lab Notebook

> **Purpose:** Chronological, human-owned engineering log recording empirical checks, negative findings, data bugs, and mathematical decisions. No marketing fluff.

---

## Entry 001 — Stage 1 Ground-Truth Dataset & Byte Audit (2026-12-10)

### What We Checked (Script: `scripts/stage1_data_audit.py`)
Instead of relying on paper abstracts, we inspected the actual files and binary headers of four recent table tennis datasets/repositories:

1. **`Extended OpenTTGames` (`moamal01/table_tennis_data`, `arXiv:2512.19327`, CC BY-NC-SA 4.0):**
   * Parsed all 12 videos (`train/game_1..5`, `test/test_1..7`).
   * **Exact counts:** `1,457` stroke events, `281` logged rally endings, reconstructing into **`275` clean rallies** that have both an explicit `_serve` start and a terminal outcome (`216` reach the 3rd ball or later: `7` len-1, `52` len-2, `65` len-3, `48` len-4, `103` len-5+).
   * **2D ball tracking join:** `96.5%–100%` of labeled strokes have 120 fps `(x, y)` ball coordinates within $\pm 5$ frames ($\pm 41\text{ ms}$).
   * **Upstream bugs caught:**
     * JSON frame keys are *not* sorted chronologically in several files (e.g., `test_2.json` places frame `"1134"` after `"3551"`). Sorting by `int(frame_key)` is mandatory before sequence reconstruction.
     * Found a label typo: `"back_heavyn"` (count = 1) instead of `"back_heavy"`.

2. **`TT4D` (`Nimsi123/tt4d`, ACM Multimedia 2026, CC BY-NC-SA 4.0):**
   * Verified `tt4d_pickles_small.zip` (`5.13 MB`, 10 `.pkl` clips) locally via a zero-dependency `StubUnpickler` (avoiding heavy `Detectron2`/`SMPL` installs) and probed the full `56.83 GB` archive (`https://people.eecs.berkeley.edu/~nimsi/tt4d/tt4d_pickles.zip`) via HTTP `Range` requests.
   * **Exact full-archive scale:** Reading the ZIP64 End-of-Central-Directory record at byte offset `56,797,808,119` confirmed **`223,349` entries** with a **`31.04 MB` Central Directory**—meaning we can index all 223k filenames and stream chosen singles matches via HTTP `206 Partial Content` without downloading 57 GB!
   * **Verified tensor layout per clip:** `ball_3d (T, 3)` in meters (`z_min ~ 0.77 m`, matching the `0.76 m` table plane), `spin_3d (T, 3)` in rad/s, `_processed_skeletons` (`2 x [T, 21, 3]` 3D joints), `hit_indices`, `segments`, `initial_ball_states`, and camera extrinsics/intrinsics (`finite_ratio = 1.0` on core arrays).
   * **Three crucial domain findings:**
     1. *Clip truncation & outcome derivation:* `TT4D` trims clips to valid hit-to-hit exchanges (`hit_indices[0]` to `hit_indices[-1]`), omitting the final out/net miss flight. Therefore, **point winner is not inside a single pickle**—it must be derived by sorting clips within the same `<youtube_id>` by `<start_frame>` and diffing the OCR scoreboard suffix `_<setsA>_<setsB>_<ptsA>_<ptsB>`.
     2. *Spin magnitude shrinkage:* Observed max `||spin_3d||` in 25–50 fps broadcast sample clips was `39.1–54.9 rad/s` (`6.2–8.7 rev/s`), far below laboratory heavy-topspin values (`80–150 rev/s`). Monocular ODE spin estimation shrinks heavily under broadcast frame rates—so `spin_3d` must be treated as a **signed directional/relative spin feature**, never over-claimed as ground-truth RPM.
     3. *License isolation:* `TT4D` vendors `src/ball_uplifting` under **`GPL-3.0`** (from `KieDani/UpliftingTableTennis`). We must never copy or import GPL code into our MIT codebase.

3. **`TTST` (`KieDani`, CVPRW 2025 / WACV 2026):**
   * Inspected `ttst_augsburg.zip` (`105.3 KB`): **50 real broadcast trajectories** (`28` class-1 topspin, `22` class-2 backspin) with calibrated camera matrices (`Mint`, `Mext`) and 2D tracks (`r_img`, `times`). Great unit-test benchmark for clean-room 2D-to-3D+spin uplifting.

4. **`T3Set` (`jima-cs/t3set`, KDD 2025 Dataset & Benchmark Track, Zenodo `15516144`):**
   * `8,655` strokes and `8,395` coach suggestions across 32 amateurs—**multi-ball drills only** (no match rallies or scores). Useful as an academic reference for structured coaching-suggestion taxonomies in Stage 4.


---

## Entry 002 — Stage 2 Gate A Pre-Modeling Audit: Two Critical `TT4D` Corrections & Service-Parity Trick (2026-12-10)

Before designing any Stage 2 model, we audited `TT4D`'s full `31.04 MB` ZIP64 Central Directory (`223,318` `.pkl` clips across `3,284` unique YouTube matches) and read `src/ball_uplifting/uplifting_multisequence/main.py` and `src/rally_clipper/first_clipper.py`. Three essential findings emerged:

1. **Correction to Entry 001 on `spin_3d` Units (`Hz`, NOT `rad/s`):**
   * Line 127 of `uplifting_multisequence/main.py` explicitly executes:
     `pred_rotation_local = pred_rotation_local / (2 * np.pi)  # rad/s to Hz`
     after transforming spin into a **local trajectory coordinate system** (`transform_rotationaxes`).
   * Therefore, the sample norms `39.1` and `54.9` we observed in Entry 001 are **`39.1 Hz` (`2,346 RPM`) and `54.9 Hz` (`3,294 RPM`)**—physically realistic topspin rates, not `6–8 Hz`! Checking source code saved us from misinterpreting the units by a factor of $2\pi$.

2. **Exact Filename Scoreboard Schema (`<setsA>_<ptsA>_<setsB>_<ptsB>`):**
   * Checking empirical quantiles across all `223,318` filenames proved the 4 trailing integers are:
     * `Col 0` (`setsA`): median `1`, p99 `2`
     * `Col 1` (`ptsA`): median `4`, p95 `10`, p99 `11`
     * `Col 2` (`setsB`): median `0`, p99 `2`
     * `Col 3` (`ptsB`): median `4`, p95 `10`, p99 `11`
   * Using the true `<setsA>_<ptsA>_<setsB>_<ptsB>` layout reveals **`83,943` consecutive rally pairs** (`82,849` within-set `+1` transitions + `1,094` set-clinching transitions) with 100% deterministic scoreboard point winners!

3. **The Scoreboard-to-Table-Side Alignment & True-Serve Verification Problem:**
   * In `TT4D` 3D coordinates, players are indexed geometrically by table side (`negative_player` $x < 0$ vs. `positive_player` $x > 0$). On TV scoreboards, `Row A` and `Row B` stay fixed while players switch ends every set (and at 5 points in a deciding set).
   * Furthermore, if `TrackNet` missed the serve in a clip, `hit_indices[0]` could actually be the 2nd or 3rd ball rather than the 1st ball!
   * **Solution via ITTF Service-Parity Invariant:** Within any set (prior to `10–10` deuce), service alternates strictly every 2 points: `parity = ((ptsA + ptsB) // 2) % 2`. Comparing `sign(ball_3d[hit_indices[0], 0])` against `parity` across all clips in a set simultaneously:
     1. Filters out clips where `hit_indices[0]` missed the serve (guaranteeing `shot 1 = Serve`, `shot 2 = Receive`, `shot 3 = 3rd Ball`!), and
     2. Enforces within-set geometric consistency, leaving only 1 binary orientation bit per set (`Row A == negative_x` vs. `Row A == positive_x`) to resolve and validate!


---

## Entry 003 — Cross-Examination With Independent External Literature Review (`Opus 5.5`) (2026-12-11)

Comparing our primary-source/byte audit against Bruno's independent external literature audit (`review_stroke_level_wp_epv.md`) surfaced high-value refinements on **both** sides:

### What the External Audit Added / Corrected
1. **Exact Bibliographic Fixes:**
   * Wu Huanqun's original Three-Phase paper is **1988** (*China Sport Science and Technology*, (03), 34–49, DOI `10.16470/j.csst.1988.03.004`), followed by Wu & Li (1989).
   * The 2022 reliability paper is **Grycan, Kołodziej & Bańkosz (2022)** (*Applied Sciences* 12(16):8235, 88 rallies, 7 raters), showing inter-rater concordance drops at fine-grained Level 3 ($W = 0.46\text{--}0.60$).
   * `RallyTemPose` is from **ITU / AAU Denmark** (Ibh, Graßhof & Hansen, CVPRW 2024), not NYCU CoachAI.
   * Added **Rothe, Liu & Lames (2025)** (*IJCSS* 24(1):1–16 — First-Offensive-Shot `FOS` Markov chain on 105 Tokyo 2020 matches) and **Wang et al. (2020) `Tac-Simur`** (*IEEE TVCG* 26(1):407–417 — hybrid 2nd-order Markov chain).
2. **Confirmed Three Unpublished Research Gaps:**
   * No table tennis paper publishes a **VON-CRAMM (`VAST` / `Shot IQ`, Kovalchik et al. 2020; Chan et al. 2022) / `VAEP` (Decroos et al. KDD 2019)** decomposition of stroke value.
   * No table tennis or badminton study compares **Empirical Bayes / Mixed-Effects** and **group-calibrated lagged GBDTs (`LightGBM`/`CatBoost`)** head-to-head against **Sequence Transformers** on out-of-sample Brier Score and ECE in the $<10\text{k}$ rally regime.
   * No table tennis study validates **3D player posture summaries** for win probability.
3. **Monocular Error Floor Drives Our Feature-Tier Ablation:**
   * **Gossard, Ziegler & Zell (`TT3D`, CVsports 2025, `arXiv:2504.10035`)** measure `12.4 / 17.1 / 29.8 cm` 3D ball MAE under noise across side/oblique/back views, and **Kienzle et al. (WACV 2026)** validate *binary* spin sign (`89.5%–97.1%`) rather than continuous RPM on real broadcast footage. Meanwhile **Mlakar & Kovalchik (2020)** show frame-timed **time-to-net** adds `+8 pp` outcome accuracy.
   * *Design upgrade:* We structured `ADR-002` around 4 explicit feature tiers (**F1** sequence/score $\rightarrow$ **F2** noise-robust frame timing $\Delta t$ + coarse `3x3` zones + binary spin sign $\rightarrow$ **F3** raw continuous 3D & Hz spin $\rightarrow$ **F4** view-invariant 3D player posture). Notice a huge product bonus: **Tier F2 shares the exact same `3x3` zone + spin-sign schema as a human coach tapping our Courtside Logger!**

### What Our Primary PDF / Byte Audit Added That the External Crawler Couldn't See
1. The external agent couldn't access CNKI or the full text of Xu & Zhu (2026), marking `Wu Fei 2016` and `McFadden R²` as not found. From the translated primary PDF in hand:
   * Page 4 (Table 4 Model Notes) explicitly reports `McFadden R² = 0.028` (Wang serving) and `0.017` (Hugo serving).
   * Reference `[17]` confirms `Wu Fei, Liu Tianli & Zheng Xiaoying (2016)`, *J. Beijing Sport Univ.* 39(5):96–102 (Wang Hao vs. Zhang Jike logistic regression).
   * *Note for paper bibliography:* Verify Xu & Zhu (2026)'s publisher record (`DOI: 10.33142/jscs.v6i4.20171` vs. any Research Square deposit) when compiling `references.bib` in Stage 6.
2. Combined with our byte-level `TT4D` (`83,943` `+1` scoreboard transitions, `spin_3d` in local `Hz`, service-parity filter) and `Extended OpenTTGames` (`275` clean rallies) audit, all Stage 2 prerequisites are now verified from primary sources.


---

## Entry 004 — Step 2a Empirical Results on `Extended OpenTTGames` ($N=275$ Rallies, 12 Videos) (2026-12-12)

* **Code & Tests:** `ml/src/tt_epv/data/extended_opentt.py`, `ml/src/tt_epv/models/step2a_tournament.py`, `ml/tests/test_step2a.py` (`2/2` anti-leakage tests passing).
* **Bug Caught by Unit Test:** Upstream `test/test_1..7.json` shares identical filenames across `game_data/` and `ball_data/` subdirectories; fixed cache layout so `game_data` and `ball_data` never overwrite each other.

### Honest Match-Grouped (`Leave-One-Video-Out`) Results

1. **Task 1 — Predicting Final Rally Winner at 3rd-Ball Contact ($N=216$ rallies reaching shot $\ge 3$):**
   * `M0` Base-Rate Prior: `Brier = 0.2510` (reference)
   * `M1` Xu & Zhu (2026) Main-Effects Logistic: `Brier = 0.2672` (`-6.46%` Brier Skill, `ECE = 0.1896`) — **worse than guessing the base rate out-of-sample!** (Even *in-sample* without CV across mixed players, `McFadden R² = 0.0019`.)
   * `M2` Regularized Interaction + FOS Logistic: `Brier = 0.2723` (`-8.51%` Brier Skill)
   * `M3` Nested-Platt-Calibrated GBDT: `Brier = 0.2565` (`-2.20%` Brier Skill, `ECE = 0.1294`)
   * `M4` Nested-Temp-Scaled MLP: `Brier = 0.2644` (`-5.34%` Brier Skill)

2. **Task 2 — Live Stroke-by-Stroke EPV Across All In-Play Shots ($N=1{,}069$ live shots across 275 rallies):**
   * `M0` Base-Rate Prior: `Brier = 0.2601` (`ECE = 0.1886`)
   * `M2` Absorbing FOS Markov Chain (Rothe, Liu & Lames 2025): `Brier = 0.2594` (`+0.27%` Brier Skill, `ECE = 0.1075`)
   * `M3` Calibrated Lagged GBDT (2D side-view features): `Brier = 0.2656` (`-2.10%` Brier Skill)
   * `M4` Temp-Scaled Sequence MLP: `Brier = 0.2565` (`+1.39%` Brier Skill, `ECE = 0.0977`)

3. **Diagnostic — Why Did 2D Side-View Coordinates Fail to Lift GBDT (`Stroke-only hazard Brier 0.1556` vs. `Stroke+2D Brier 0.1629`)?**
   * **Camera projection blindness:** `OpenTTGames` uses a **side-view 2D camera**. Pixel $x$ sees table depth, **but is completely blind to lateral width ($y_{\text{table}}$: Forehand vs. Middle/Elbow vs. Backhand placement!)**, and pixel $y$ entangles ball height ($z$) with lateral depth across the table width! Furthermore, player 3D lateral recovery distance is completely absent, and $N=275$ across 12 heterogeneous videos (`28.6%` to `80.0%` server win rate per clip) has huge between-match player-skill variance.
   * **Scientific bridge to Step 2b (`TT4D`):** This gives our paper a crisp, non-manufactured empirical finding:
     1. Xu & Zhu's (2026) in-sample 3-ball logistic regression fails completely under leak-free cross-match validation (`-6.5%` Brier Skill).
     2. 2D side-view ball tracking alone is insufficient for tactical EPV because lateral angle/width and 3D player court displacement are missing—motivating **Step 2b** on **`TT4D` (`3D x, y, z` table coordinates + `3D 21-joint player skeletons` + `3D local spin` across thousands of rallies)**.


---

## Entry 005 — Step 2b Empirical Results on 3D `TT4D` Singles Benchmark ($N=359$ Rallies, $1{,}518$ 3D Shots, 33 Matches / 11 Broadcasts) (2026-12-14)

* **Code & Tests:** `ml/src/tt_epv/data/tt4d_range_stream.py`, `ml/src/tt_epv/data/tt4d_loader.py`, `ml/src/tt_epv/models/step2b_tt4d_tournament.py`, `ml/tests/test_step2b_tt4d.py` (`4/4` unit tests passing).
* **Data-Engineering Catch:** Multi-hour WTT/ITTF YouTube broadcasts contain 3–8 consecutive matches in one `video_id`, resetting the OCR scoreboard to `0–0` between matches. Splitting chronological `sub_match_id` on set-score drops while keeping `video_id` as the outer 5-fold `GroupKFold` key prevented cross-match parity collisions while maintaining strict arena/camera isolation.

### 1. Feature-Tier Ablation (Group-Calibrated GBDT, 5-Fold Match-Grouped CV)
* **`M0` Constant Base-Rate:** `Brier = 0.2510`, `ECE = 0.0504`
* **`F1` Turn & Score Only (Sanity Check):** `Brier = 0.2501` (`+0.35%` skill), `ROC-AUC = 0.4934` — confirms zero sequence-length or turn leakage.
* **`F2` + Coarse `3x3` 3D Bounce Grid + Frame Timing + Spin Sign:** `Brier = 0.2477` (`+1.32%` skill), `ECE = 0.0338`, **`ROC-AUC = 0.5441` (`+5.1 pp` jump!)**
* **`F3` + Raw Millimeter 3D Coordinates & Continuous `Hz` Spin:** `Brier = 0.2495` (`+0.62%` skill), **`ROC-AUC = 0.5245` (drops `-2.0 pp` vs `F2`!)** — **empirically confirms Gossard et al. (`TT3D` 2025): raw monocular 3D coordinates (`12–30 cm` MAE) & unvalidated continuous spin overfit camera depth noise compared to coarse `3x3` zones!**
* **`F4` + 3D Player Court Position & Opponent Lateral Reach:** **`Brier = 0.2472` (`+1.50%` skill), `ECE = 0.0315` (`3.15%` calibration error!), `ROC-AUC = 0.5599` (best overall!)**

### 2. Model Complexity Tournament on Full 3D Features (`F4`)
* **`M2` Linear Logistic Regression:** `Brier = 0.2574` (`-2.56%` skill, `ECE = 0.0689`, `AUC = 0.5477`) — linear model cannot represent non-linear `ball_y x opponent_y` spatial interactions without miscalibrating probabilities!
* **`M4` Group-Temp-Scaled Neural Net (`128 -> 64` MLP):** `Brier = 0.2486` (`+0.95%` skill, `ECE = 0.0367`, `AUC = 0.5530`) — beats linear logistic, well-calibrated after temperature scaling.
* **`M3` Group-Calibrated GBDT:** **`Brier = 0.2472` (`+1.50%` skill, `ECE = 0.0315`, `AUC = 0.5599`)** — wins across every single metric (confirming Grinsztajn et al. NeurIPS 2022 on `<10k` tabular sequences).
* **`F2 + 3D Player Pose (Dropping Noisy F3 Raw Ball mm/Hz)`:** **`Brier = 0.2470` (`+1.60%` skill), `ECE = 0.0313` (`3.13%`), `ROC-AUC = 0.5690` (`+7.6 pp` over `F1` turn baseline!)** — removing the noisy raw monocular millimeter ball coordinates while keeping `3x3` zones + frame timing + spin sign + 3D player court position/reach achieves the **#1 result across every metric**!
* **Direct Domain Sanity Check:** When an opponent is caught `> 0.85 m` out of position laterally (`N = 309` shots), actual striker rally win rate is **`54.4%`**, vs. **`51.3%`** when the opponent is `< 0.35 m` in position (`N = 575` shots).


---

## Entry 006 — Stage 3 Empirical Results: `VideoMAE-Base` $\to$ `TSM-MobileNetV3` ONNX Knowledge Distillation (2026-12-15)

* **Code & Artifacts:** `ml/src/tt_epv/vision/extract_stroke_clips.py`, `ml/src/tt_epv/vision/distill_videomae_to_mobile.py`, `ml/tests/test_step3_vision.py`, `data/raw_samples/distilled_onnx/tt_stroke_student_fp32.onnx` (`3.67 MB`), `step3b_distillation_results.json`.
* **Zero-Drop Dataset Verification:** All `1,457` `16 x 224 x 224` stroke clips streamed via HTTP `206 Range` (`294.08 MB` on disk vs. `33,742.6 MB` raw `.mp4` files = **`115x` disk savings**) passed automated audit with **`0` black/dropped frames**.
* **Strict 3-Way Match-Disjoint Split (Zero Test Peeking):**
  * Train: 4 match videos (`game_1, 2, 3, 5` = `961` strokes)
  * Validation (checkpoint selection): 1 disjoint match video (`game_4` = `173` strokes)
  * Unseen Test: 7 match videos (`test_1..7` = `323` strokes, including 3 videos with left-handed players)

### Empirical Results on the 7 Unseen Test Match Videos (`N = 323` Strokes)

| Model | Params | Size (FP32) | 6-Class Technique Acc | 6-Class Macro-F1 | FH/BH Wing Acc | 12-Class Joint Stroke Acc | Body Balance Acc | Inference Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`VideoMAE-Base` Teacher** | `86.23M` | `329.0 MB` | **`67.18%`** | **`52.64%`** | **`88.24%`** | **`59.75%`** | **`84.44%`** | `46.5 ms` *(RTX 3090)* |
| **`TSM-MobileNetV3` (No KD)** | `0.94M` | `3.67 MB` | `47.37%` | `34.10%` | `64.40%` | `29.72%` | `77.46%` | `69.2 ms` *(ONNX CPU)* |
| **`TSM-MobileNetV3` (+`VideoMAE` KD)** | **`0.94M`** *(92.1x smaller)* | **`3.67 MB`** | **`60.68%` *(+13.31 pp!)* ** | **`41.19%` *(+7.09 pp)* ** | **`68.73%` *(+4.33 pp)* ** | **`41.49%` *(+11.77 pp!)* ** | **`76.83%`** | **`69.2 ms`** *(ONNX CPU)* |

* **ONNX Numerical Equivalence:** `max_abs_diff = 1.19e-6` between PyTorch and `onnxruntime`, zero `Conv3d` operators (100% WebGPU/WASM compatible).
* **Architectural Error Analysis (Why `Technique` recovered `90%` of Teacher performance while `Wing` trailed `68.7%` vs. `88.2%`):**
  * `MobileNetV3-Small` applies global spatial `mean(dim=(-2, -1))` over the `7 x 7` feature map, discarding horizontal/vertical spatial coordinates inside the player crop (where the arm sits relative to the torso), whereas `VideoMAE` retains `1,568` spatial-temporal positional patch tokens. Replacing global average pooling before the `Wing` head with `2 x 2` spatial pooling (or adding a mid-tier `MobileNetV3-Large` / `ViT-Small` student) is a clean follow-up ablation for the paper's Pareto curve!


---

## Entry 007 — Stage 3c Ablation: `2x2` Spatial Grid + `TinyMIM` 7x7 Relation KD + Joint-12 Decoupled KD (2026-12-15)

* **Code & Artifacts:** `ml/src/tt_epv/vision/step3c_spatial_dkd_ablation.py`, `ml/tests/test_step3_vision.py` (8/8 unit tests passing), `data/raw_samples/distilled_onnx/tt_stroke_student_v2_fp32.onnx` (`3.95 MB`, `26.0 ms` ONNX CPU, `max_abs_diff = 1.67e-6`), `step3c_spatial_dkd_results.json`.
* **Engineering Bug Caught by Unit Tests:** `F.adaptive_avg_pool2d(7x7 -> 2x2)` failed TorchScript ONNX export because `2` is not a factor of `7`. Replaced with WebGPU-safe standard `F.avg_pool2d(kernel_size=4, stride=3)` (`7x7 -> 2x2`).
* **Motivation (from Train-vs-Val Diagnosis & `stage3b-cross-arch-distillation-and-pose-review.md`):**
  1. Step 3b student overfit 4 training videos (`95.6%` train vs. `67.1%` val Wing) → added ColorJitter + 25% Random Grayscale + frozen early MobileNet blocks.
  2. Binary 2-class Logit KD has zero non-target dark knowledge (`DKD`, Zhao et al., CVPR 2022) → switched to **Joint 12-Class DKD** (`TCKD + 2.0 * NCKD`).
  3. Global `7x7 -> 1x1` pooling erased arm-vs-torso layout → preserved `2x2` spatial grid before temporal attention + added `TinyMIM`-style `49x49` spatial token-relation KD from `VideoMAE` Block 8.

### Empirical Comparison on the 7 Unseen Test Match Videos (`N = 323` Strokes)

| Model | Size (ONNX) | Tech-6 Acc | Tech-6 F1 | Wing Acc | Wing Bal-Acc | RH vs LH Wing | Joint-12 Acc | CPU Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`VideoMAE` Teacher V1 (Step 3b)** | `329 MB` | `67.2%` | `52.6%` | `88.2%` | — | — | `59.8%` | `46.5 ms` *(GPU)* |
| **`VideoMAE` Teacher V2 (+Joint12 +ColorDrop)** | `329 MB` | **`72.5%`** | **`60.1%`** | `85.8%` | **`86.7%`** | **`86.1% / 85.0%`** | **`63.2%`** | `46.5 ms` *(GPU)* |
| **`VideoMAE` Teacher V2 (+Flip-TTA)** | `329 MB` | `72.1%` | `56.8%` | `86.7%` | **`87.6%`** | **`87.0% / 86.0%`** | `61.9%` | `93.0 ms` *(GPU)* |
| **`TSM-MobileNetV3` V1 +KD (Step 3b)** | `3.67 MB` | **`60.7%`** | **`41.2%`** | `68.7%` | — | — | `41.5%` | `69.2 ms` *(CPU)* |
| **`TSM-MobileNetV3` V2 Spatial+DKD (Step 3c)** | `3.95 MB` | `56.0%` | `33.0%` | **`69.0%`** | `67.9%` | `65.9% / 76.0%` | **`42.7%`** | **`26.0 ms`** *(CPU)* |
| **`TSM-MobileNetV3` V2 (+Flip-TTA)** | `3.95 MB` | `59.1%` | `33.8%` | `68.1%` | `67.0%` | `65.9% / 73.0%` | `42.4%` | `52.0 ms` *(CPU)* |

### Key Scientific Takeaways (Paper-Worthy Negative + Positive Findings)
1. **Joint-12 + ColorDrop strongly improved `VideoMAE` Teacher (+5.3 pp Tech-6, +7.5 pp Macro-F1, +3.4 pp Joint-12)** and confirmed our horizontal-flip symmetry yields **zero left-hander penalty** (`86.1%` RH vs `85.0%` LH; `87.0%` vs `86.0%` with Flip-TTA).
2. **Spatial 2x2 + TinyMIM + DKD did NOT close the ~19 pp Wing gap on a pure local-CNN student (`69.0%` vs `86.7%`):** On `test_2` (100% forehand), `VideoMAE` scored `100.0%` while `MobileNetV3-Small` scored `44.8%`. This empirically isolates the bottleneck: with only 4 training match videos, a tiny local `3x3` CNN (`1.0M` params) lacks the global arm-to-torso-to-table attention (or explicit 2D pose geometry) needed to resolve side-view depth ambiguity—making **Hybrid Attention (`MobileViT`)** or **Training-Time Pose Distillation (`VPD`)** the clear next architectural frontier for the paper, while our `3.67–3.95 MB` ONNX student (`26 ms` CPU) is already production-ready for the browser demo!


---

## Entry 008 — Stage 3d Ablation: `MobileViT-XS` Hybrid Student (`9.75 MB`, `430 ms`) Confirms Early Temporal Mixing (`TSM`) Beats Late-Fusion Spatial Attention (2026-12-16)

* **Code & Artifacts:** `ml/src/tt_epv/vision/step3d_mobilevit_distill.py`, `ml/tests/test_step3_vision.py` (9/9 passing), `data/raw_samples/distilled_onnx/tt_stroke_mobilevit_xs_fp32.onnx` (`9.75 MB`, `430.3 ms` CPU, `max_abs_diff = 5.25e-6`), `step3d_mobilevit_results.json`.
* **Result on 7 Unseen Test Videos (`N = 323`):**
  * **1-pass:** `31.9%` Joint-12 | `43.7%` Tech-6 (`28.3%` F1) | `59.4%` Wing (`61.5%` Bal-Acc, `55.2%` RH / `69.0%` LH) | **`79.7%` Balance**.
  * **Flip-TTA:** `33.4%` Joint-12 | `45.5%` Tech-6 (`29.5%` F1) | `60.7%` Wing (`62.6%` Bal-Acc).
* **Decisive Conclusion for Stage 3 Pareto Curve:**
  * `TSM-MobileNetV3` (`3.67–3.95 MB`, `26–69 ms` CPU) **strictly dominates** `MobileViT-XS` (`9.75 MB`, `430 ms` CPU) on accuracy (+17 pp Tech-6, +10 pp Joint-12, +9 pp Wing), size (2.5x smaller), and speed (16.5x faster!).
  * **Why:** Injecting early temporal mixing (`TSM`) *inside* the backbone is essential for fast racket-swing kinematics; late-fusion temporal attention on top of an ImageNet-only spatial transformer cannot recover motion cues on 4 training videos.
  * **Deployment Winner for Stage 4 Browser Demo:** `TSM-MobileNetV3` (`tt_stroke_student_fp32.onnx`, `3.67 MB`, `60.7%` Tech-6) / `V2` (`tt_stroke_student_v2_spatial_fp32.onnx`, `3.95 MB`, `42.7%` Joint-12, `26.0 ms` CPU). Stage 3 is **complete**.


---

## Entry 009 — Stage 3e Accuracy Extension: `0.375s` Isolated Crop $\to$ `2s–10s` Whole-Rally Multi-Modal Decoding (`72.1%` $\to$ `76.2%`, `99.2%` Serve F1) (2026-12-16)

* **Code & Artifacts:** `ml/src/tt_epv/vision/step3e_whole_rally_context.py`, `data/raw_samples/distilled_onnx/step3e_whole_rally_results.json`.
* **Hypothesis (Bruno's `2s–10s` Window Insight):** Prioritizing accuracy over millisecond speed, extending from an isolated `0.375s` (`16`-frame) player crop to a **`2s–10s` whole-rally window** fusing `VideoMAE Teacher V2` visual posteriors with leak-free **2D `120fps` ball-trajectory physics** (over-the-table vs. behind-endline contact depth, incoming/outgoing speed & apex) and **timestamp-segmented inter-hit timing** (`w_ball = 0.6` tuned strictly on unseen `train/game_4`).
* **Empirical Results on the 7 Unseen Test Videos (`N = 323` Strokes, Zero Label Leakage):**
  * **Overall 6-Class Technique Accuracy:** `72.1%` $\to$ **`76.2%` (`+4.1 pp`!)**
  * **`Serve` F1-Score:** `95.1%` $\to$ **`99.2%` (`62 / 62 = 100.0%` Recall, `98.4%` Precision!)**
  * **`Push / Chop` Recall:** `82.4%` $\to$ **`88.2%`** (`30 / 34`)
  * **`Loop` Recall / F1:** `74.3%` $\to$ **`81.6%` Recall** (`76.4%` $\to$ **`78.7%` F1**)
  * **`Block` F1 / Precision:** `50.5%` $\to$ **`52.7%` F1** (`47.2%` $\to$ **`53.3%` Precision**)
  * **`Flick` Precision:** `33.3%` $\to$ **`46.2%` Precision** (`+12.9 pp`)
  * **Selective High-Confidence Subset (`P >= 90%`):** Covers **`51.7%` (`167 / 323`)** of all unseen match strokes at **`89.8%` accuracy** (`90.7%` at `P >= 98%`).
* **Theoretical Ceiling Note:** Per Grycan, Kołodziej & Bańkosz (*Applied Sciences* 2022, 7 expert raters on 88 rallies), human inter-rater concordance on fine-grained stroke subtypes (`active block/counter` vs. `compact counter-loop`) is $W = 0.46\text{--}0.60$ (`~75–85%` pairwise agreement). Thus objective rally events (`Serve` = `99.2%` F1) can reach `99%+`, while fine-grained subtypes approach the `~85–90%` human-label ceiling—motivating **Conformal Prediction Sets** (`95–99%` coverage guarantee) in our coaching UI.


---

## Entry 010 — Split Conformal Uncertainty Alignment, 1-Set Compute Budget (`6.65 s` vs. `5 min`), and Thesis-Style Monograph Consolidation (2026-12-16)

* **Split Conformal Prediction (`train/game_4` calibration `n = 173` $\to$ `test_1..7` unseen evaluation `N = 323`):**
  * **Target `90%`:** Empirical unseen-test coverage = **`91.02%`**, mean set size = **`1.79`**, **`49.8%` single-label auto-tags (`|C| = 1`)**, **`78.9%` narrowed to `<= 2` labels**.
  * **Target `95%`:** Empirical unseen-test coverage = **`94.43%`**, mean set size = `2.62`.
  * **Target `98%`:** Empirical unseen-test coverage = **`98.76%` (~99%)**, mean set size = `4.23`.
  * *(Fixed Top-2 = `89.78%`; Fixed Top-3 = `96.90%`.)*
* **Sideline 1-Set Compute Budget (`4.82` strokes/point $\approx$ `85` strokes per 18-point set vs. `5-min` set / `60s` break):**
  * `TSM-MobileNetV3 V2` (`3.95 MB` ONNX CPU): `26.0 ms/stroke` $\to$ **`2.21 s / set`**.
  * `VideoMAE Teacher V2` (Flip-TTA + 2D Ball Fusion + Conformal, RTX 3090 GPU): `78.3 ms/stroke` $\to$ **`6.65 s / set`** (`< 45 s` including full-video 2D ball pass — fits inside the `60s` between-set coaching break!).
* **Living Thesis-Structured Monograph Created:** Consolidated all Stage 1–3 Design Questions (`DQ1–DQ3`), Literature Review, Methodology, Results, Limitations, and Citation Hygiene tags into `docs/monograph-tactical-epv-and-stroke-recognition.md`.


---

## Entry 011 — Reviewer #2 Hardening Suite: Cluster-Bootstrapped CIs, Timestamp Jitter Resilience, `P_ball`-Only Ablation & APS Conformal Audit (2026-12-16)

* **Code & Artifacts:** `ml/src/tt_epv/eval/reviewer2_hardening.py`, `ml/tests/test_reviewer2_hardening.py`, `data/raw_samples/distilled_onnx/reviewer2_hardening_results.json`, `docs/research-reviews/stage3f-cross-sport-sota-and-monograph-audit.md`.
* **Audit A (Stage 2b `TT4D` Fold-Averaged AUC & Paired Cluster-Bootstrap `B=2,000`):**
  * Fold-averaged AUC cleanly fixes cross-fold pooling: `M0 = 0.500±0.000`, `F1 = 0.525±0.026`, `F2 = 0.554±0.018`, `F3 (noisy 3D mm/Hz) = 0.540±0.045`, **`F2 + 3D Pose = 0.572±0.024`** (`M2 Linear = 0.540±0.034`).
  * `F2 + 3D Pose` significantly beats `M0` (`p = 0.026` rally / `p = 0.012` broadcast), `F1` (`p = 0.038` / `p = 0.007`), `M2 Linear` (`ΔBrier = -0.01045`, `p = 0.014` / `p = 0.020`), and beats `F3` at broadcast level (`p = 0.031`; rally-level directional `p = 0.114`).
* **Audit B (Unlabeled `v_x` Reversal & `±5`-Frame Jitter Stress Test):**
  * `±5`-frame timestamp jitter (`3` seeds) only shifts `Step 3e` accuracy from `76.16% -> 75.44% ± 0.77%` (`-0.72 pp`, `Serve F1 = 98.41%`).
  * Naive continuous-track `v_x` reversal hits `100.0%` L/R side attribution & `2.5`-frame median error when visible, but only `6.2%` recall because player-body occlusion breaks 2D tracking at impact—empirically proving the need for gap-bridged reversal + `44.1 kHz` audio onset gating.
* **Audit C (`P_ball`-Only & Logit Adjustment):** Standalone `P_ball` (zero RGB pixels) scores **`58.82%` Tech-6 (`40.49%` Macro-F1, `95.31%` Serve F1)**, demonstrating strong cross-modal complementarity (`58.8%` ball + `72.1%` RGB $\to$ `76.2%` fused). Single-video logit prior adjustment did not rescue 13-sample `Lob/Smash` (`72.8%` Acc / `56.2%` F1).
* **Audit D (Per-Video & Rare-Class Conformal Audit):** Marginal SCP `90%` hits `91.02%` (`89.7±11.3%`/video) with `49.8%` singletons (`1.79` avg labels), while under-covering `Flick` (`66.7%`) and `Lob` (`20.0%`). **APS `90%` (Romano et al., 2020)** lifts every single class above `95%` (`Flick 95.8%`, `Lob 100.0%`, `test_2 89.7%`, `98.1±3.6%`/video at `3.76` avg labels).


---

## Entry 012 — Stage 4 Live Browser WebGPU ONNX Workbench, Conformal 1-Tap Coaching & `varia-chi` Bridge Verified (2026-12-16)

* **Code & Export Scripts:** `apps/web/` (React 18 + TypeScript + Vite + `onnxruntime-web`), `scripts/export_stage4_demo_assets.py`.
* **Live Browser Verification (`http://localhost:5173`):**
  * **Tab 1 (`CourtsideLogger`):** 2-tap `Points Won vs. Unforced Error` logger, interactive `3x3` table placement grid backed by real Stage 2b `TT4D` empirical priors (`1,518` 3D shots), opponent reach selector, between-set qualitative feel notes, and 1-click 32-stroke 3-set demo match.
  * **Tab 2 (`VideoOnnxLab`):** Verified live in-browser **`WEBGPU LIVE`** execution of `tt_stroke_student_fp32.onnx` (`3.67 MB`, `TSM-MobileNetV3` V1, zero `Conv3d`): **`57.5 ms`** warm inference latency, **`Δ = 0.00%`** exact PyTorch parity (`sample_01` Clean Serve $\to$ `Serve 39%` top-1; `sample_03` FH Loop $\to$ **`FH 99%` / `Topspin Loop 82%`**), zero console/network errors, alongside 8 real unseen `OpenTTGames` clips, `Compact 90% SCP` vs. `Rare-Class Safe 90% APS` Conformal 1-tap disambiguation pills pushing directly into Tab 1, and custom `.mp4/.webm` browser-local upload.
  * **Tab 3 (`MatchReportBridge`):** Empirical-Bayes `Beta(3,3)` stroke table, deterministic **Faithfulness-Checked Coach Brief** (explicit `Verified:` numeric tags + `Refusal Alignment` abstention when `n < 3`), full `EN ↔ DE` switching, and exact `varia-chi.vercel.app/training-log` facet-weight JSON exporter.
* **Vite + `onnxruntime-web` Engineering Catch:** Overriding `ort.env.wasm.wasmPaths = '/ort/'` triggered Vite dev middleware HTTP 500 on dynamic `/public` `.mjs` imports; removing the override allowed `onnxruntime-web`'s bundled `ort.bundle.min.mjs` + WebGPU backend to initialize cleanly across both dev and `vite build` (`6.34s`).

---

## Entry 013 — Step 3g: 3-Stream SOTA (`VideoMAE V2` + `ViTPose-Base TemPose-TT` + `2D Ball Triad`) & Unsupervised Handedness
**Date:** 2026-12-17 | **Code:** [extract_vitpose_2d.py](file:///z:/tischtennis/ml/src/tt_epv/vision/extract_vitpose_2d.py), [step3g_three_stream_sota.py](file:///z:/tischtennis/ml/src/tt_epv/vision/step3g_three_stream_sota.py) | **Artifacts:** [step3g_three_stream_sota_results.json](file:///z:/tischtennis/data/raw_samples/distilled_onnx/step3g_three_stream_sota_results.json), [vitpose_audit_preview.png](file:///z:/tischtennis/data/raw_samples/pose_cache/vitpose_audit_preview.png)

* **Product Pivot & Accuracy Target:** Live testing of Stage 4 confirmed the compressed `3.67 MB` ONNX student (`60.7%` Tech-6 / `68.7%` Wing) is too noisy for courtside coaching. Following our cross-sport SOTA audit ([stage3f-cross-sport-sota-and-monograph-audit.md](file:///z:/tischtennis/docs/research-reviews/stage3f-cross-sport-sota-and-monograph-audit.md)), we implemented **Roadmap Rank #1 (3-Stream Fusion)** cleanly under MIT/Apache-2.0/BSD-3 licenses.
* **2D Skeleton Extraction (`FasterRCNN-MobileNetV3` + `ViTPose-Base` FP16):** Extracted 17-joint COCO skeletons across all `1,457 × 16 = 23,312` frames in `280.7s` (`opentt_vitpose_17kpts.npz`, `4.06 MB`), achieving **`0.868` mean keypoint confidence** and **`0.861` mean wrist confidence**. Visual audit ([vitpose_audit_preview.png](file:///z:/tischtennis/data/raw_samples/pose_cache/vitpose_audit_preview.png)) confirmed 6/6 active-player lock-on (zero umpire/spectator grabs). Fixed FP16 `scipy.ndimage.gaussian_filter` crash by casting `outputs.heatmaps = outputs.heatmaps.float()` before DARK post-processing.
* **Unsupervised Match-Level Dominant-Hand Inference (Zero Labels):** Comparing median peak wrist speeds (`frames 4..12`) per `(video_id, player_side)` correctly flagged all three left-handed unseen test videos (`test_3 right = -0.298`, `test_5 left = -0.359`, `test_7 right = -0.164`) with zero handedness supervision.
* **Clean-Room `TemPose-TT` (2-Layer Temporal Transformer on 92-d Pose Kinematics + Exact COCO L/R Mirror Augmentation):**
  * **Standalone (Zero RGB Pixels):** `69.35%` Tech-6 Acc (`50.81%` Macro-F1), `85.17%` Wing Bal — and **`91.00%` Left-Hander Wing Accuracy** (outperforming `VideoMAE V2` RGB `86.0%` by `+5.0 pp` on unseen left-handers!).
* **3-Stream SOTA (`VideoMAE V2 Flip-TTA` + `TemPose-TT Mirror-TTA` + `2D Ball Triad`, weights `wing w_pose=0.2`, `tech w_pose=0.35, w_ball=0.3` tuned strictly on `train/game_4`):**
  * **Serve vs. Non-Serve:** **`100.00%` Accuracy / `100.00%` F1 (`62/62` serves, `0` false positives, `0` false negatives!)**.
  * **FH / BH Wing:** **`89.82%` Balanced (`89.16%` Overall, `88.79%` RH / `90.00%` LH)** — left-hander accuracy gap completely eliminated (`test_2 = 100.0%`, `test_3 [LH] = 95.8%`, `test_5 [LH] = 92.6%`, `test_6 = 92.3%`). By technique: **`Loop` Wing = `96.1%` (`146/152`)**, **`Serve` Wing = `91.9%` (`57/62`)**; remaining errors concentrate in compact side-view close-table `Block` (`76.1%`) and `Push` (`76.5%`).
  * **Technique & Joint-12:** **`76.16%` Tech-6 Acc**, **`82.97%` Coarse 3-Way Coaching Acc (`Serve / Control / Attack`)**, **`68.11%` Joint-12 Acc** (`+4.95 pp` over `VideoMAE V2` alone!). `Push/Chop` recall = `91.2%` (`31/34`); **`35/77` (`45.5%`) of all Tech-6 errors are strictly `Loop ↔ Block` counter-hit boundary swaps**.
  * **Split Conformal `SCP 90%`:** `89.16%` empirical coverage with **`1.56` avg labels** (down from `1.79`) and **`64.1%` singleton auto-tags** (up from `49.8%`!).
* **Unit Tests:** Expanded [test_step3_vision.py](file:///z:/tischtennis/ml/tests/test_step3_vision.py) with exact COCO L/R mirror-invariance, `TemPoseTTTransformer` shape, and unsupervised handedness sign tests; **`13/13` unit tests passing**.

---

## Entry 014 — Step 3h: Dual-Crop Player-Zoom `VideoMAE` + 3-Seed `TemPose-TT v2` (4-Stream SOTA)
**Date:** 2026-12-18 | **Code:** [step3h_dual_crop_sota.py](file:///z:/tischtennis/ml/src/tt_epv/vision/step3h_dual_crop_sota.py) | **Artifacts:** [step3h_four_stream_sota_results.json](file:///z:/tischtennis/data/raw_samples/distilled_onnx/step3h_four_stream_sota_results.json), `teacher_videomae_player_zoom.pt`

* **Motivation (Roadmap Rank #2):** Entry 013 showed remaining Wing errors concentrated in compact close-table `Block` (`76.1%`) / `Push` (`76.5%`), where the player occupies `<10%` of a full-table `224×224` crop. We trained a dedicated **Player-Zoom `VideoMAE V2`** on stabilized clip-level square player ROIs (`player_boxes_1457x16.npy` converted from COCO `xywh` + 12% margin, bicubic-resized to `224×224`, 12 epochs, exact horizontal-flip + ColorDrop + random-scale jitter) plus a **3-seed `TemPose-TT v2`** ensemble (`100-d` features adding 8 exact-mirror-invariant soft canonical dominant-hand kinematics via `w_r = sigmoid(eff_dom / 0.15)`).
* **Standalone Stream Breakthroughs (Unseen `test_1..7`, `N = 323`):**
  * **Standalone `VideoMAE Player-Zoom` (Flip-TTA, `30.2 ms`/stroke GPU):** **`77.71%` Tech-6 Acc** (`+5.57 pp` over Full-Table `72.14%`!), **`60.42%` Macro-F1** (all-time high!), and **`90.40%` Wing (`90.39%` Bal; `91.03% RH / 89.00% LH`)**.
  * **Standalone `TemPose-TT v2` (3-seed, Zero RGB, `4.5 ms`/stroke):** **`72.14%` Tech-6 Acc** (`+2.79 pp` over v1), **`53.03%` Macro-F1**, **`86.75%` Wing Bal (`91.00% LH`)**.
* **Unbiased Zero-Tuning Multi-Stream Ensembles (eliminating single-video `game_4` selection bias):**
  * **`Zoom + Pose + Ball` (Fast 3-Stream, drops Full-Table, `19.3 s` / 85-stroke set GPU):** **`92.05%` Wing Balanced (`91.64%` overall; `91.93% RH / 91.00% LH`)**, **`86.38%` Coarse 3-Way Coaching**, **`73.37%` Joint-12** (`+31.9 pp` over compressed ONNX!), `78.64%` Tech-6, `99.38%` Serve Acc.
  * **`Equal-Weight 4-Stream (1, 1, 1, 0.5)` (`25.7 s` / 85-stroke set GPU):** **`79.88%` Tech-6 Acc** (`Block` F1 jumped `57.7% -> 72.2%`, `Loop` F1 `82.3%`, `Serve` **`99.69%` Acc / `99.20%` F1**), **`85.76%` Coarse 3-Way**, **`71.8%` Conformal `SCP 90%` singleton auto-tags** (`1.45` avg labels).
  * **`Zoom-Primary 4-Stream (0.5, 1.0, 0.5, 0.4)`:** **`91.14%` Wing Bal**, **`78.95%` Tech-6 (`60.32%` Macro-F1)**, **`85.76%` 3-Way**, **`72.14%` Joint-12**, **`90.40%` exact `SCP 90%` coverage** (`1.52` labels, `66.9%` singletons).
* **End-to-End 1-Set Latency (`.mp4` → Predictions on RTX 3090):** `~15–25 s` ball tracking/hit proposals + `~2–3 s` clip decode + `~1.8 s` FasterRCNN player boxes + `16.4 s` `ViTPose-Base` + `2.9 s` (`Zoom+Pose+Ball`) to `9.3 s` (`4-Stream`) = **`~38–55 seconds` per 5-minute set** (inside the 60-second ITTF break).

---

## Entry 015 — Forensic Visual Audit of All 27 Wing (`FH`/`BH`) Errors & Leak-Free Calibration Fix
**Date:** 2026-12-18 | **Code:** [wing_error_forensics.py](file:///z:/tischtennis/ml/src/tt_epv/eval/wing_error_forensics.py), [wing_calibration_fix.py](file:///z:/tischtennis/ml/src/tt_epv/eval/wing_calibration_fix.py) | **Artifacts:** [wing_errors_audit.json](file:///z:/tischtennis/data/raw_samples/distilled_onnx/wing_errors_audit.json), [wing_calibration_fix_results.json](file:///z:/tischtennis/data/raw_samples/distilled_onnx/wing_calibration_fix_results.json), [wing_errors_audit_sheet1.png](file:///z:/tischtennis/data/raw_samples/pose_cache/wing_errors_audit_sheet1.png), [wing_errors_audit_sheet2.png](file:///z:/tischtennis/data/raw_samples/pose_cache/wing_errors_audit_sheet2.png)

* **Question Investigated:** Why did FH/BH Wing stop at `~92%` (`27/323` errors on `Zoom + Pose`) when a human coach expects `~99%` (failing only on exotic cases like Seemiller grip)?
* **Forensic Visual & Quantitative Breakdown of All 27 Errors:**
  1. **Uncalibrated `TemPose-TT` Overconfidence Overriding Correct RGB (`15/27 = 55.6%` of misses, incl. 9 consecutive strokes `#2–#10` in one `test_1` BH block rally!):** On 9 straight compact BH blocks in `test_1`, `VideoMAE Player-Zoom` predicted `BH` (`pFH = 0.23–0.50`), while uncalibrated 45-epoch `TemPose-TT` output `pFH = 0.91–0.95` and crushed RGB in log-opinion pooling (`log 0.05 = -3.0`). Same pattern occurred on `test_2` FH serves/loops (`#12–#14`).
  2. **Player Literally Off-Camera / Cropped at Frame Border (`5/27 = 18.5%`):** Visual inspection of `sheet2.png` confirmed `#15 (test_3)`, `#18 (test_4)`, and `#21 (test_6)` have the player **100% outside the fixed broadcast crop** (`wrist_conf = 0.06–0.20`), and `#24–#25 (test_7)` are `80–85%` clipped off the left edge. Un-gated `TemPose-TT` hallucinated `pFH = 0.96` on `wConf = 0.06`!
  3. **Fixed `90°` Side-View Optical Depth Collapse on Compact Mid-Body Strokes (`~10–12` visible misses):** In `OpenTTGames`'s fixed `90°` side camera, the FH/BH body axis runs straight *into* camera depth. Full-swing `Loops` reach **`96.7%` Wing**, but compact close-table `Push`/`Block`/`Flick`/`BH-Serve` strokes (`#11, #16, #19, #22, #23, #26, #27`) move ~15 cm in front of the torso along the depth axis, AND single-clip `VideoMAE` has no match-level handedness conditioning (making compact RH-FH and LH-BH nearly identical in 2D).
* **Leak-Free Temperature Calibration (`train/game_4`) + Wrist-Confidence Gating Fix:**
  * Fitting 1 scalar temperature per stream on unseen `train/game_4` automatically confirmed our diagnosis: **`T_pose = 1.29` (overconfident)** vs. **`T_zoom = 0.77` (underconfident)**, `T_full = 0.92`.
  * Gating `TemPose-TT` weight smoothly by `wrist_conf` (`clip((wConf - 0.30) / 0.40, 0, 1)`) lifted **`Calibrated Zoom + Wrist-Gated Pose`** to:
    * **All `N = 323` strokes:** **`92.57%` (`24` errors total; `92.75%` Bal; `94.17% RH / 89.0% LH`; `Brier = 0.0606`)**.
    * **Visible-Player strokes (`wConf >= 0.30`, `N = 316`):** **`93.04%` (`93.16%` Bal)**.
    * **Selective Auto-Tagging (flagging uncertain side-view blocks for 1-tap review):** **`98.82%` @ `p >= 0.75` (`78.6%` of strokes)**, **`99.16%` @ `p >= 0.80` (`237/239` = `74.0%` of strokes!)**, and **`99.49%` @ `p >= 0.90` (`194/195` = `60.4%`)**.
* **Camera-Angle Takeaway for `99%` Full-Coverage Wing:** Achieving `99%` across *100%* of strokes (rather than `99.2%` on the `74%` confident strokes) requires moving from `OpenTTGames`'s fixed `90°` broadcast side camera to a **behind-baseline or `35°–45°` elevated rear-corner coaching tripod** (where the FH/BH axis runs left-to-right across pixels and players stay in-frame) plus feeding match-level handedness directly into `VideoMAE`.

---

## Entry 016 — Gap-Bridged Unlabeled Hit-Proposal Detector (Closing Oracle-Timestamp Critique)
**Date:** 2026-12-18 | **Code:** [gap_bridged_hit_detector.py](file:///z:/tischtennis/ml/src/tt_epv/vision/gap_bridged_hit_detector.py) | **Artifacts:** [gap_bridged_hit_detector_results.json](file:///z:/tischtennis/data/raw_samples/distilled_onnx/gap_bridged_hit_detector_results.json)

* **Motivation:** Entry 010's naive continuous-segment `v_x` reversal detector achieved only `6.2%` recall because player-body occlusion breaks 2D ball tracks right at contact (`gap = 10–30` frames) and ignores rally-opening serves (`only_post` flight after `>1.0 s` silence).
* **Pure Kinematic Physics Solution:** Split 2D ball tracks into monotonic-flight tracklets, solved for unobserved impact frames across occlusion gaps (`<= 85` frames) via exact linear trajectory intersection $t_{\text{hit}} = \text{clip}(((x_2 - x_1) + v_1 t_1 - v_2 t_2)/(v_1 - v_2), t_1, t_2)$, and detected rally-opening serves after `>120`-frame gaps (`serve_lead_frames = 16`, strictly calibrated on `train/game_1..5`).
* **Results (`±15` frames = `±125 ms`, zero labels):**
  * **Train (`game_1..5`, `N = 1,134`):** **`85.48%` F1** (`game_5 = 98.0%` prec / `87.5%` F1 / `100%` side acc).
  * **Unseen `test_1..7` (All `N = 323`):** **`54.18%` recall** (**`8.7×`** jump over naive `6.2%`!), **`78.83%` precision**, **`64.22%` F1**, **`99.43%` L/R side attribution (`174/175`)**, and **`2.0`-frame (`16.7 ms`) median timing error** (well inside our verified `±5`-frame `-0.72 pp` jitter tolerance!).
  * **Key Dataset Catch (`ball_data` Annotation Coverage):** Auditing `OpenTTGames` `ball_markup.json` revealed only **`202 / 323` (`62.5%`)** of `test_1..7` strokes even have *any* ball coordinates annotated within `±30` frames (`test_1 = 31/84`, `test_4 = 35/71`, `test_7 = 30/49`). On the **ball-tracked test subset (`N = 202`)**, our zero-label kinematic detector recovers **`85.15%` recall (`96.97%` Serve recall, `82.84%` in-play recall, `77.48%` precision, `81.13%` F1, `99.42%` L/R side attribution, `2.0`-frame = `16.7 ms` median timing error)** — proving continuous 2D ball tracking (`WASB`/`TrackNet`) slices unlabeled match video cleanly to `16.7 ms`. (`15/15` unit tests passing.)

---

## Entry 017 — Step 3i: Two-Player Joint Rally Context Transformer Ablation (Honest Negative Residual)
**Date:** 2026-12-18 | **Code:** [step3i_two_player_rally_context.py](file:///z:/tischtennis/ml/src/tt_epv/vision/step3i_two_player_rally_context.py) | **Artifacts:** [step3i_two_player_rally_context_results.json](file:///z:/tischtennis/data/raw_samples/distilled_onnx/step3i_two_player_rally_context_results.json)

* **Hypothesis Tested:** Does jointly labeling all strokes across BOTH players in a rally (`[opponent k-1 ↔ hitter k ↔ opponent k+1]` via a 3-seed 2-layer Bidirectional Masked-Rally Transformer on `222` training rallies) improve context-dependent `Flick`, `Block`, and `Lob/Smash` beyond Step 3h?
* **Empirical Findings (Unseen `test_1..7`, `67` rallies / `323` strokes):**
  * **Pure Masked Two-Player Context Alone (Hitter's own RGB & Pose 100% masked out):** **`64.71%` Tech-6 (`48.51%` Macro-F1)** — `+5.9 pp` stronger than `P_ball`-only (`58.82%`), proving opponent stroke sequences carry real tactical signal.
  * **Added Residual on Top of Step 3h 4-Stream (`alpha = 0` baseline: `78.95%` Tech-6, `92.57%` Wing, `73.37%` Joint-12):** Flat-to-slightly-negative (`78.64%` at fixed `alpha = 0.35`; `76.16%` at `game_4`-tuned `alpha = 1.0`, `Flick` flat `28.6%`, `Lob/Smash` `0.0%`, `Block` `-4.4 pp`).
  * **Bias-Variance Diagnosis:** Our physics-encoded 14-d `2D Ball Triad` (`in_vx`, `dt_prev`, `signed_depth`, `out_apex`) already captures the opponent's shot mechanically with near-zero variance, whereas a learned cross-player rally transformer fit on only `222` rallies across `4` training matches memorizes match-specific tactical habits (e.g., block vs. counter-loop preferences) that shift on unseen players. **Decision:** Keep **Step 3h** (Dual-Crop `VideoMAE` + `TemPose-TT v2` + `2D Ball Triad` + Calibrated Wrist-Gated Wing) as our locked production SOTA model.

---

## Entry 018 — Stage 4 v2 Refactor: FastAPI SOTA Backend, `C1–C8` Concept Bottleneck, 100-Case Grounding/Refusal Judge & 3-Tab Coaching UX
**Date:** 2026-12-18 | **Code:** [concept_bottleneck.py](file:///z:/tischtennis/ml/src/tt_epv/xai/concept_bottleneck.py), [grounding_refusal_judge.py](file:///z:/tischtennis/ml/src/tt_epv/xai/grounding_refusal_judge.py), [main.py](file:///z:/tischtennis/services/api/main.py), [export_stage4_sota_bundle.py](file:///z:/tischtennis/scripts/export_stage4_sota_bundle.py), [apps/web/src/](file:///z:/tischtennis/apps/web/src/) | **Artifacts:** [stage4_xai_judge_benchmark.json](file:///z:/tischtennis/data/raw_samples/distilled_onnx/stage4_xai_judge_benchmark.json), [sota_clips_manifest.json](file:///z:/tischtennis/apps/web/public/models/sota_clips_manifest.json)

* **Stage 3j Literature Grounding:** External audit ([stage3j-cross-view-multimodal-xai-and-vlm.md](file:///z:/tischtennis/docs/research-reviews/stage3j-cross-view-multimodal-xai-and-vlm.md)) confirmed unpublished novelty in unifying **Split Conformal Stroke Sets + Deterministic Biomechanical Concept Bottlenecks (`C1–C8`) + Deterministic Grounding & Refusal-Alignment Judge** (bridging the author's MSc thesis to multimodal sports CV) while staying 100% clean-room MIT/Apache-2.0/BSD-3.
* **Biomechanical Concept Bottleneck (`C1–C8`) Fidelity (Unseen `test_1..7`, `N = 323`):**
  * Using only `12` purely physical scalar concepts (depth, reaction time, ball speed/apex, torso lean, wrist rise/speed, court scale — zero pixels), a linear CBM achieves **`61.92%` Tech-6 (`94.4%` Serve F1)** and **`74.92%` Concept-to-SOTA Fidelity** against Step 3h, emitting transparent EN/DE physical reasons per stroke plus automatic Sensor-Visibility Refusal when `wrist_conf < 0.30` or `4`-corner homography/audio is absent.
* **100-Case Grounding & Refusal-Alignment Stress Benchmark (Paper Section 4.6):**
  * Tested 5 balanced 20-case scenarios (`clean_grounded`, `numeric_or_rpm_hallucination`, `low_sample_overconfidence (n < 5)`, `conformal_unhedged_ambiguity (>30% |C|>=2)`, `sensor_unavailable_hallucination`).
  * **Deterministic Judge Violation Detection:** **`100.0%` Precision, `100.0%` Recall, `100.0%` F1 (`80/80 TP, 0 FP, 20/20 TN, 0 FN`)**.
  * **Grounded Brief Generator (EN & DE):** **`100.0%` Pass Rate (`100/100`)**, **`0` ungrounded numeric claims** (unit tests caught and fixed two real NLP edge cases: decimal-point splitting on `60.0%`, `"Focus block"` colliding with stroke name `"block"`, and trailing `\b` blocking German inflections like `"mehrdeutige"` / `"Grenzschläge"`!).
* **FastAPI SOTA Backend & Refactored 3-Tab Stage 4 App:**
  * Built FastAPI backend (`services/api/main.py`) serving Step 3h SOTA clips (`/api/v1/sota/clips`), grounded EN/DE coaching briefs (`/api/v1/xai/brief`), live Judge sandbox (`/api/v1/xai/judge`), Apache-2.0 OpenCV 4-Corner ITTF Table Homography (`/api/v1/homography/calibrate`), and `LP-LoRA` Active-Learning JSON export (`/api/v1/active-learning/export`).
  * Refactored `apps/web` to fix all 3 user-testing pain points: (1) **True 1-Tap Live Paper Sheet** (10 stroke rows, giant `+Won` / `+UE` buttons), (2) **Step 3h SOTA Auto-Labeler** (`12` unseen clips, `C1–C8` XAI chips, 1-tap Conformal `{Loop, Block}` pills, 4-corner homography calibrator, `LP-LoRA` export, old `3.67 MB` ONNX tucked in collapsible comparison), (3) **Plain-English Coaching Summary** (3 plain cards + explicit refusal strip + collapsible Technical/ML & Live Judge drawer).
  * **Verification:** **`18 / 18` Python & FastAPI unit/integration tests passing**, **`tsc -b && vite build` passing (`9.71s`)**.

---

## Entry 019 — Stage 5: CHF 0/Month Cloud-Native Stack, Kubernetes `k3d` CI & Databricks Medallion Lakehouse
**Date:** 2026-12-20 | **Files:** [Dockerfile](file:///z:/tischtennis/services/api/Dockerfile), [docker-compose.yml](file:///z:/tischtennis/docker-compose.yml), [001_schema.sql](file:///z:/tischtennis/infra/sql/001_schema.sql), [main.tf](file:///z:/tischtennis/infra/terraform/main.tf), [Chart.yaml](file:///z:/tischtennis/infra/helm/tt-sota-api/Chart.yaml), [ci-cd.yml](file:///z:/tischtennis/.github/workflows/ci-cd.yml), [databricks.yml](file:///z:/tischtennis/databricks/databricks.yml), [test_stage5_infra.py](file:///z:/tischtennis/ml/tests/test_stage5_infra.py)

* **Containerized SOTA & XAI API (`services/api/Dockerfile`, `docker-compose.yml`):** Multi-stage Python 3.10-slim image running non-root (`appuser`) with `/health` `HEALTHCHECK`, `opencv-python-headless` (Apache-2.0), and local `postgres:16-alpine` compose stack.
* **Serverless Postgres Schema (`infra/sql/001_schema.sql`):** Relational DDL for Neon/Supabase free tier (`matches`, `homography_calibrations`, `stroke_events`, `active_learning_labels` for 50-stroke `LP-LoRA`, and `coaching_brief_audits`) with strict `CHECK` & FK constraints verified in SQLite.
* **Azure Container Apps IaC (`infra/terraform/`):** `switzerlandnorth` (Zurich) region, `min_replicas = 0` scale-to-zero (CHF 0/month idle), `ghcr.io` image pull, `/health` liveness/readiness probes, and `DATABASE_URL` secret binding.
* **Kubernetes Helm Chart & Ephemeral `k3d` CI/CD (`infra/helm/tt-sota-api/`, `.github/workflows/ci-cd.yml`):** 4-job pipeline running Python/XAI/infra tests, `apps/web` Vite build, an **ephemeral `k3d` Kubernetes cluster** deploying the Helm chart and verifying `/health` + `/api/v1/xai/judge` in-cluster, and `ghcr.io` publishing on `main`.
* **Databricks Free Edition Asset Bundle (`databricks/`):** Unity Catalog Medallion pipeline (`01_bronze_ingest.py` → `02_silver_features_and_epv.py` + MLflow governance metrics → `03_gold_coaching_marts.py` with Empirical-Bayes Beta(3,3) KPIs, `n < 5` refusal flags, and the Conformal Active-Learning review queue).
* **Verification:** **`22 / 22` automated tests passing** (`13.4s`) covering ML anti-leakage, ONNX WebGPU safety, `C1–C8` XAI, 100-case Judge stress benchmark, FastAPI endpoints, YAML parsing, SQLite DDL execution, Docker/Terraform security, and Databricks PySpark AST syntax.

---

## Entry 020 — Stage 6 Complete: Clean Deliverable Split (User/Engineering Docs, LaTeX Paper Draft & Interview Defense Guide)
**Date:** 2026-12-20 | **Deliverables:** [README.md](file:///z:/tischtennis/README.md), [USER_GUIDE.md](file:///z:/tischtennis/docs/USER_GUIDE.md), [main.tex](file:///z:/tischtennis/paper/main.tex), [references.bib](file:///z:/tischtennis/paper/references.bib), [INTERVIEW_DEFENSE.md](file:///z:/tischtennis/docs/INTERVIEW_DEFENSE.md)

* Split our living monograph cleanly into:
  1. **Portfolio Landing Page & Architecture Overview** ([README.md](file:///z:/tischtennis/README.md)),
  2. **Standalone Coach Field Manual & Cloud/Databricks Runbook** ([docs/USER_GUIDE.md](file:///z:/tischtennis/docs/USER_GUIDE.md)),
  3. **Condensed 2-Column Conference/Workshop LaTeX Paper & Verified BibTeX** ([paper/main.tex](file:///z:/tischtennis/paper/main.tex), [paper/references.bib](file:///z:/tischtennis/paper/references.bib)), and
  4. **Zurich ML & Data Engineering Interview Defense Guide** ([docs/INTERVIEW_DEFENSE.md](file:///z:/tischtennis/docs/INTERVIEW_DEFENSE.md)) with 90-second pitch and 10 technical Q&As.
* **Project Status:** Stages 1–6 **100% Complete & Verified** (`22/22` tests passing, `vite build` green, clean-room MIT/Apache-2.0/BSD-3). Ready for optional **Phase B** whenever Bruno records his 3–4 clap-synchronized club match sets (`90°` side + `40°` rear-corner).


---

## Entry 021 — Stage 7: Real DB Persistence, CI Docker Fix, Publication Figures & Clean Git Readiness (2026-12-20)

- **Dual-Backend Relational Persistence (`services/api/db.py` + `services/api/main.py`):**
  - Wired `infra/sql/001_schema.sql` into FastAPI startup via `lifespan`. Automatically uses PostgreSQL (`psycopg`) when `DATABASE_URL` starts with `postgresql://` / `postgres://`, and falls back to SQLite locally or in stateless CI containers (`k3d`).
  - `POST /api/v1/xai/brief` now persists every Grounding & Refusal Judge audit (`audit_id`); `POST /api/v1/active-learning/export` persists coach-confirmed labels (`persisted_rows`); `POST /api/v1/homography/calibrate` persists 4-corner ITTF homographies (`calibration_id`); added `GET /api/v1/audits`.
- **CI Docker Fix & Repo Hygiene:**
  - Copied `stage4_xai_judge_benchmark.json` (`2 KB`) into git-tracked `apps/web/public/models/stage4_xai_judge_benchmark.json` and updated `services/api/Dockerfile` (removing the gitignored `data/raw_samples/` reference that would have failed GitHub Actions `docker build`).
  - Added clean-room MIT `LICENSE` and `apps/web/vercel.json` (SPA rewrites + immutable cache headers for `/models/*` and `/samples/*`).
  - Un-ignored `apps/web/public/models/tt_stroke_student_fp32.onnx` (`3.67 MB`) for live Vercel demo and ignored `.pip_cache/` + `*.db`.
- **Reproducible Publication Figures (`scripts/generate_paper_figures.py`):**
  - Generated 3 vector PDF + 300-DPI PNG figures directly from verified JSON artifacts into `paper/figures/` and `docs/figures/`: `fig1_epv_ablation`, `fig2_vision_frontier_and_wing_forensics`, and `fig3_conformal_and_judge`.
  - Visually inspected all 3 PNGs, resolved x-tick/callout spacing, and embedded them into `paper/main.tex` and `README.md`.
- **Verification:**
  - `22/22` Python unit & integration tests passing (expanded `test_xai_and_api.py` covering SQLite persistence, `/api/v1/audits`, active-learning export, and tracked benchmark health payload).
  - `apps/web` `tsc -b && vite build` passing in `6.37 s` (`0` errors).
  - Local Git repository initialized on `main` with clean large-file audit (only `tt_stroke_student_fp32.onnx` at `3.67 MB` exceeds 2 MB).


---

## Entry 022 — Stage 8: GPU-First Full-Match `.mp4` Pipeline, Noisy-Gym Play-Zone Masking & 50-Stroke `LP-LoRA` (2026-12-20)

- **Design Decisions Locked (`/grill-me` + `/plan`):**
  - Local RTX 3090 Phase 1 (`localhost`, zero-copy local PC path for 20–45 min 3–5 GB recordings since phone hotspot provides PC internet) behind swappable `VideoAnalysisBackend` (Phase 2 `Modal`/`RunPod` serverless GPU adapter ready).
  - Multi-table gym spatial safety via 1-time **4-corner table click** (ITTF `3×3` homography + strict **Play-Zone mask** ignoring neighboring tables + visually-gated `>6 kHz` audio peaks).
  - Automatic rally grouping + winner pre-fill heuristic alongside 1-tap Conformal review, feeding a 1-command **50-stroke `LP-LoRA` + 50/50 source replay** club adaptation script (and teacher soft-target export for future Phase 3 phone/laptop distillation).
- **Implemented Modules:**
  - `ml/src/tt_epv/vision/gap_bridged_hit_detector.py`: Added FPS-invariant scaling (`fps=120.0 -> 60/30 fps`), homography-projected metric hit detection (`detect_gap_bridged_hits_metric` working on `40°` rear-corner and `90°` side views), and `group_hits_into_rallies(...)`.
  - `ml/src/tt_epv/vision/raw_video_pass1.py`: Constant-RAM streaming Pass 1 (`build_play_zone_mask`, `extract_highpass_audio_peaks`, `scan_active_rally_windows`, pluggable `BallTracker` with Day-1 `MaskedMotionKalmanTracker` + `WasbBallTracker` MIT adapter).
  - `ml/src/tt_epv/vision/gpu_match_pipeline.py`: Lazy-loaded RTX 3090 `Step3hGpuEngine` (fixed real-hardware `ViTPose` FP16 heatmap cast to FP32 before SciPy DARK post-processing) + `LightweightMockStrokeEngine` for CI; slim Docker API image stays PyTorch-free.
  - `ml/src/tt_epv/vision/lp_lora_club_adapt.py`: Pure-PyTorch `LoRALinear` rank-8 injection, Stage A linear-probe warmup -> Stage B LoRA + 50/50 OpenTTGames replay, exporting `<2 MB` adapter + `club_teacher_soft_targets.npz`.
  - `services/api/video_jobs.py` & `services/api/main.py`: Async single-worker GPU queue + `/api/v1/videos/{upload,register-local,playzone-preview,{job_id}/analyze,{job_id}/status,{job_id}/result,{job_id}/media/*}`.
  - `apps/web/src/components/VideoUploadCalibrator.tsx` + `VideoOnnxLab.tsx`: Interactive frame-0 `<canvas>` 4-corner table clicker with live green Play-Zone mask preview, zero-copy local path + file upload toggle, live stage progress bar, rally context pill, and `LP-LoRA` `X/50` club progress badge.
- **Verification:**
  - **26/26 Python tests passed** (`test_stage8_full_match_pipeline.py` verifying 60 fps oblique metric hits, 100% adjacent-table masking on synthetic two-table `.mp4`, full async API lifecycle, and `LP-LoRA` freeze/gradient checks).
  - **Real RTX 3090 End-to-End Smoke Test (`scripts/smoke_test_rtx3090_match.py`):** Passed on `NVIDIA GeForce RTX 3090` with **`1.57 GB` peak VRAM** across all 7 models (`FasterRCNN-MNv3` + `ViTPose-Base` + Dual-Crop `VideoMAE` + 3-seed `TemPose-TT v2`), **`9.57 s`** cold end-to-end runtime (including model load), calibrated `c5_zone: "Long_Middle"`, `c5_calibrated: true`.
  - **`apps/web` `tsc -b && vite build`:** Passed in `4.19 s` (`0` errors).


---

## Entry 023 — Stage 9: Live Vercel PWA, Fixed GitHub README & All-Green `k3d` Kubernetes + GHCR CI (2026-12-20)

- **Live Web App & Phone PWA (`https://tt-coach-ten.vercel.app/`):**
  - Added `apps/web/public/manifest.webmanifest`, `apps/web/public/icon.svg`, and offline-first network-first `apps/web/public/sw.js` (caching app shell + `tt4d_epv_priors.json` + `sota_clips_manifest.json` for offline gym Tab 1 tallying without intercepting `/api/`).
  - Live browser verification confirmed `0` console errors, `/manifest.webmanifest` HTTP 200, Tab 1 demo match & tile expansion, Tab 2 12 unseen Step 3h clips + Conformal pills, and Tab 3 3-card Grounded Coaching Brief in EN & DE.
- **GitHub Repo Polish & Overleaf Bundle:**
  - Replaced all local `file:///z:/tischtennis/...` links in `README.md` with clean relative GitHub paths and added Live Demo, CI/CD & `k3d`, and MIT badges.
  - Added `*.tsbuildinfo` to `.gitignore` and removed `apps/web/tsconfig.tsbuildinfo` from Git tracking.
  - Added `scripts/package_overleaf_bundle.py` -> packaged `92.0 KB` verified Overleaf bundle (`main.tex` + `references.bib` + 3 vector PDF figures) at `Z:\tischtennis\.tmp\tt_coach_overleaf.zip`.
- **CI/CD & Ephemeral `k3d` Kubernetes Hardening (All 4 Jobs Green — Run #5, `57c7b1d`, `3m 10s`):**
  - Removed unnecessary `distill_videomae_to_mobile` (`torch`) import from `grounding_refusal_judge.py` so slim API container & CI tests run cleanly without PyTorch (`7/7` in `0.10 s`).
  - Added `libglib2.0-0` and `--uid 1000` to `services/api/Dockerfile` (matching Helm `runAsUser: 1000`).
  - Replaced stale `AbsaOSS/k3d-action@v2` with official `k3d` installer script, added 25s readiness retry loop + cleanup trap around `kubectl port-forward`, and lowercased GHCR image tag (`ghcr.io/brunokreiner/tt-coach-api:latest`).
  - Final Run #5 verified green across `ml-and-api-tests` (`21s`), `web-build` (`19s`), `k3d-helm-smoke-test` (`1m 28s`), and `publish-ghcr` (`49s`).
