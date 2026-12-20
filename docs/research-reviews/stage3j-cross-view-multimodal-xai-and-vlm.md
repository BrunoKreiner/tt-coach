# Stage 3j Research Review: Cross-View Multi-Angle Generalization, Audio-Visual Pre-Processing & Grounded Coaching XAI (2023–2026)

**Project Grounding:** [monograph-tactical-epv-and-stroke-recognition.md](file:///z:/tischtennis/docs/monograph-tactical-epv-and-stroke-recognition.md) · [lab-notebook.md](file:///z:/tischtennis/docs/lab-notebook.md) (Entries 001–017) · [stage3f-cross-sport-sota-and-monograph-audit.md](file:///z:/tischtennis/docs/research-reviews/stage3f-cross-sport-sota-and-monograph-audit.md)  
**Review Date:** 2026-12-18  
**Target Milestones:** Section 4.5 (*Real-World Multi-Angle Field Validation*) + Stage 4 Interactive Explainable Coaching App & LinkedIn Video Showcase  
**Clean-Room Licensing Policy:** **MIT / Apache-2.0 / BSD-3 / ISC ONLY** — zero `GPL-3.0` code and explicit separation of **code licenses vs. non-commercial pretrained-weight/dataset licenses** (`SMPL`, `SMPL-X`, `Human3.6M`, `AMASS`).

---

## Citation Hygiene Legend (Mandatory)

Every factual claim, literature result, arXiv ID, and software license in this report is explicitly tagged:
* **`[V-PDF]`** — Verified directly against local primary project files, source code, or verbatim repository/JSON results in `z:\tischtennis\`.
* **`[V-ABS]`** — Verified via live web search against indexed publisher pages, arXiv abstracts, or official GitHub repository metadata during this session (download primary PDFs before final camera-ready submission).
* **`[K]`** — Recalled from prior training knowledge without direct live verification this session (flagged explicitly for verification before citation).
* **`[H]`** — Analytical engineering hypothesis, experimental design proposal, or quantitative extrapolation to validate empirically.

---

## Executive Snapshot: Locked Step 3h Baseline & Why Stage 3j Matters

Before recommending any new modality or model, every decision below is anchored to our verified **Step 3h** locked baseline (`Extended OpenTTGames`, 12 videos / 1,457 strokes, `90°` broadcast side view, strict 3-way match-disjoint split: 4 train `961` / 1 val `game_4` `173` / 7 unseen test `323`) `[V-PDF]`:

* **4-Stream Dual-Crop SOTA (`VideoMAE Full-Table` + `VideoMAE Player-Zoom` + 3-seed `ViTPose-Base TemPose-TT v2` with unsupervised handedness + `14-d 2D Ball Triad` + leak-free `game_4` scalar temperature calibration `T_pose=1.29, T_zoom=0.77, T_full=0.92` & `wrist_conf` gating):** `[V-PDF]`
  * `Serve vs. Non-Serve`: **`99.7%` Acc / `99.2%` F1** (`100.0%` in Step 3g 3-stream) `[V-PDF]`
  * `FH / BH Wing`: **`92.6%` overall (`92.75%` Bal) / `93.0%` visible-player (`wConf >= 0.30`, `N = 316`) / `99.2%` (`237/239`) on the `74.0%` confident strokes (`p >= 0.80`)** `[V-PDF]`
  * `Coarse 3-Way (Serve / Control / Attack)`: **`86.4%`** | `Fine Tech-6`: **`79.9%`** (`Block` F1 `72.2%`, `Loop` F1 `82.3%`) | `Joint-12`: **`73.4%`** `[V-PDF]`
  * `Split Conformal SCP 90%`: **`71.8%` singleton auto-tags at `1.45` avg labels** (and `APS 90%` guarantees `>=95%` coverage even on rare `Flick`/`Lob`) `[V-PDF]`
  * `Gap-Bridged Unlabeled Hit Detector` (Entry 016): **`85.2%` recall / `97.0%` serve recall / `81.1%` F1 / `99.4%` L/R side acc / `2.0`-frame (`16.7 ms`) median error** on ball-tracked test strokes (`N = 202`) `[V-PDF]`
  * `1-Set End-to-End Runtime`: **`~39–54 s`** per 85-stroke set on RTX 3090 (inside the 60-second ITTF break) `[V-PDF]`
* **Negative Ablation Proof of Data Bottleneck (Step 3i, Entry 017):** A 2-layer cross-player rally transformer trained on `222` rallies across `4` training matches scored `78.6%` vs. Step 3h's `79.9%` (`Flick` `32` train clips, `Lob/Smash` `13` train clips), confirming we are **data- and viewpoint-bound** on `OpenTTGames`, not sequence-capacity bound `[V-PDF]`.
* **Existing Stage 4 XAI Hook (Entry 012):** Tab 3 (`MatchReportBridge`) already implements a deterministic **Faithfulness-Checked Coach Brief** (`Verified:` numeric tags, `Refusal Alignment` abstention when `n < 3`, `EN ↔ DE`, `varia-chi` JSON export) `[V-PDF]`, providing an immediate host for our upgraded Concept Bottleneck + Conformal Grounded Coaching Judge.

---

## Deliverable 1 — Cross-View / Multi-Angle Generalization for Amateur Smartphone Video

Amateur coaches film from arbitrary tripod setups: `0°` behind-baseline, `35°–45°` elevated rear-corner (our recommended setup from Monograph §5.5.1 `[V-PDF]`), or `90°` side view. A `VideoMAE` backbone fine-tuned solely on `OpenTTGames`'s `90°` broadcast side view—and a `TemPose-TT v2` transformer trained on raw 2D camera-plane `(x, y)` keypoints—will experience severe viewpoint shift under a $45^\circ\text{–}90^\circ$ camera rotation `[H]`.

### 1.1 Literature & Dual-Layer License Audit (2023–2026)

A critical trap in 3D human pose lifting is **code-vs.-weights license contamination**: repositories frequently publish *code* under permissive `MIT` or `Apache-2.0`, while their *pretrained checkpoints* were supervised by **`Human3.6M`** (strict non-commercial academic EULA) or **`SMPL` / `SMPL-X` / `AMASS`** (Max Planck / Meshcapade non-commercial scientific license, which explicitly prohibits using SMPL-supervised weights or data in commercial pipelines without a paid license) `[V-ABS]`.

| Framework / Paper | Venue / Year | Method & Cross-View Behavior | Repo Code License | Pretrained Weights / Body-Model Trap Audit | Clean-Room Commercial Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`MotionBERT`** (`Walter0807/MotionBERT`, Zhu et al., `arXiv:2210.13690`) `[V-ABS]` | *ICCV 2023* `[V-ABS]` | Dual-stream Spatio-Temporal Transformer (`DSTformer`) pretrained on 2D→3D lifting. Reaches **`97.2%` Cross-View (`X-View`)** & `93.0%` Cross-Subject on `NTU RGB+D 60` `[V-ABS]`. | **Apache-2.0** `[V-ABS]` | **⚠️ WEIGHTS TRAP:** Standard 3D lifting/mesh checkpoints train on **`Human3.6M` + `AMASS`/`SMPL`** (non-commercial research licenses) `[V-ABS]`. | **Academic Paper ONLY** unless weights are retrained on permissive synthetic/mocap data `[H]`. |
| **`MotionAGFormer`** (`TaatiTeam/MotionAGFormer`) `[V-ABS]` | *WACV 2024* `[V-ABS]` | Parallel Transformer + GCN (`AGFormer`) blocks lifting 2D→3D skeletons efficiently `[V-ABS]`. | **Apache-2.0** `[V-ABS]` | **⚠️ WEIGHTS TRAP:** Pretrained checkpoints trained on **`Human3.6M`** / `MPI-INF-3DHP` (non-commercial EULAs) `[V-ABS]` + `[K]`. | **Academic Paper ONLY** for released weights `[H]`. |
| **`PoseFormerV2`** (`QitaoZhao/PoseFormerV2`) `[V-ABS]` | *CVPR 2023* `[V-ABS]` | Frequency-domain (DCT) temporal skeleton lifting; robust to 2D detector noise `[V-ABS]`. | **MIT** `[V-ABS]` | **⚠️ WEIGHTS TRAP:** Standard weights trained on **`Human3.6M`** (non-commercial) `[V-ABS]` + `[K]`. | **Academic Paper ONLY** for released weights `[H]`. |
| **`D3DP`** (`paTRICK-swk/D3DP`) `[V-ABS]` | *ICCV 2023* `[V-ABS]` | Diffusion-based multi-hypothesis 2D→3D pose lifting `[V-ABS]`. | **MIT** `[V-ABS]` | **⚠️ WEIGHTS TRAP:** `Human3.6M` pretrained weights + slower multi-step diffusion sampling `[V-ABS]` + `[K]`. | **Skip** (non-commercial weights + latency overhead) `[H]`. |
| **`WHAM`** (`yohanshin/WHAM`, Shin et al.) `[V-ABS]` | *CVPR 2024* `[V-ABS]` | World-grounded 3D human mesh + camera SLAM (`DPVO`) `[V-ABS]`. | **MIT** `[V-ABS]` | **🚫 HARD SMPL TRAP:** Directly outputs **`SMPL`** parameters (`MPG` non-commercial license; commercial use requires Meshcapade license) `[V-ABS]`. | **Avoid** for any clean-room commercial/portfolio app `[V-ABS]`. |
| **`MediaPipe Pose Landmarker`** (`pose_world_landmarks`, Google) `[V-ABS]` | *Production 2023–2026* `[V-ABS]` | Direct 2D + **pelvis-centered metric 3D `world_landmarks`** (`33` joints, real-time CPU/WebGPU/JS + Python) `[V-ABS]`. | **Apache-2.0** `[V-ABS]` | **✅ CLEAN-ROOM SAFE:** Official Apache-2.0 runtime + `.task` model bundles explicitly cleared for commercial/closed-source deployment (check individual model card attribution) `[V-ABS]`. | **#1 Production Choice** for zero-license-risk 3D body-frame lifting & browser/Python parity `[H]`. |
| **`RTMW3D` / `MMPose`** (OpenMMLab) `[V-ABS]` | *2024–2025* `[V-ABS]` | Real-time whole-body 2D/3D pose estimation (`SimCC`-style) `[V-ABS]` + `[K]`. | **Apache-2.0** `[V-ABS]` | **⚠️ CHECK WEIGHT CARD:** Core OpenMMLab code & many weights are Apache-2.0 `[V-ABS]`, but verify whether a specific 3D checkpoint includes `H36M`/`UBody` non-commercial subsets before commercial shipping `[H]`. | **Strong Research Candidate**; verify checkpoint provenance before commercial app bundling `[H]`. |
| **`BST` (Badminton Stroke-type Transformer)** (Chang, *CVPRW 2026* `[V-ABS]`) & **`PoseConv3D`** `[V-ABS]` | *CVPRW 2024–2026* `[V-ABS]` | `BST` fuses 2D skeleton + shuttle + court lines across `ShuttleSet`, `BadmintonDB`, `TenniSet` `[V-ABS]`. Crucially, `BST-3` **drops from `76.95%` (2D pose) to `75.60%` (3D pose)** on single-view broadcast `[V-PDF]`/`[V-ABS]`. | `BST`: verify repo `LICENSE` `[V-PDF]`; `PoseConv3D`: Apache-2.0 (`MMAction2`) `[K]` | `BST` validates our `DQ1` monocular 3D noise dip on same-view data; `PoseConv3D` uses 3D heatmap volumes for cross-view robustness `[V-ABS]`. | **Architectural Reference** (keep clean-room `TemPose-TT` MIT implementation) `[H]`. |
| **`AthletePose3D`** (*CVPR 2025*) & **`3DPCNet`** `[V-ABS]` | *2024–2025* `[V-ABS]` | Athletic high-acceleration 3D pose benchmark (`AthletePose3D`) + deterministic torso-plane canonicalization (`3DPCNet`: pelvis origin + shoulder/hip plane alignment) `[V-ABS]`. | Check repo `LICENSE` `[H]` | Directly highlights that standard lab lifters struggle on high-acceleration athletic motions unless pelvis-centered and shoulder-aligned `[V-ABS]`. | **Mathematical Reference** for our canonical body-frame transform `[H]`. |

### 1.2 Can Body-Centered 3D Pose Lifting Generalize Zero-Shot (`90°` Side → `0° / 40°` Rear)?

**Mathematical Formulation (Deterministic Clean-Room Body-Frame Canonicalization):** `[V-ABS]` + `[H]`  
Given 3D joint positions $\mathbf{J}_t \in \mathbb{R}^{J \times 3}$ at frame $t$ (from Apache-2.0 `MediaPipe pose_world_landmarks` or an academic 2D→3D lifter like `MotionBERT` for paper-only ablations):
1. **Pelvis Origin:** $\mathbf{p}_t = \frac{1}{2}(\mathbf{J}_{t,\text{L-hip}} + \mathbf{J}_{t,\text{R-hip}})$, setting $\tilde{\mathbf{J}}_t = \mathbf{J}_t - \mathbf{p}_t$ `[V-ABS]`.
2. **Anatomical Torso Basis (Gram-Schmidt Orthonormalization):**
   * Lateral shoulder axis: $\mathbf{u}_x = \mathbf{J}_{t,\text{R-sh}} - \mathbf{J}_{t,\text{L-sh}}$, $\hat{\mathbf{e}}_x = \mathbf{u}_x / \|\mathbf{u}_x\|$ `[H]`.
   * Spine upward axis: $\mathbf{u}_y = \frac{1}{2}(\mathbf{J}_{t,\text{L-sh}} + \mathbf{J}_{t,\text{R-sh}}) - \mathbf{p}_t$; orthogonalize $\mathbf{v}_y = \mathbf{u}_y - (\mathbf{u}_y \cdot \hat{\mathbf{e}}_x)\hat{\mathbf{e}}_x$, $\hat{\mathbf{e}}_y = \mathbf{v}_y / \|\mathbf{v}_y\|$ `[H]`.
   * Chest-facing forward axis: $\hat{\mathbf{e}}_z = \hat{\mathbf{e}}_x \times \hat{\mathbf{e}}_y$ `[H]`.
3. **Canonical Frame Projection & Scale Normalization:** Rotate every joint by $R_t = [\hat{\mathbf{e}}_x, \hat{\mathbf{e}}_y, \hat{\mathbf{e}}_z]^\top$ and divide by torso height $\|\mathbf{u}_y\|$ (or clip-median torso length to avoid per-frame jitter): $\mathbf{J}^{\text{canon}}_t = \frac{1}{s_{\text{torso}}} R_t (\mathbf{J}_t - \mathbf{p}_t)$ `[H]`.
   * *Crucial Table-Tennis Tip:* Anchor $R_{\text{ref}}$ at a **clip-level reference frame** (e.g., ready stance at $t_{\text{hit}} - 200\text{ ms}$, or median torso orientation across the 16 frames) rather than re-rotating independently on every frame—otherwise **torso hip-shoulder rotation itself** (the primary power-generation discriminator between a Forehand `Loop` and a passive `Block`!) gets mathematically erased! `[H]`

**Honest Zero-Shot Verdict (`90°` Side → `0° / 40°` Rear):** `[H]`
* **For `FH / BH Wing` — YES, High Zero-Shot Transfer (`~80%–90%+` expected):** In canonical body coordinates, once the player's dominant hand $h \in \{\text{R}, \text{L}\}$ is known (via our already-proven Entry 013 unsupervised match-level wrist-speed detector `[V-PDF]`), **Forehand vs. Backhand reduces to a simple sign/trajectory invariant**: whether the dominant wrist strikes on the *dominant-shoulder side* ($x_{\text{wrist}}^{\text{canon}} \cdot s_{\text{hand}} > 0$) vs. across the chest/non-dominant side ($x_{\text{wrist}}^{\text{canon}} \cdot s_{\text{hand}} < 0$), plus elbow-to-torso clearance! Because `MediaPipe` / `MotionBERT` lifts `40°` rear-corner views with *far less* depth self-occlusion than `90°` side views, zero-shot Wing transfer via canonical 3D is genuinely strong `[H]`.
* **For `Fine Tech-6` — PARTIAL Zero-Shot Transfer (`~60%–70%` expected), Bounded by Source-View Depth Noise:** Two honest caveats apply `[H]`:
  1. *Source-view lifting bottleneck:* Lifting `OpenTTGames` (`90°` side view) to 3D still inherits side-view depth ambiguity on the far arm during training, AND monocular 3D lifting adds depth noise (`BST-3` dropped `-1.35 pp` on same-view 3D vs. 2D `[V-PDF]`/`[V-ABS]`; our `DQ1` `TT4D` ablation showed raw 3D noise hurts precision `[V-PDF]`).
  2. *Missing table context:* Body-centered 3D pose strips away where the contact occurs relative to the table endline (`Flick`/`Push` over-table vs. `Loop` behind-endline)—which is *precisely* why it must be paired with **Table-Homography Canonicalization** below! `[H]`

### 1.3 Table-Homography Canonicalization into Universal ITTF `(2.74 m × 1.525 m)` Coordinates

Unlike 3D pose lifters, planar projective homography $H \in \mathbb{R}^{3 \times 3}$ mapping 4 table corners to the universal ITTF table plane $(X, Y) \in [-1.37, +1.37]\text{ m} \times [-0.7625, +0.7625]\text{ m}$ requires **zero neural network weights**, runs in **$< 0.1\text{ ms}$**, is **100% Apache-2.0 / MIT**, and generalizes identically across `0°`, `40°`, and `90°` elevated tripods `[V-ABS]` + `[H]`.

* **Clean-Room Open-Source Audit:**
  * **`OpenCV` (`cv2.getPerspectiveTransform`, `cv2.findHomography`, `cv2.solvePnP`)** — **Apache-2.0** (`>=4.5`) `[K]`. Gold standard for exact metric projection and optional monocular camera pose (`PnP` using 4 table corners + 2 net-post tops = 6 non-coplanar 3D ITTF landmarks, height $0.1525\text{ m}$ above the $0.76\text{ m}$ table!) `[H]`.
  * **`orientpine/pingpong-vision`** — **MIT License** `[V-ABS]`. Practical browser/Python workflow where the user taps 4 rough table corners and local edge-fitting auto-snaps them to the white ITTF table border `[V-ABS]`.
  * **`TT3D` (`cogsys-tuebingen.github.io/tt3d`, Gossard et al., CVPRW 2025)** — Automatic table segmentation + edge intersection + focal-length PnP reprojection minimization `[V-ABS]`. Verify repository `LICENSE` file before borrowing code; algorithm itself is standard textbook geometry `[V-ABS]` + `[H]`.
  * **🚫 License Hazard — `KieDani/UpliftingTableTennis` (WACV 2026):** Automated table keypoint + PnP calibration is **`GPL-3.0`** `[V-PDF]`/`[V-ABS]` — **never import or copy** into our MIT codebase!
* **Why 4-Corner Homography Is a Massive Multiplier for *Both* Vision and EPV:** `[H]`
  1. **View-Invariant Ball Triad:** Our Step 3e/3h `14-d 2D Ball Triad` currently estimates table span from raw pixel `x` quantiles (`[p10, p90]`), which only works at `90°` side view `[V-PDF]`. Applying `H` transforms *every* ball bounce and projected foot position into universal ITTF meters `(X_m, Y_m)`, making contact depth `d_k` (over-table vs. behind-endline), rally speed (m/s), and `3x3` bounce zone (`Short/Mid/Long × FH/Mid/BH`) **100% camera-angle invariant**!
  2. **Closes the Loop to Stage 2b (`TT4D` EPV):** On `OpenTTGames` `90°` side view, `EPV` failed because lateral width `Y_m` was invisible (Entry 004 `[V-PDF]`). On a `35°–45°` rear-corner smartphone tripod + 4-corner homography, our **Stage 2b `F2 + Pose` `EPV` model** (`3x3` table zones + frame timing + player court distance, `ECE = 3.13%`) runs *live* on real club matches! `[H]`

### 1.4 Few-Shot Cross-View Adaptation (`50–100` Club Strokes): Highest-ROI Recipe Without Catastrophic Forgetting

Suppose the author records a new `40°` rear-corner club match and labels just **`50–100` strokes** selected via **Active Learning**. How should we adapt `VideoMAE Player-Zoom` (`86.2M`) + `TemPose-TT v2` (`0.28M`) without destroying `OpenTTGames` knowledge?

| Adaptation Strategy | Params Updated | Catastrophic Forgetting Risk (at `N = 50–100`) | Viewpoint Shift Recovery (`90° → 40°`) | Empirical / Literature Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **1. Unsupervised Test-Time Adaptation (`ViTTA`, CVPR 2023 `[V-ABS]`)** | Norm stats / online alignment (`0` labels) | Very Low | Low–Moderate (`+2–5 pp` arena/lighting shift; **cannot fix $50^\circ$ geometric rotation** alone `[H]`) | Good zero-label baseline for `90° → 90°` club lighting shift; insufficient for `90° → 40°` `[H]`. |
| **2. Linear Probing (`LP`)** | Classifier head only (`~9K` params) | **Zero** `[V-ABS]` | Moderate (backbone patch tokens still expect `90°` side-view kinematics `[H]`) | Safe floor; **must** be Stage 1 of any adaptation (`LP-FT`, Kumar et al., ICLR 2022 `[V-ABS]`). |
| **3. Full Fine-Tuning (`FT`)** | All top 6 blocks (`~43M` params) | **Severe** (distorts pretrained features & overfits `50` clips `[V-ABS]`) | High in-session, collapses on unseen players `[H]` | **Skip** at `N = 50–100` `[V-ABS]`. |
| **4. `LP-LoRA + Source Replay` (Recommended Highest-ROI Recipe `[H]`)** | Linear head (`Stage 1`) → **Rank `r=4–8` LoRA on `Q, V` projections of top 4–6 `VideoMAE` blocks** (`~0.3M` params, `<0.4%`) + **`50/50` mixed batches** with `OpenTTGames` (`Stage 2`) | **Very Low** (head pre-settled per `LP-FT` `[V-ABS]`; LoRA bounds drift `[V-ABS]`; source replay prevents forgetting `90°` `[H]`) | **Highest** (`VideoMAE` adapts spatial attention to `40°` arm geometry while keeping `SSv2` + `OpenTTGames` motion priors `[H]`) | **Winner for `VideoMAE Player-Zoom`** (Apache-2.0 `peft` or 30 lines clean PyTorch MIT `[H]`). |
| **5. `TemPose-TT` Canonical-3D + Temperature Recalibration** | Full `TemPose-TT` (`0.28M`) fine-tuned with **50/50 replay** + scalar temperature `T` refit | Very Low (`0.28M` params) | **Very High** once inputs are body-centered 3D + homography metric ball features `[H]` | **Winner for Skeleton + Ball Streams**; fastest adaptation (`< 30 s` on RTX 3090) `[H]`. |

> [!TIP]
> **Built-In Conformal Active Learning Loop (Zero Extra Machinery!):** Instead of randomly labeling 50 club strokes, run zero-shot inference on the club video and query the coach to label the **`50` strokes with the largest Conformal Set Size (`|C| >= 2`) or highest Wing entropy** (capped at $\le 15$ per predicted coarse bucket to guarantee rare `Flick`/`Block` coverage) `[H]`. Because our Stage 4 UI *already* exposes 1-tap Conformal review pills (Entry 012 `[V-PDF]`), **the coach naturally produces the 50-stroke adaptation set simply by correcting uncertain shots during normal match review!** `[H]`

---

## Deliverable 2 — High-ROI Multi-Channel Pre-Processing & Fusion (Audio, Motion, MoE)

On real `1080p` smartphone `.mp4` footage (`60–120 fps` with `44.1/48 kHz` audio), adding extra channels is only worthwhile if they inject **orthogonal physical information** rather than high-dimensional overfitting noise on `N < 2,000` clips.

### 2.1 Audio-Visual Impact Fusion in Racket Sports (2020–2026)

Table tennis has one of the cleanest acoustic-physics signatures in all sports:
* **Micro-Transient Physics:** Unlike tennis (ball-string impact `~5 ms`), table tennis ball-racket and ball-table impacts last only **`1.3–1.8 ms`** and concentrate sharp energy around **`~11 kHz`** (cleanly separable from human speech and gym murmur via a `>10 kHz` 5th-order Butterworth high-pass filter) `[V-ABS]`.
* **Landmark Benchmark — `TT Sounds` (`arXiv:2409.11760`, Gossard, Schmalzl, Ziegler & Zell, Univ. of Tübingen / Sony AI, `cogsys-tuebingen/tt_sounds`, CC BY-SA 4.0 paper `[V-ABS]`):**
  * **Dataset:** `3,396` bounce/impact audio samples across `10` racket/rubber configurations `[V-ABS]`.
  * **Pipeline:** High-frequency energy peak onset detector (`44.1 kHz`) → short **`15 ms` (`661`-sample) 64-band log-Mel spectrogram** → lightweight 2D CNN (**`4.2 ± 1.1 ms` inference latency**, real-time CPU!) `[V-ABS]`.
  * **Verified Capabilities:** Millisecond-accurate onset localization, surface classification (**racket vs. table vs. floor**), and **audio-only spin discrimination**: **`~96%` No-spin**, **`~87%` Backspin**, and **`~78%` Topspin** (topspin/backspin both elevate high-frequency brush energy relative to flat no-spin impacts, with main confusion between topspin and backspin rather than flat vs. spin!) `[V-ABS]`.
* **Complementary Cross-Sport Audio Literature:**
  * **Tennis Acoustic Impact & Timing (2024–2026):** Acoustic onset detection exceeds `>92%–95%` F1 for racket/ground impact rhythm, and 2026 multi-expert CNNs localize sweet-spot impact regions from single-channel audio `[V-ABS]`.
  * **SoccerNet `ASTRA` (Xarles et al., 2023–2024):** Demonstrated that fusing audio log-Mel spectrograms with visual encoders sharpens temporal action spotting under occlusion `[V-PDF]`/`[V-ABS]`.
* **Pretrained Audio Foundation Models vs. Lightweight 2D CNN (`44.1/48 kHz`):**
  * **`PANNs`** (`qiuqiangkong/panns_inference`, **MIT**; Zenodo weights CC-BY-4.0), **`AST`** (`YuanGongND/ast`, **BSD-3-Clause**), and **`BEATs`** (`microsoft/unilm/beats`, **MIT**) `[V-ABS]` are all license-safe, **HOWEVER** they downsample input audio to `16–32 kHz` (`8–16 kHz` Nyquist) and use `~10 s` AudioSet context windows—losing or smearing the crisp **`1.5 ms`, `8–16 kHz`** celluloid/ABS table tennis micro-transient! `[H]`
  * **Engineering Verdict:** Skip heavy `86M`-param `AST`/`BEATs` on `N < 2,000` clips. Use **`scipy.signal` (BSD-3) / `librosa` (ISC) high-pass (`>6 kHz`) spectral-flux onset detection (`< 0.5 s` per 5-min set on CPU)** + a **compact 3-layer 2D CNN (or handcrafted spectral centroid / high-to-low band energy ratio / decay time) on `[t_hit - 50 ms, t_hit + 100 ms]` `48 kHz` log-Mel patches** `[V-ABS]` + `[H]`:
    1. **Hit-Timestamp Spotting Under Occlusion (Massive ROI):** Directly patches Entry 016's #1 remaining failure mode (player body occluding the ball during serve toss or backhand close-table contact) to **`±1` video frame (`~8 ms`)** `[V-PDF]` + `[H]`.
    2. **Multi-Table Club Gym Crosstalk Mitigation (Mandatory!):** In an amateur club hall with 6–10 adjacent tables, raw audio triggers false peaks from neighboring tables `[V-PDF]`. **Always gate audio peaks with a visual spatio-temporal window** (ball track reversal within `±15` frames OR active-player wrist peak-acceleration within `±10` frames + stereo/amplitude prominence relative to local rally RMS) `[H]`.
    3. **Brush (`Loop` / `Chiquita Flick`) vs. Flat (`Block` / `Smash`) & Table Bounce Separation (High ROI):** Directly targets our #1 remaining Tech-6 error mode (`45.5%` of all Step 3g/3h Tech-6 errors are `Loop ↔ Block` boundary swaps `[V-PDF]`). Even 3 simple physics features—(a) **wood-resonance low-mid peak (`1–4 kHz`)** (loud hollow "tock" on flat `Block`/`Smash`), (b) **rubber-brush high-frequency ratio (`6–16 kHz / 1–4 kHz`)** (hiss/brush on `Loop`/`Flick`), and (c) **exact double-click rhythm** (`racket_hit → table_bounce` interval) — add genuinely orthogonal physical information that `RGB` and `Pose` cannot see! `[V-ABS]` + `[H]`
    * *(Note on `OpenTTGames`: `OpenTTGames` broadcast clips either lack clean court audio or have commentary/music; audio fusion is therefore engineered and benchmarked primarily on our **real smartphone club dataset** in Deliverable 4! `[H]`)*

### 2.2 Visual Pre-Processing Channels in Low-Data Regimes (`N < 2,000` Clips)

| Pre-Processing Channel | New Physical Signal Beyond RGB + 2D Pose? | Low-Data (`N < 2,000`) Behavior & Literature Evidence | Compute Cost (per 85-Stroke Set) | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **1. Multi-Scale Dual-Crop (`Full-Table` + `Player-Zoom`)** | **Yes** — decouples table-edge geometry (`Flick`/`Push` vs. `Loop`) from sub-pixel wrist/racket orientation (`Block`/`Wing`) `[V-PDF]`. | **Already empirically proven in Step 3h:** `Player-Zoom` jumped standalone Tech-6 by **`+5.57 pp`** (`72.1% -> 77.7%`) and Wing by **`+3.7 pp`** (`86.7% -> 90.4%`); 4-stream reached `79.9%` `[V-PDF]`. | `+6.4 s` GPU (`25.7 s` total) `[V-PDF]` | **KEEP (Locked SOTA Winner)** `[V-PDF]` |
| **2. Dense Optical Flow (`RAFT` / `Farnebäck` / `TV-L1`)** | Partial — velocity fields already largely captured by `VideoMAE` (`SSv2` motion-pretrained) + `ViTPose` joint velocities + `Ball Triad` `[H]`. | `TTStroke-21` reached `90.7–91.4%` with RGB+Flow on clean student drills `[V-PDF]`/`[V-ABS]`, **but** on unconstrained 60–120 fps match play, fast 40mm balls & thin rackets cause severe optical-flow motion-blur/aperture breakdown, and a separate flow CNN doubles overfitting surface on 4–10 matches `[H]`. | Heavy (`+25–60 s` GPU for RAFT per set) `[H]` | **SKIP** — poor accuracy-per-second ROI vs. `Player-Zoom` + `Pose` + `Audio` `[H]`. |
| **3. Frame-Difference (`RGB-Diff`: `I_{t+1} - I_t`)** | Minimal for `VideoMAE` (which already computes temporal tubelet differences internally `[H]`), **moderate** for lightweight edge CNNs or tiny far-player broadcasts `[V-ABS]`. | Helps compact classical/CNN baselines in ultra-low-resolution far-view broadcasts (`~30 px` players `[V-ABS]`), but adds negligible gain over `VideoMAE Player-Zoom` + `TemPose-TT` `[H]`. | `< 0.5 s` CPU `[H]` | **SKIP for GPU SOTA** (only useful as a cheap motion-energy mask to gate club audio peaks `[H]`). |
| **4. Racket-Head ROI & Articulated Racket Pose (`RacketVision`, AAAI 2026 Oral, `arXiv:2511.17045` `[V-ABS]`)** | **High theoretically** (blade tilt angle separates topspin vs. backspin push vs. flat block `[V-ABS]`), **fragile practically** at 60 fps (`16.7 ms` shutter blur smears a `15 cm` blade `[H]`). | `RacketVision` (Dong et al., AAAI 2026) explicitly warns that **naively concatenating racket/skeleton trajectories with visual streams degrades performance in low-data or noisy settings**, requiring Cross-Attention and large-scale articulated racket labels `[V-ABS]`. | `+10–15 s` GPU + requires training/running a dedicated racket keypoint detector `[H]` | **DEFER to Stage 5** — `Player-Zoom 224×224` already shows the racket inside the crop without detector failure cascades `[H]`. |

### 2.3 Learned Neural `MoE` vs. Visibility/Uncertainty-Gated Log-Opinion Pooling (`N < 2,000`)

Recent 2023–2025 multimodal MoE research (`ConfSMoE`, `UMoE`, `EUAR`, and Laplace/Gaussian-gated MoEs `[V-ABS]`) reaches a striking consensus that **directly explains both our Entry 015 success and our Entry 017 failure**:
1. **Why Learned Neural Softmax `MoE` Routers Fail at `N < 2,000`:** Standard softmax MoE routers possess too many routing parameters relative to small training datasets, causing **expert collapse** (routing everything to 1–2 experts while starving others) and **memorization of noisy cross-modal artifacts** (e.g., player-specific match habits—the exact failure mode we observed empirically in Step 3i on `222` rallies!) `[V-ABS]` + `[V-PDF]`.
2. **Why Uncertainty/Confidence-Gated Pooling Wins:** Modern low-data multimodal fusion replaces unconstrained feature routers with **uncertainty-aware, confidence-guided gating** (weighting each expert inversely by its predictive variance or physical observability score) `[V-ABS]`.
3. **Direct Upgrade to Our Locked Entry 015 Gate:** Our Entry 015 leak-free temperature scaling (`T_pose = 1.29`, `T_zoom = 0.77`, `T_full = 0.92`) + physical `wrist_conf` gate (`w_pose(x) = w0 * clip((wConf - 0.30)/0.40, 0, 1)`) already lifted Wing accuracy to `92.6%` (`99.2%` on the `74%` confident strokes) with **only 4 scalar validation parameters** `[V-PDF]`. Extending this exact physics-gated log-opinion pool to multi-angle smartphone footage requires just **two additional zero-parameter observability gates**:
   $$\log P(y \mid x) \propto \sum_{m \in \{\text{zoom}, \text{full}, \text{pose3d}, \text{ballH}, \text{audio}\}} \frac{w_m \cdot g_m(x)}{T_m} \log P_m(y \mid x)$$
   where:
   * $g_{\text{pose}}(x) = \text{clip}((\text{wrist\_conf} - 0.30)/0.40, 0, 1)$ (already proven in Entry 015 `[V-PDF]`),
   * $g_{\text{ball}}(x) = \mathbb{I}[\text{valid\_tracklets\_within\_}\pm 15\text{f}]$ (gracefully drops `Ball Triad` during full body occlusion `[H]`),
   * $g_{\text{audio}}(x) = \text{clip}((\text{SNR}_{\text{peak}} - 6\text{ dB})/12\text{ dB}, 0, 1) \cdot \mathbb{I}[\text{visually\_gated}]$ (gracefully mutes audio in noisy multi-table gyms `[H]`).

**Verdict:** **Reject neural `MoE` routing at `N < 2,000`.** Keep **Temperature-Calibrated, Observability-Gated Log-Opinion Pooling**—it has near-zero variance, zero expert collapse, handles missing/occluded sensors natively, and exposes exact per-modality log-odds contributions for XAI! `[V-ABS]` + `[H]`

---

## Deliverable 3 — Explainable Sports AI (`XAI`), Concept Bottlenecks & Grounded LLM/VLM Coaching (2024–2026)

This deliverable directly connects our verified vision/EPV pipeline to the author's MSc Data Science thesis on **Grounding & Refusal-Alignment LLM Judges for RAG**—turning Stage 4 from a "table of numbers" into a publishable, trustworthy **Explainable Coaching System**.

### 3.1 Video-LLMs / VLMs on Fine-Grained Racket Sports (2024–2026): Successes vs. Hallucinations

| Benchmark / Model | Venue / Year | Domain & Protocol | Quantitative Frontier Scores (`GPT-4o`, `Gemini`, `Qwen2.5-VL`) | Where VLMs Succeed vs. Catastrophically Hallucinate |
| :--- | :--- | :--- | :--- | :--- |
| **`SportU`** (`SPORTU-text` + `SPORTU-video`, `1,701` slow-mo clips, `12k+` QA across 7 sports) `[V-ABS]` | *ICLR 2025* `[V-ABS]` | Rules, strategy, & slow-motion video adjudication `[V-ABS]` | Text: **`GPT-4o` `71.0%`** (still below human experts). Video overall: **`GPT-4o` `68.8%`**, **`Qwen2.5-VL-7B` `64.2%`** (`71.9%` with `CREDiT`). **Hard video tier: drops to `~44%–55%`** unassisted `[V-ABS]`. | **Succeed:** Static text rules & coarse scene semantics `[V-ABS]`. **Fail:** Fine-grained foul/rule adjudication & fast motion mechanics `[V-ABS]`. |
| **`FineBadminton / FBBench`** `[V-ABS]` | *Mid-2025* `[V-ABS]` | High-speed racket-sport hierarchy: Foundational Actions, Tactical Semantics, Decision Evaluation `[V-ABS]` | Frontier commercial models (led by **`Gemini 2.5 Pro`**) peak at only **`~38.6%–45%`** multiple-choice accuracy unassisted `[V-ABS]`! | **Catastrophic Hallucination:** Low FPS visual token sampling misses `1–5 ms` shuttle/ball contact; VLMs confabulate stroke types from generic body stance & context priors `[V-ABS]`. |
| **`SportR`** `[V-ABS]` | *2025–2026* `[V-ABS]` | Normal-speed (non-slow-mo) multi-step sports video reasoning `[V-ABS]` | `Gemini 2.5 Pro` / `GPT-5` moderate; `Qwen2.5-VL-7B` suffers steep drop-off without specialized SFT + RL `[V-ABS]`. | Normal-speed frame subsampling creates temporal chronology hallucinations & false causal attributions `[V-ABS]`. |
| **`CourtSI`** `[V-ABS]` | *2026* `[V-ABS]` | 3D spatial intelligence across tennis, badminton, table tennis (`>1M` QA configs) `[V-ABS]` | Benchmarks open `Qwen-VL` variants on metric geometry & non-rigid player tracking `[V-ABS]`. | General VLMs lack calibrated 3D metric geometry without explicit camera/court grounding `[V-ABS]`. |
| **`MatchTime` / `MatchVoice`** (Rao et al., `arXiv:2406.18530`) `[V-ABS]` | *EMNLP 2024* `[V-ABS]` | Soccer live commentary alignment (`49` manually aligned matches) `[V-ABS]` | Demonstrated severe video-text misalignment in raw sports commentary; follow-up work asks *"Do We Need Large VLMs for Spotting Actions?"* `[V-ABS]`. | **Key Lesson:** Even in slower soccer, feeding structured event detections to an LLM beats raw end-to-end VLM spotting `[V-ABS]`. |
| **`FineSports`** (*CVPR 2024* `[V-PDF]`/`[V-ABS]`) | *CVPR 2024* `[V-ABS]` | Multi-person **basketball** (10k NBA clips, 52 classes — *NOT* table tennis! `[V-PDF]`) | Exposes severe multi-person occlusion & fast-action bottlenecks for general VLMs `[V-ABS]`. | Confirms VLMs require specialized tracking/pose front-ends under fast occlusion `[V-ABS]`. |

**Critical Takeaway for Our Architecture:** **NEVER use a general Video-VLM (`GPT-4o`, `Gemini`, `Qwen2.5-VL`) as the stroke classifier or biomechanics detector!** On fast racket sports (`FBBench`), even frontier commercial VLMs collapse to **`38.6%–45%`** `[V-ABS]`, whereas our specialized **Step 3h 4-Stream pipeline** already achieves **`99.7%` Serve, `92.6%` (`99.2%` selective) Wing, `86.4%` 3-Way, and `79.9%` Tech-6** in `< 55 s`/set `[V-PDF]`. Use the specialized vision/pose/ball/audio stack to extract **verified numeric facts**, and restrict the LLM strictly to **grounded coaching narration & drill synthesis**! `[H]`

### 3.2 Concept Bottleneck Models (`CBM`) & Verifiable Biomechanical Attribution

Recent sports XAI literature replaces post-hoc heatmaps (Grad-CAM, which coaches cannot interpret `[H]`) with **Biomechanical Concept Bottlenecks**:
* **`PCBEAR` (Lee et al., *CVPRW XAI4CV 2025*, `arXiv:2504.13140`):** Replaces pixel attributions with **Pose Concept Bottlenecks** (static pose configurations + dynamic multi-frame kinematic concepts) for explainable action recognition `[V-ABS]`.
* **`X-CHAR` (2024–2025):** Uses CTC sequence alignment so temporal concepts can be learned without frame-by-frame concept labeling, supporting counterfactual explanations (*"classified as flawed because concept X was absent during phase Y"*) `[V-ABS]`.
* **`BioCoach` (Ji et al., `arXiv:2603.26938`, 2026) & `SportsGPT` (`arXiv:2512.14121`, 2025):** Translate 3D pose kinematics + morphometric constraints into phase-aware coaching prose; `SportsGPT` highlights **coach concept intervention** (toggling an intermediate posture concept updates the downstream evaluation) `[V-ABS]`.
* **`CB-LLMs` (Sun et al., *ICLR 2025*, `arXiv:2412.07992`) & `Uncertainty-Aware CBMs` (`arXiv:2510.00773`):** Propagate concept uncertainty into final decisions for faithfulness verification `[V-ABS]`.

**Our Zero-Overhead Deterministic Biomechanical Concept Vector (`C_k`) — Already Computed Inside Step 3h + Stage 2b!** `[V-PDF]` + `[H]`  
Instead of training fragile learned text concepts that suffer concept leakage, we can emit **8 directly measurable, coach-verifiable physical concepts** per stroke $k$ directly from our existing pipeline:

| Concept ID | Physical Concept | Exact Source in Our Pipeline | Coach-Verifiable Interpretation & Coaching Diagnostic |
| :--- | :--- | :--- | :--- |
| **`C1`** | **Contact Depth vs. Endline (`d_k`)** | `2D Ball Triad` (or `H`-projected ITTF `X_m`) `[V-PDF]` + `[H]` | `d_k < 0.85` = *Over-table* (`Push`/`Flick`); `d_k > 1.05` = *Behind endline* (`Loop`/`Lob`). |
| **`C2`** | **Inter-Hit Reaction Time (`Δt_prev`)** | Gap-bridged hit timestamp `t_k - t_{k-1}` `[V-PDF]` | `0.28–0.34 s` = *Close-table hurried exchange* (`Block`); `> 0.42 s` = *Time to load full topspin* (`Loop`). |
| **`C3`** | **Dominant Wrist Upward Velocity & Peak Speed** | `ViTPose` / `MediaPipe 3D` wrist kinematics `[V-PDF]` + `[H]` | Steep positive `v_y` = *Topspin brush* (`Loop`/`Flick`); compact low `v_y` = *Flat control* (`Block`/`Push`). |
| **`C4`** | **Torso Lean & Balance State** | `Extended OpenTTGames` Balance head + Hip-Shoulder angle `[V-PDF]` | `off_balance` / `back_heavy` correlates directly with unforced error risk under opponent pressure. |
| **`C5`** | **Bounce Placement (`3x3` ITTF Zone)** | `4-Corner Homography` (on `40°` tripod) / `TT4D` `F2` `[V-PDF]` + `[H]` | `Short / Half-Long / Long × FH / Middle / BH` — exact courtside coaching language! |
| **`C6`** | **Opponent Lateral Reach (`|y_bounce - y_opp|`)** | `Homography` projected foot position vs. bounce `[V-PDF]` + `[H]` | `> 0.85 m` pulled out of position (`54.4%` vs. `51.3%` empirical win rate in Stage 2b `[V-PDF]`). |
| **`C7`** | **Acoustic Brush vs. Flat Hardness** *(on club audio)* | `48 kHz` `6–16 kHz / 1–4 kHz` log-Mel energy ratio `[V-ABS]` + `[H]` | Separates crisp flat "tock" (`Block`/`Smash`) from soft rubber brush (`Loop`/`Flick`). |
| **`C8`** | **Tactical Impact (`ΔEPV_k`) & Conformal Certainty** | Stage 2b `GBDT` (`ECE=3.13%`) + `SCP/APS` set `C(x_k)` `[V-PDF]` | Exact calibrated win-probability swing + explicit uncertainty flag (`Singleton` vs. `2-Choice Ambiguous`). |

Because we can also train a transparent **Linear / GAM Concept-Bottleneck Explainer** mapping `[C1..C7] -> Tech-6 / Wing` alongside our 4-Stream neural SOTA (measuring Concept-to-Neural fidelity!), a coach clicking any stroke sees *exact physical reasons*—e.g., *"Predicted **BH Block** (Conformal `{Block, Loop}`, `p = 0.56`): struck close to endline (`d = 0.94`), fast return (`Δt = 0.31 s`), flat acoustic signature (`ratio = 0.38`), low upward wrist speed (`0.6 m/s`)."* `[H]`

### 3.3 Grounded LLM Coaching Narrator + Refusal-Alignment Judge — Novelty Audit!

**Literature Survey (2024–2026):**
* **Conformal Abstention for LLMs:** *Mitigating LLM Hallucinations via Conformal Abstention* (2024), *Learning Conformal Abstention Policies* (Feb 2025), and *Geometry-Calibrated Conformal Abstention* (Apr 2026) apply conformal thresholds so general LLMs abstain ("I don't know") with finite-sample hallucination bounds `[V-ABS]`.
* **Knowledge-Grounded Sports Coaching:** `LLM-SPTRec` grounds workout plans in a Sports Science Knowledge Graph (`SSKG`); `BioCoach` (`arXiv:2603.26938`) grounds fitness critiques in 3D DoF constraints; `T3Set` (*KDD 2025*) provides structured amateur drill coaching suggestions `[V-PDF]` + `[V-ABS]`.
* **Targeted Novelty Search Verdict:** **NO 2024–2026 paper unifies (1) Split Conformal / APS Stroke Uncertainty Sets + (2) Deterministic Biomechanical Concept Bottlenecks + (3) a Grounding & Refusal-Alignment LLM Judge for real-world racket-sport coaching!** `[V-ABS]`

> [!IMPORTANT]
> **Signature Research & Portfolio Contribution (Bridging Your MSc Thesis + Table Tennis Coaching):**
> Combining **Split Conformal Prediction (`SCP`/`APS`) + Verifiable Biomechanical Concept Bottlenecks (`C1–C8`) + Deterministic Grounding & Refusal-Alignment Verification** is both **genuinely unpublished in sports AI `[V-ABS]`** and **an unmistakable career narrative** connecting your MSc thesis directly to physical multimodal CV!

```mermaid
flowchart LR
  V["Smartphone Match Video + 48 kHz Audio"] --> P["Step 3h Multi-Modal Vision + 4-Corner Homography + Audio Onset"]
  P --> C["Deterministic Biomechanical Concepts C1..C8 (Depth, dt, Wrist v_y, 3x3 Zone, Audio Brush, ΔEPV)"]
  P --> U["Calibrated Probabilities + Split Conformal / APS Set C(x)"]
  C --> E["Structured Evidence JSON (Per-Stroke + Beta(3,3) Match Tally)"]
  U --> E
  E --> L["Zero-Shot Grounded LLM Narrator (Strict JSON-Only Citation Prompt, EN/DE)"]
  L --> J["Deterministic Grounding & Refusal-Alignment Judge"]
  E --> J
  J -- "PASS: 100% Numeric & Concept Traceable + Valid Hedges/Refusals" --> UI["Stage 4 Coach Brief + varia-chi Drill Export"]
  J -- "FAIL: Uncited Claim / Overconfident on |C|>=2 or n<5" --> R["Auto-Reject -> Retry (1x) or Deterministic Template Fallback (Tab 3)"]
```

**Four Deterministic Verification Rules in the Coaching Judge (Zero LLM-as-a-Judge Circularity!):** `[H]`
1. **Numeric & Entity Grounding Gate:** Every percentage, stroke count, `ΔEPV` swing, and `3x3` zone mentioned in the generated brief must match a key in the `Evidence JSON` within `±0.5 pp` (extending Tab 3's existing `Verified:` tag validator `[V-PDF]`). Any invented spin RPM or unseen metric fails immediately!
2. **Sample-Size Refusal Gate:** Any tactical claim about a stroke bucket with `n < 5` observed strokes (e.g., `Flick` with 2 attempts) **must trigger explicit abstention** (*"Insufficient sample size (`n = 2`) to diagnose BH Flick reliability"*)—if the narrator gives prescriptive advice on `n < 5`, the Judge rejects it!
3. **Conformal Uncertainty Hedging Gate:** If `> 30%` of strokes in a category have Conformal set size `|C| >= 2` (e.g., ambiguous `Block ↔ Loop` cluster), the brief **must** hedge with the Conformal ambiguity rate and invite 1-tap coach confirmation instead of stating deterministic counts.
4. **Sensor-Visibility Refusal Gate:** If a rally/stroke had `wrist_conf < 0.30` (player off-camera, Entry 015 `[V-PDF]`) or uncalibrated homography, the Judge enforces biomechanical refusal (*"Posture/placement unavailable due to camera crop"*).

### 3.4 Verdict: Pre-Training vs. LoRA Fine-Tuning vs. Zero-Shot Grounded Prompting (CHF 0 Budget)

| Option | Compute / Cost (CHF) | Grounding & Refusal Reliability | Overfitting / Hallucination Risk | Paper & Portfolio Value | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Pre-Training an LLM** | `CHF 50,000+` | N/A | N/A | Zero (irrelevant to task) | **🚫 Hard NO** `[H]` |
| **LoRA Fine-Tuning a 7B/8B LLM** (e.g., `Qwen2.5-7B-Instruct` on `T3Set` drills) | `CHF 0` (local RTX 3090, `~2–4 hrs`) | Medium — risks memorizing `T3Set`'s multi-ball drill clichés instead of match-play tactics `[V-PDF]` + `[H]` | **High:** Small synthetic/template fine-tuning sets often *degrade* instruction-following & refusal calibration `[H]` | Medium (only justified if you build `>2,000` real match-play coach critiques) | **🚫 SKIP for Stage 4** `[H]` |
| **Zero-Shot Grounded Prompting (`Qwen2.5-7B-Instruct` Apache-2.0 local OR free-tier API) + Deterministic Grounding/Refusal Judge + 100-Case Stress Benchmark** | **`CHF 0`** (runs locally on RTX 3090 in `< 3 s` or deterministic template offline!) | **Highest** — programmatic Judge gives **deterministic `0%` ungrounded-number guarantee** + provable refusal on `n < 5` & `|C| >= 2` `[H]` | **Minimal** (hallucinated drafts are caught and reverted to verified deterministic Tab 3 fallback `[V-PDF]` + `[H]`) | **⭐ MAXIMUM:** Lets you publish an exact **Grounding & Refusal Benchmark Table** (Ungrounded LLM vs. Grounded Prompt vs. Grounded + Conformal Judge: Hallucination Rate, Numeric Faithfulness, Refusal F1) directly echoing your MSc thesis! `[H]` | **✅ CLEAR WINNER** `[H]` |

---

## Deliverable 4 — Bulletproof Personal Multi-Angle Club Field Dataset (`~150–300` Strokes)

This protocol is engineered for **minimum weekend recording effort (~45 minutes in your club hall)** while delivering **both** a killer LinkedIn split-screen video demo AND a methodologically bulletproof **Section 4.5 (*Real-World Multi-Angle Field Validation*)** in the monograph/paper `[H]`.

### 4.1 Recording Geometry, Hardware Settings & Minimum Stroke Budget

* **Recommended Setup — Dual-Smartphone Synchronized Capture (Best ROI!):** `[H]`
  * Mount **Phone A** at **`90°` side view** (`~3.5–4.5 m` from table center, height `1.4–1.6 m`, framing full `2 m` behind *both* endlines so zero players get cropped off-screen unlike `OpenTTGames`'s `18.5%` off-camera misses `[V-PDF]`!).
  * Mount **Phone B** simultaneously at **`35°–45°` elevated rear-corner** (`~2.5–3.0 m` behind one corner, tripod height **`1.8–2.2 m`** — exact Monograph §5.5.1 geometry `[V-PDF]`, exposing both table length and width for `3x3` homography and horizontal FH/BH pixels!).
  * *(Optional 1-set bonus: move Phone B to **`0°` elevated behind-baseline** for 1 set to test the extreme `90°` viewpoint shift!)*
  * **Zero-Cost Synchronization:** Clap loudly once in view of both phones before each set (`48 kHz` audio spike aligns Phone A and Phone B to **`< 2 ms` = `±0.2` frames**!) `[H]`.
  * *Why dual-synchronized recording is a superpower:* You get **exact paired ground-truth stroke timestamps across both `90°` and `40°` views for the exact same physical strokes**—isolating **arena/camera shift (`OpenTTGames 90°` → `Club 90°`)** cleanly from **pure viewpoint shift (`Club 90°` → `Club 40°`)** with *half* the labeling work! `[H]`
* **Exact Smartphone Settings:**
  * Resolution & FPS: **`1080p` @ `60 fps`** (or **`120 fps`** if your phone records native audio at 120 fps—*verify audio is NOT disabled in slow-mo mode!* Most iOS/Android `1080p60` modes record clean `48 kHz` stereo AAC audio and give `16.7 ms` frame steps, which is within our verified `±42 ms` jitter tolerance `[V-PDF]` + `[H]`).
  * Exposure: Lock AE/AF (`1/250 s` to `1/500 s` shutter if gym lighting allows) to reduce ball/racket motion blur; keep camera static on tripod (zero pan/zoom so 1 single 4-corner homography `H` holds for the entire set!) `[H]`.
  * Calibration Frame: Ensure all **4 white table corners + 2 net posts** are unobstructed for at least 2 seconds before play starts `[H]`.
* **Minimum Stroke Budget (`~240–300` Strokes = `3–4` Competitive 11-Point Club Sets):** `[H]`
  * At `~4.5–5.0` strokes/point × `17` points/set ≈ `80` strokes/set → **`3–4` sets (`~20–25 min` total play) yield `~240–300` strokes** (`~150` strokes per angle if alternating, or **`250–300` paired strokes per angle** if dual-mounted!).
  * **Player Diversity:** Film **`2–3` distinct club players** across sets—if a **left-handed clubmate** is available for 1 set, include them to field-verify our zero-label handedness detector! `[H]`
  * **Natural Class Targets (Match Play + 1 Short Targeted Rally Set if Rare Classes < 10):** Ensure `>= 40` Serves, `>= 70` Loops, `>= 40` Blocks, `>= 40` Pushes, and `>= 15` Flicks (if natural sets have `< 10` Flicks/Lobs, record 1 short "open match-situation" game encouraging short-serve receive flicks, keeping it clearly tagged in metadata) `[H]`.

### 4.2 Dual-Rater Human Ceiling Measurement Protocol (`Cohen's κ` & `Krippendorff's α`)

Measuring local dual-coach agreement directly beside model accuracy preempts Reviewer #2's biggest critique about Grycan et al. (2022) being from a different tournament `[V-PDF]` + `[H]`:
* **Subset Size:** **`N = 80–100` strokes** (1 complete set + stratified top-up of `Block`/`Flick` boundary strokes; takes a fellow club coach **`~15–20 minutes`** using a clean 1-click clip sheet exported from our tool!) `[H]`.
* **Statistical Precision Justification:** At `N = 80–100` across `6` classes (or `3` coarse classes / `2` wings), `2,000`-resample cluster-bootstrap 95% CIs on Cohen's $\kappa$ / Krippendorff's $\alpha$ have half-width **`±0.07–0.11`**—narrow enough to statistically separate `Serve` (`κ ~ 0.98`), `Wing` (`κ ~ 0.95`), `3-Way` (`κ ~ 0.85`), and `Fine Tech-6` (`κ ~ 0.70–0.80`) `[H]`.
* **Blinding & Rules:** Both coaches (Author + 1 independent licensed/experienced club coach) label from the **exact same `40°` rear-corner clips** using a 1-page written codebook defining `Serve / Push-Chop / Flick / Loop / Block / Lob-Smash` and `FH / BH`, **strictly blind to model predictions and to each other**.
* **Metrics Reported:** Exact pairwise agreement `%`, **Cohen's $\kappa$** (`sklearn.metrics.cohen_kappa_score`, BSD-3), **Krippendorff's $\alpha$** (nominal, clean 15-line NumPy implementation), and the **human confusion matrix** (testing empirically whether human coaches' #1 disagreement is also `Block ↔ Compact Counter-Loop`!) `[H]`.

### 4.3 Zero-Shot vs. Few-Shot Evaluation Matrix (Paper Section 4.5 Template)

Evaluate on a strict **set-disjoint holdout** inside the club dataset: use **`50` strokes from Sets 1–2** (selected via Conformal `|C| >= 2` Active Learning) for adaptation, and evaluate all adapted rows on the **untouched holdout Set 3–4 (`N >= 150` strokes)** so there is zero leakage `[H]`:

| Evaluation Regime & Domain Shift Isolator | Test Split (`N`) | Serve F1 ↑ | FH/BH Wing *(Visible / `p>=0.8`)* ↑ | Coarse 3-Way ↑ | Fine Tech-6 *(Macro-F1)* ↑ | SCP `90%` Cov / Avg `\|C\|` | Hit Det F1 *(Med Err ms)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. In-Domain Reference (`OpenTTGames 90°`)** `[V-PDF]` | `test_1..7` (`323`) | `99.2%` | `92.6%` *(`93.0%` / `99.2%`)* | `86.4%` | `79.9%` *(`60.3%`)* | `90.4%` / `1.45` | `81.1%` *(`16.7 ms`)* |
| **2. Club `90°` Side — Zero-Shot** *(Isolates Arena/Lighting/Amateur Shift)* | Club Holdout (`~150`) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD (w/ Audio)* |
| **3. Club `40°` Rear-Corner — Zero-Shot (Raw 2D Step 3h)** *(Measures Pure Viewpoint Shift Drop)* | Club Holdout (`~150`) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD (w/ Audio)* |
| **4. Club `40°` — Zero-Shot (+ Canonical 3D Pose + 4-Corner Homography)** *(Tests Geometric View-Invariance)* | Club Holdout (`~150`) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **5. Club `40°` — After `50`-Stroke Conformal Active-Learning (`LP-LoRA` + Replay + Audio Gate)** | Club Holdout (`~150`) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **6. Dual-Coach Human Ceiling (`40°` Club Video)** *(Local Benchmark vs. Grycan 2022)* | Dual-Rated (`80–100`) | *κ / %* | *κ / %* | *κ / %* | *κ / %* | — | — |

---

## Deliverable 5 — Ranked Action Plan (Top 3 Highest-ROI Upgrades Before/During Stage 4)

Ranked by **`Paper Novelty × LinkedIn Visual Impact × Implementation Effort`** under our strict **MIT / Apache-2.0 / BSD-3** & **CHF 0** constraints `[H]`:

| Rank | Upgrade | Paper Novelty × LinkedIn Impact | Effort (Est.) | Clean-Room Packages (Verified Licenses) | Exact Measurable Deliverable |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **#1** | **4-Corner Table Homography + Audio-Visual Hit & Brush Gating + Multi-Angle Club Validation (`90°` vs. `40°` + `50`-Stroke `LP-LoRA` Adaptation + Dual-Coach `κ`)** | **★★★★★ Paper** (Closes Monograph Limitations #1, #3, #4 in one stroke; proves geometric view-invariance + unlocks live Stage 2b `3x3` EPV on real video!)<br>**★★★★★ LinkedIn** (Mind-blowing split-screen demo: real club smartphone rally with 4-corner bird's-eye `3x3` bounce heatmap, millisecond audio impact waveform, live skeleton, & `EPV` curve!) | **Medium** (~1 weekend filming/labeling + 3–4 coding days) | `opencv-python` (**Apache-2.0** `[K]`), `scipy` (**BSD-3** `[K]`), `librosa` (**ISC** `[K]`), `peft` (**Apache-2.0** `[K]`) or 30-line MIT LoRA, `scikit-learn` (**BSD-3** `[K]`), `WASB-SBDT` (**MIT** `[V-PDF]`) | Completed **Section 4.5 Multi-Angle Evaluation Table** + Audio-Visual Hit Detector (`<10 ms` error) + live `3x3` EPV heatmap in Stage 4! |
| **#2** | **Biomechanical Concept Bottleneck (`C1–C8`) + Conformal Grounded LLM Coaching Narrator & Deterministic Refusal-Alignment Judge** | **★★★★★ Paper** (Confirmed **unpublished gap** `[V-ABS]`: first unification of Split Conformal stroke sets + verifiable biomechanical concepts + deterministic Grounding/Refusal Judge in sports AI; bridges MSc thesis!)<br>**★★★★★ LinkedIn** (Visually differentiates you from 99% of "GPT wrapper" demos by showing *live* Grounding Judge badges, Concept cards, Conformal 1-tap ambiguity pills, and explicit `REFUSED (n < 5)` abstention!) | **Low–Medium** (2–3 coding days; builds directly onto existing Stage 4 Tab 3 `MatchReportBridge` `[V-PDF]`) | Local `Qwen2.5-7B-Instruct` (**Apache-2.0** `[K]`) via `transformers` (**Apache-2.0**) or structured API + 100% clean-room **MIT** Python/TS deterministic Judge + `100`-case stress test suite | **Section 4.6 Grounding & Refusal Audit Table** (Uncalibrated VLM/LLM vs. Concept-Grounded + Conformal Judge: `0%` ungrounded numeric rate, Refusal F1) + upgraded Tab 3 UI! |
| **#3** | **Clean-Room Body-Centered 3D Pose Lifting Stream (`MediaPipe pose_world_landmarks` Canonicalizer inside `TemPose-TT v3`)** | **★★★★☆ Paper** (Clean ablation contrasting camera-plane 2D `TemPose-TT v2` vs. pelvis/shoulder canonical 3D `TemPose-TT v3` across `90° -> 40°` zero-shot shift — without `SMPL`/`H36M` license taint!)<br>**★★★★☆ LinkedIn** (Interactive 3D canonical skeleton inset rotating cleanly regardless of tripod angle!) | **Low** (1–2 coding days; drop-in alternative feature extractor for `TemPose-TT`) | `mediapipe` (**Apache-2.0**, `pose_world_landmarks` `[V-ABS]`), `numpy` (**BSD-3**), `torch` (**BSD-3**) | Direct row-by-row zero-shot cross-view Wing & Tech-6 ablation (`Row 3` vs. `Row 4` in Section 4.5 table) + browser-ready 3D pose parity! |

### Traps to Explicitly Skip (Save 2–4 Weeks of Zero-ROI Engineering)

| Trap | Why to Skip (Evidence-Grounded) |
| :--- | :--- |
| **1. `WHAM` / `SMPL` / `Human3.6M` 3D Lifter Weights in the App** | `SMPL` and `Human3.6M` carry **non-commercial research licenses** that legally taint derived weights for commercial/portfolio apps `[V-ABS]` — and `BST-3` proved noisy monocular 3D hurts same-view accuracy (`-1.35 pp`) `[V-PDF]`/`[V-ABS]`. Use Apache-2.0 `MediaPipe pose_world_landmarks` for cross-view canonicalization instead. |
| **2. `KieDani/UpliftingTableTennis` & `T-DEED` Code** | Both are **`GPL-3.0`** copyleft `[V-PDF]`/`[V-ABS]` — hard clean-room exclusion. |
| **3. Using a Video-VLM (`GPT-4o` / `Gemini` / `Qwen2.5-VL`) as Stroke Classifier** | `FineBadminton / FBBench` (2025) proves frontier VLMs collapse to **`38.6%–45%`** unassisted on fast racket strokes `[V-ABS]`, far below our `79.9%` Tech-6 / `92.6%` Wing specialized stack `[V-PDF]`. |
| **4. Learned Neural Softmax `MoE` Router or Optical Flow (`RAFT`)** | At `N < 2,000` strokes, unconstrained neural `MoE` suffers expert collapse and overfitting `[V-ABS]` (mirroring Step 3i `[V-PDF]`), while `RAFT` adds `30–60 s`/set compute for minimal gain over `Player-Zoom + Pose + Audio` `[H]`. |
| **5. Pre-Training or LoRA Fine-Tuning an LLM for Coaching Prose** | `CHF 0` budget + risk of memorizing `T3Set` multi-ball drill clichés `[V-PDF]`/`[H]`. Zero-shot structured evidence prompting + a deterministic Grounding & Refusal Judge delivers stronger faithfulness and higher academic novelty `[H]`. |

---

## Verified Reference Index (2022–2026)

* **Abdul-Mahdi et al. (2025).** *Extended OpenTT Games Dataset.* DTU Compute, `arXiv:2512.19327` (`CC BY-NC-SA 4.0`). `[V-PDF]`
* **Chang (2026).** *Badminton Stroke-type Transformer (`BST`).* CVPR Workshops 2026 (`ShuttleSet`, `BadmintonDB`, `TenniSet`). `[V-ABS]`
* **Dong, L., Yang, Y., Wu, H., Wang, W., Hou, Y., Zhong, Z., & Sun, X. (2025/2026).** *RacketVision: A Multiple Racket Sports Benchmark for Unified Ball and Racket Analysis.* `arXiv:2511.17045` (AAAI 2026 Oral). `[V-ABS]`
* **Gossard, T., Schmalzl, J., Ziegler, A., & Zell, A. (2024).** *Sound-Based Spin Estimation in Table Tennis: Dataset and Real-Time Classification Pipeline (`TT Sounds`).* `arXiv:2409.11760` (`cogsys-tuebingen/tt_sounds`). `[V-ABS]`
* **Gossard, T., Ziegler, A., & Zell, A. (2025).** *TT3D: Table Tennis 3D Reconstruction.* CVPRW CVsports 2025, `arXiv:2504.10035`. `[V-ABS]`
* **Ji, Y., Shen, Y., Zhu, S., Kong, Y., & Liu, F. (2026).** *From 3D Pose to Prose: Biomechanics-Grounded Vision–Language Coaching (`BioCoach`).* `arXiv:2603.26938`. `[V-ABS]`
* **Kumar, A., Raghunathan, A., Jones, R., Ma, T., & Liang, P. (2022).** *Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution (`LP-FT`).* ICLR 2022. `[V-ABS]`
* **Lee, J., Lee, W., Park, G.-M., Kim, S. T., & Choi, J. (2025).** *PCBEAR: Pose Concept Bottleneck for Explainable Action Recognition.* CVPRW XAI4CV 2025, `arXiv:2504.13140`. `[V-ABS]`
* **Lin et al. (2023).** *ViTTA: Video Test-Time Adaptation for Action Recognition.* CVPR 2023. `[V-ABS]`
* **Rao, J., Wu, H., Liu, C., Wang, Y., & Xie, W. (2024).** *MatchTime: Towards Automatic Soccer Game Commentary Generation.* EMNLP 2024, `arXiv:2406.18530`. `[V-ABS]`
* **Shin, S., et al. (2024).** *WHAM: Reconstructing World-grounded Humans with Accurate 3D Motion.* CVPR 2024 (`MIT` code, ⚠️ `SMPL` non-commercial body model). `[V-ABS]`
* **Sun, C., et al. (2025).** *Concept Bottleneck Large Language Models (`CB-LLMs`).* ICLR 2025, `arXiv:2412.07992`. `[V-ABS]`
* **Zhu, W., et al. (2023).** *MotionBERT: A Unified Perspective on Learning Human Motion Representations.* ICCV 2023, `arXiv:2210.13690` (`Apache-2.0` code, ⚠️ `Human3.6M`/`SMPL` pretrained weights). `[V-ABS]`
* **Additional 2024–2026 Benchmarks & Methods Cited:** `MotionAGFormer` (WACV 2024, Apache-2.0 code), `PoseFormerV2` (CVPR 2023, MIT code), `D3DP` (ICCV 2023, MIT code), `AthletePose3D` (CVPR 2025), `3DPCNet`, `SportU` (ICLR 2025), `FineBadminton / FBBench` (2025), `SportR` (2025–2026), `CourtSI` (2026), `SportsGPT` (`arXiv:2512.14121`), `Uncertainty-Aware CBMs` (`arXiv:2510.00773`), `ConfSMoE` / `UMoE` / `EUAR`, `Conformal Abstention` (2024–2026), `orientpine/pingpong-vision` (MIT), `MediaPipe Pose Landmarker` (Apache-2.0), `PANNs` (MIT), `AST` (BSD-3), `BEATs` (MIT). `[V-ABS]`
