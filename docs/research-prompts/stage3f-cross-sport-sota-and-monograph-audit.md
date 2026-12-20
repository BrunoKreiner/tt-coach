# Deep Research Prompt: Cross-Sport SOTA Stroke Recognition, Unlabeled Video Spotting & Monograph Brick-Safe Audit

> **How to use:** Paste everything below the horizontal rule into Claude (Opus / Deep Research) and attach/point it to `z:\tischtennis\docs\monograph-tactical-epv-and-stroke-recognition.md` (and optionally `docs/lab-notebook.md`). When it finishes, save the review to `z:\tischtennis\docs\research-reviews\stage3f-cross-sport-sota-and-monograph-audit.md`.

---

I am building an independent research paper + practical sideline coaching system in table tennis, currently grounded in my living thesis-style monograph:
`z:\tischtennis\docs\monograph-tactical-epv-and-stroke-recognition.md`
(supporting experiment log: `z:\tischtennis\docs\lab-notebook.md`).

Please read the monograph carefully first so every finding below is tied directly to my three Design Questions (`DQ1` calibrated EPV under monocular noise, `DQ2` VideoMAE-to-mobile distillation & side-view FH/BH left-hander parity, `DQ3` 2s–10s whole-rally multi-modal framing + Split Conformal uncertainty sets inside a 5-minute set compute budget).

Your mission is to **brick-safe (primary-source verify)** the state of the art in **fine-grained stroke recognition and precise temporal action spotting across Table Tennis, Badminton, Tennis, and Football (2020–2026)**, audit our monograph like a strict Reviewer #2 (CVPRW CVsports / KDD Sports Analytics / ECML-PKDD MLSA), and rank the highest-ROI research upgrades.

### Strict Evidence & Anti-Hallucination Rules
1. Tag **every factual claim, reported accuracy, architecture detail, dataset split, and citation** with one of:
   - **`[V-PDF]`** — Verified directly in the primary paper PDF/HTML/arXiv full text or official GitHub code.
   - **`[V-ABS]`** — Verified only from abstract, indexed summary, or paper metadata (flag explicitly so I verify before publication).
   - **`[K]`** — Recalled from prior knowledge without live verification this session.
   - **`[H]`** — Your own analytical inference or engineering hypothesis.
2. **Leakage & Protocol Skepticism:** Whenever a paper reports very high accuracy (`>90%–99%`), explicitly verify and report: (a) whether train/test splits are **strictly unseen-match / unseen-player** vs. random clip splits, (b) whether the footage is **scripted multi-ball drills / single-camera lab** vs. **unconstrained match play**, and (c) whether stroke timestamps are **oracle (human-given)** vs. **detected automatically from raw unlabeled video**.
3. Never invent citations, URLs, dataset sizes, or benchmark numbers. If something cannot be verified, mark it `[UNVERIFIED]`.

---

### Deliverable 1: Brick-Safe Cross-Sport SOTA Matrix (Table Tennis, Badminton, Tennis, Football)

Audit the primary literature and official codebases across four sports:
1. **Tennis & Football (Precise Event Spotting on Raw Continuous Video):**
   - `E2E-Spot` (Hong et al., ECCV 2022)
   - `T-DEED` (Xarles et al., CVPRW 2024)
   - `F3Set` / `F3ED` (Liu et al., ICLR 2025)
   - Any 2024–2026 `SoccerNet` Ball Action Spotting / `Tennis` spotting winners (e.g., `ASTRA`, `U-BASS`, etc.)
2. **Badminton (Multi-Modal Skeleton + Shuttle + Adjacent-Stroke Context):**
   - `ShuttleSet` / `ShuttleSet22` (Wang et al.)
   - `TemPose` (Ibh et al., CVPRW 2023), `RallyTemPose` (CVPRW 2024), `TemPose-TF-ASF`
   - `BST` (Badminton Stroke-type Transformer, 2024–2025)
   - `MonoTrack` / `TrackNetV3` / `TrackNetV4`
3. **Table Tennis (2020–2026):**
   - **`Extended OpenTTGames` (`arXiv:2512.19327`, Dec 2025):** Check the actual arXiv paper! What baseline models, splits, and accuracy numbers (if any!) do the authors themselves report on the exact same 12 videos we used?
   - `TTStroke-21` & MediaEval Sport Task winners (Martin et al.; 2D Pose+TCN / `PRGB` / `ST-GCN`) — specifically audit the `98%–99%` claims vs. ecological match accuracy (`87%–91%`).
   - `P2A` / `P2ANet` (Bian et al., ACM TOMM 2024) and any 2024–2026 follow-ups (`ATDT`, `FineSports` CVPR 2024, `TT4D` ACM MM 2026, `T3Set` KDD 2025).

For every verified model/benchmark, produce a standardized **Brick-Safe Spec Table** containing:
- **Paper / Venue / Year & Verification Tag**
- **Sport & Dataset** (exact size, FPS, camera angle, unseen-player split? Y/N)
- **Exact Model Inputs & Dimensions** (`T` frames, resolution, RGB vs. 2D/3D pose keypoints vs. 2D ball track vs. adjacent strokes)
- **Oracle Timestamps vs. Unlabeled Video Spotting?**
- **Exact Outputs & Taxonomy** (flat classes vs. hierarchical/factorized attributes)
- **Verified Metrics** (Top-1, Macro-F1, Edit score, mAP@δ frames)
- **Model Size / Speed & Code License** (flag any `GPL-3.0` repos — my repo is strict clean-room MIT)

---

### Deliverable 2: Unlabeled Raw Video Hit-Proposal & Causal Triad Framing (`prev_hit -> target_hit -> next_hit`)

My sideline UX constraint is **full-set classification (~85 strokes per 5–7 min set) finishing inside `< 5 minutes` (ideally `< 60 seconds` between sets)** on raw unlabeled smartphone or tripod video (60–120 fps), maximizing accuracy first.
Compare the 3 real-world ways SOTA extracts hits $t_k$ and active player (`left`/`right` or `near`/`far`) from **unlabeled video**:
1. **End-to-End Frame Spotting (`E2E-Spot` / `T-DEED` / `F3ED`):** Continuous ~100-frame RGB clips predicting hit timestamps + stroke attributes jointly.
2. **2D Ball Velocity-Reversal + Bounce Detection (`WASB-SBDT` BMVC 2023 / `TrackNetV3` / `TTNet`):** Tracking ball `(x, y)` and slicing hits where $v_x$ reverses sign, then passing `[t_{k-1} -> t_k -> t_{k+1}]` triads to a stroke classifier.
3. **Audio-Visual Onset Fusion:** Using racket-ball acoustic transients (60–120 fps video + 44.1 kHz audio has sub-millisecond impact precision!) paired with vision. Check if any 2020–2026 table tennis / tennis / badminton papers benchmark audio-visual hit spotting!

Report verified timestamp precision/recall ($\pm 1\text{–}5$ frames), failure modes (occluded ball on serve/body), and realistic wall-clock time per 5-minute set video.

---

### Deliverable 3: Ambiguous Stroke Taxonomies & Conformal Prediction Novelty Check

In my experiments on `Extended OpenTTGames`, `Serve` hit `99.2%` F1 while `Block <-> Loop` and `Flick <-> Loop` remained the main confusion pairs (consistent with `Grycan et al., 2022` human inter-rater concordance $W = 0.46\text{–}0.60$).
1. How do `F3Set` (ICLR 2025), `ShuttleSet`, and `TTStroke-21` structure **hierarchical or factorized stroke attributes** to handle intermediate strokes (e.g., `BH Counter` sitting biomechanically between `BH Passive Block` and `BH Topspin Loop`)?
2. **Novelty Audit:** Has **Split Conformal Prediction** (or calibrated prediction sets / selective abstention) been applied to **racket-sport stroke recognition or sports action spotting** anywhere in 2020–2026? Verify explicitly so I know whether our Conformal `90%–99%` coaching-set formulation is genuinely novel.

---

### Deliverable 4: Ranked High-ROI Roadmap to Push Accuracy Closer to the Human Ceiling

Given my exact setup (`Extended OpenTTGames` 4 train / 1 val / 7 unseen test videos, RTX 3090 24 GB VRAM, clean-room MIT code, 5-min set compute budget), rank the **top 4 concrete upgrades** beyond our current `76.2%` Tech-6 (`87.6%` Wing Bal-Acc) by **(Expected Unseen-Test Gain, Engineering Risk, and Paper Value)**:
- Option A: **3-Stream Fusion (`VideoMAE` + 2D Pose `RTMPose/ViTPose` + 2D Ball Triad)** (`BST`/`TemPose`-inspired)
- Option B: **End-to-End Continuous Rally Spotter (`T-DEED` / `F3ED`-style `RegNetY+GSM` + Temporal Encoder-Decoder)** trained on full rally windows
- Option C: **Cross-Dataset Pretraining / Transfer** (e.g., `TTStroke-21` / `P2ANet` / `TT4D` 3D skeletons $\to$ `Extended OpenTTGames` — check dataset access/licensing!)
- Option D: **Audio-Visual or Multi-Scale Full-Table + Player Dual-Crop** (fixing the player-only crop losing table context on `Flick` and `Block`)

---

### Deliverable 5: Reviewer #2 Brick-Safe Audit of Our Monograph (`monograph-tactical-epv-and-stroke-recognition.md`)

1. **Citation & Claim Verification:** Audit the Bibliography of `monograph-tactical-epv-and-stroke-recognition.md` (especially entries tagged `[Index/Abstract Verified — Check Full PDF]`): flag any wrong authors, years, venues, DOIs, or misstated metrics (including `Xu & Zhu 2026`, `Gossard et al. TT3D`, `Kienzle et al. WACV 2026`, `TT4D`, `Grycan et al. 2022`, `Rothe et al. 2025`, `DKD`, `TinyMIM`, `OFA-KD`, `P2ANet`, `Beyer et al.`).
2. **Threats to Validity & Blind Spots:** List the top 5 critiques a harsh CVPRW/KDD reviewer would raise against our current draft (Chapters 1–5) and how to preempt each one cleanly.
3. **Ready-to-Insert Section Outline:** Provide a tight structure + key citations for a new **`§2.2.4 Cross-Sport Fine-Grained Action Spotting and Multi-Modal Stroke Recognition`** subsection that slots cleanly into Chapter 2 of the monograph and ties directly back to `DQ2` and `DQ3`.
