# Research Prompt — Stage 3j: Cross-View Multi-Angle Generalization, Audio-Visual Pre-Processing & Grounded Coaching XAI (2023–2026)

> **Context for the Research Agent:**
> Read `z:\tischtennis\docs\monograph-tactical-epv-and-stroke-recognition.md` and `z:\tischtennis\docs\lab-notebook.md` (especially Entries 013–017) first so every recommendation is grounded in our exact codebase, data budgets, and verified numbers.
>
> **Where We Stand Today (Locked Baseline — Step 3h on `Extended OpenTTGames`, 12 videos / 1,457 strokes, `90°` side view):**
> - **4-Stream Dual-Crop SOTA** (`VideoMAE Full-Table` + `VideoMAE Player-Zoom` + 3-seed `ViTPose-Base TemPose-TT v2` with unsupervised match-level handedness + `14-d 2D Ball Triad` + leak-free `game_4` temperature calibration & wrist-confidence gating):
>   - `Serve vs. Non-Serve`: **`99.7%` Acc / `99.2%` F1** (`100%` in 3-stream)
>   - `FH / BH Wing`: **`92.6%` overall / `93.0%` visible-player / `99.2%` on the `74%` confident strokes (`p >= 0.80`)**
>   - `Coarse 3-Way (Serve / Control / Attack)`: **`86.4%`** | `Fine Tech-6`: **`79.9%`** | `Joint-12`: **`73.4%`**
>   - `Gap-Bridged Unlabeled Hit Detector`: **`85.2%` recall / `97.0%` serve recall / `81.1%` F1 / `99.4%` L/R side acc / `2.0`-frame (`16.7 ms`) error** on ball-tracked test strokes.
>   - **Negative Ablation (Step 3i):** A 2-layer cross-player rally transformer trained on `222` rallies (4 matches) did not beat Step 3h (`78.6%` vs `79.9%`), confirming we are **data-bound** on `OpenTTGames` (4 matches, fixed `90°` side view, `32` flicks, `13` lobs).
> - **Real-World Goal Next:** The author (a table tennis coach & MSc Data Science graduate whose thesis built **Grounding & Refusal-Alignment LLM Judges** for RAG) will record his **own real-world smartphone club test set** across **multiple camera angles** (e.g., `90°` side, `35°–45°` rear-corner, behind-baseline) for:
>   1. **Cross-view real-world field validation** in the paper, AND
>   2. **An interactive, explainable coaching app & LinkedIn video showcase** (clean-room **MIT / Apache-2.0 / BSD-3** dependencies ONLY — never `GPL-3.0`).
>
> **Strict Citation Hygiene (Mandatory):**
> Tag EVERY factual claim or paper result with one of:
> - `[V-PDF]` verified against primary PDF / official repository,
> - `[V-ABS]` verified against abstract / paper summary only,
> - `[K]` recalled from training knowledge (unverified this session — flag clearly),
> - `[H]` your own engineering hypothesis to test empirically.
> Never invent numbers, arXiv IDs, or licenses. Explicitly flag any `GPL` / non-commercial license hazards.

---

## Deliverable 1 — Cross-View / Multi-Angle Generalization for Amateur Smartphone Video
Real coaches film from arbitrary angles (`0°` behind-baseline, `35°–45°` corner tripod, `90°` broadcast side). A `VideoMAE` trained only on `90°` side broadcasts will suffer severe viewpoint shift.
1. Audit 2023–2026 literature on **view-invariant sports/racket-sport action recognition** (table tennis, badminton, tennis, squash, general skeleton action recognition):
   - **Body-Centered 3D Pose Lifting** (e.g., `MotionBERT`, `WHAM`, `MotionAGFormer`, `PoseFormerV2`, `D3DP` — check exact licenses! Avoid `SMPL`/`SMPL-X` non-commercial traps if possible): Does lifting `ViTPose` 2D → canonical body-frame 3D (pelvis origin, shoulder-line X-axis, chest-facing Z-axis) generalize zero-shot from `90°` side view to `0°`/`45°` rear view for FH/BH and stroke type?
   - **Table-Homography Canonicalization:** Using 4 clicked/auto-detected table corners to project 2D ball tracks & player foot positions into universal ITTF `(2.74m × 1.525m)` coordinates — what open-source MIT/Apache-2.0 methods exist?
   - **Few-Shot Cross-View Adaptation (LoRA / Linear Probe / Test-Time Adaptation):** If the author labels just `50–100` strokes from his own club camera angle via Active Learning, what is the highest-ROI adaptation method for `VideoMAE` + `TemPose` without catastrophic forgetting?

## Deliverable 2 — High-ROI Multi-Channel Pre-Processing & Fusion (Audio, Motion, MoE)
We want to know which **additional pre-processing channels** genuinely add *new physical information* (not overfitting noise) on real `1080p` smartphone `.mp4` footage (`60–120 fps` with audio):
1. **Audio-Visual Impact Fusion in Racket Sports (2020–2026):** Survey papers using `44.1/48 kHz` audio spectrograms / onset envelopes (`PANNs`, `AST`, `BEATs`, lightweight 2D CNN on log-Mel impact windows `[t_hit - 50ms, t_hit + 100ms]`) for:
   - Hit-timestamp spotting during player-body occlusion (complementing our gap-bridged 2D ball detector), AND
   - Distinguishing **spinny brush contact (`Loop` / `Chiquita Flick`) vs. flat contact (`Block` / `Smash`)** vs. table bounce!
2. **Visual Pre-Processing Channels:** Compare **Optical Flow / Frame-Difference (`RGB-Diff`)**, **Racket-Head ROI**, and **Temporal Pyramid / Multi-Scale Crops** in low-data regimes (`<2,000` clips). Which actually beat RGB + 2D Pose?
3. **Mixture-of-Experts (`MoE`) vs. Confidence/Visibility-Gated Fusion:** Does learned neural `MoE` routing help or overfit at `N < 2,000` strokes compared to physics/visibility-gated log-opinion pooling (like our `wrist_conf` gate)?

## Deliverable 3 — Explainable Sports AI (`XAI`), Concept Bottlenecks & Grounded LLM/VLM Coaching (2024–2026)
The author wants genuine, trustworthy **XAI / transparency** (NOT generic black-box LLM hype), ideally connecting directly to his MSc thesis on **Grounding & Refusal-Alignment Judges**.
1. **Video-LLMs / VLMs on Fine-Grained Racket Sports (2024–2026):** Survey benchmarks evaluating `Qwen2.5-VL`, `Gemini`, `GPT-4o`, `InternVL`, or sports-specialized VLMs (`SportLM`, `MatchTime`, `FineSports`, `TennisLLM`, etc.) on fine-grained stroke recognition & biomechanical critique. Where do VLMs succeed vs. catastrophically hallucinate (e.g., FH/BH confusion, fast motion blur, spin misattribution)?
2. **Concept Bottleneck Models (`CBM`) & Biomechanical Attribution for Sports XAI:** What published patterns map verifiable physical concepts (`torso lean`, `wrist upward velocity`, `contact depth vs. endline`, `reaction time`, `acoustic hardness`, `ΔEPV`) into human-verifiable stroke explanations?
3. **Grounded LLM Coaching Narrator + Refusal/Abstention Alignment:** Survey 2024–2026 work on **grounded sports coaching generation** where an LLM only narrates verified structured evidence + **Conformal prediction sets** and **abstains/hedges** on low-sample or high-uncertainty strokes (explicitly checking whether combining **Split Conformal Prediction + Biomechanical Concept Bottlenecks + Grounding/Refusal Judge** is a novel research angle!).
4. **Should we pre-train or fine-tune an LLM?** Give a clear, evidence-backed verdict on `Zero-Shot Grounded Prompting + Deterministic Judge` vs. `LoRA Fine-Tuning` vs. `Pre-Training` for a CHF 0 portfolio & publication budget.

## Deliverable 4 — Designing a Bulletproof Personal Multi-Angle Club Field Dataset (`~150–300` Strokes)
Give a concrete, minimal-effort experimental protocol for the author's own smartphone club recordings so they serve **BOTH** as a **LinkedIn showcase demo** AND a **rigorous Section 4.5 ("Real-World Multi-Angle Field Validation")** in the paper:
1. Exact **camera angles, frame rate, tripod geometry, and minimum stroke count** (e.g., `2` angles simultaneously or alternating sets: `90°` side vs. `40°` rear-corner, `60/120 fps`, with audio).
2. **Dual-Rater Human Ceiling Measurement:** Minimum subset (`~50–100` strokes) for two club coaches to independently label so we report exact local **Cohen's κ / Krippendorff's α** right beside our model accuracy!
3. **Zero-Shot vs. Few-Shot Evaluation Matrix:** Exact table structure showing `OpenTTGames 90°` → `Real Club 90°` (arena shift) → `Real Club 40° Rear-Corner` (viewpoint shift) → `After 50-Stroke Active-Learning Adaptation`.

## Deliverable 5 — Ranked Action Plan (Top 3 Highest-ROI Upgrades Before/During Stage 4)
Rank the top 3 concrete upgrades by **Paper Novelty × LinkedIn Visual Impact × Implementation Effort**, flagging exact MIT/Apache-2.0 packages and any traps to skip.

Save the complete report as `z:\tischtennis\docs\research-reviews\stage3j-cross-view-multimodal-xai-and-vlm.md`.
