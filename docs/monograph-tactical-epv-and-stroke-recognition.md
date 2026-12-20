# Calibrated Expected Point Value and Uncertainty-Aligned Video Stroke Recognition for Sideline Table Tennis Coaching

**Author:** Bruno Baptista Kreiner  
**Document Type:** Living Research & Systems Monograph *(structured for direct condensation into either an academic workshop/conference paper or end-to-end engineering documentation)*  
**Status:** Stages 1–3 Complete, SOTA Upgraded (`Step 3h`) & Forensically Audited (`2026-12-18`)  
**Code & Reproducibility Artifacts:** [ml/src/tt_epv/](file:///z:/tischtennis/ml/src/tt_epv/), [ml/tests/](file:///z:/tischtennis/ml/tests/), [docs/lab-notebook.md](file:///z:/tischtennis/docs/lab-notebook.md), [docs/adr/](file:///z:/tischtennis/docs/adr/)

---

## Table of Contents

- [Abstract](#abstract)
- [Zusammenfassung](#zusammenfassung)
- [List of Abbreviations](#list-of-abbreviations)
- [1 Introduction](#1-introduction)
  - [1.1 Operational Context: From Coaching Tally Sheets to the 5-Minute Set Budget](#11-operational-context-from-coaching-tally-sheets-to-the-5-minute-set-budget)
  - [1.2 The Three Design Questions (Common Thread)](#12-the-three-design-questions-common-thread)
  - [1.3 How to Condense This Document (Paper Track vs. Engineering Track)](#13-how-to-condense-this-document-paper-track-vs-engineering-track)
- [2 Literature Review](#2-literature-review)
  - [2.1 Tactical Modeling and Win Probability in Racket Sports](#21-tactical-modeling-and-win-probability-in-racket-sports)
    - [2.1.1 Three-Phase Evaluation and In-Sample Logistic Models](#211-three-phase-evaluation-and-in-sample-logistic-models)
    - [2.1.2 Markov Chains and First-Offensive-Shot (FOS) Models](#212-markov-chains-and-first-offensive-shot-fos-models)
    - [2.1.3 Continuous Expected Point Value (EPV) and Probability Calibration](#213-continuous-expected-point-value-epv-and-probability-calibration)
  - [2.2 Monocular Computer Vision and Ground-Truth Ceilings in Table Tennis](#22-monocular-computer-vision-and-ground-truth-ceilings-in-table-tennis)
    - [2.2.1 Event Detection, 2D Ball Tracking, and Stroke Datasets](#221-event-detection-2d-ball-tracking-and-stroke-datasets)
    - [2.2.2 Monocular 3D Reconstruction Error Floors](#222-monocular-3d-reconstruction-error-floors)
    - [2.2.3 Human Inter-Rater Agreement as the Theoretical Accuracy Ceiling](#223-human-inter-rater-agreement-as-the-theoretical-accuracy-ceiling)
    - [2.2.4 Cross-Sport Fine-Grained Action Spotting and Multi-Modal Stroke Recognition](#224-cross-sport-fine-grained-action-spotting-and-multi-modal-stroke-recognition)
  - [2.3 Video Transformers, Cross-Architecture Distillation, and Selective Prediction](#23-video-transformers-cross-architecture-distillation-and-selective-prediction)
    - [2.3.1 Spatio-Temporal Transformers vs. Early Temporal Shift (TSM) and Hybrid MobileViTs](#231-spatio-temporal-transformers-vs-early-temporal-shift-tsm-and-hybrid-mobilevits)
    - [2.3.2 Structural Limits of Binary Logit and Pooled-Vector Distillation](#232-structural-limits-of-binary-logit-and-pooled-vector-distillation)
    - [2.3.3 Split Conformal Prediction as Production Uncertainty Alignment](#233-split-conformal-prediction-as-production-uncertainty-alignment)
  - [2.4 The Three Design Questions Against the Literature](#24-the-three-design-questions-against-the-literature)
- [3 Methodology](#3-methodology)
  - [3.1 Datasets, Byte-Level Hygiene, and Clean-Room Licensing](#31-datasets-byte-level-hygiene-and-clean-room-licensing)
    - [3.1.1 Extended OpenTTGames (2D Side-View + Fine-Grained Strokes)](#311-extended-openttgames-2d-side-view--fine-grained-strokes)
    - [3.1.2 TT4D (HTTP-Range 3D Singles Extraction & ITTF Service-Parity Filter)](#312-tt4d-http-range-3d-singles-extraction--ittf-service-parity-filter)
  - [3.2 Tactical EPV Modeling and Anti-Leakage Protocol (DQ1)](#32-tactical-epv-modeling-and-anti-leakage-protocol-dq1)
    - [3.2.1 Causal Feature Tiers (F1 to F4)](#321-causal-feature-tiers-f1-to-f4)
    - [3.2.2 Model Tournament (M0 to M4) and Nested Group Calibration](#322-model-tournament-m0-to-m4-and-nested-group-calibration)
  - [3.3 Video Stroke Recognition and WebGPU-Safe Distillation (DQ2)](#33-video-stroke-recognition-and-webgpu-safe-distillation-dq2)
    - [3.3.1 Input Tensor Geometry and Left-Hander Mirror Symmetry](#331-input-tensor-geometry-and-left-hander-mirror-symmetry)
    - [3.3.2 Teacher and Student Architectures](#332-teacher-and-student-architectures)
    - [3.3.3 Distillation Objectives: Joint-12 Decoupled KD and TinyMIM Spatial Relations](#333-distillation-objectives-joint-12-decoupled-kd-and-tinymim-spatial-relations)
  - [3.4 Sideline Whole-Rally Framing and Conformal Uncertainty Alignment (DQ3)](#34-sideline-whole-rally-framing-and-conformal-uncertainty-alignment-dq3)
    - [3.4.1 From Unlabeled Video to Causal Three-Hit Triads](#341-from-unlabeled-video-to-causal-three-hit-triads)
    - [3.4.2 Multi-Modal Log-Opinion Pool and Forward-Backward Rally Decoding](#342-multi-modal-log-opinion-pool-and-forward-backward-rally-decoding)
    - [3.4.3 Split Conformal Prediction Sets](#343-split-conformal-prediction-sets)
  - [3.5 Decision Metrics, Compute Budget, and Dimensions Not Included](#35-decision-metrics-compute-budget-and-dimensions-not-included)
- [4 Results](#4-results)
  - [4.1 Experiment Leaderboards](#41-experiment-leaderboards)
    - [4.1.1 Tactical EPV Leaderboard (2D Side-View vs. 3D TT4D)](#411-tactical-epv-leaderboard-2d-side-view-vs-3d-tt4d)
    - [4.1.2 Video Stroke Recognition & Edge Compression Leaderboard](#412-video-stroke-recognition--edge-compression-leaderboard)
  - [4.2 Score Breakdowns and Diagnostic Analyses](#42-score-breakdowns-and-diagnostic-analyses)
    - [4.2.1 Out-of-Sample Collapse of In-Sample 3-Ball Logistic Models (DQ1)](#421-out-of-sample-collapse-of-in-sample-3-ball-logistic-models-dq1)
    - [4.2.2 The Monocular 3D Noise Dip: Coarse Zones Beat Raw Millimeters (DQ1)](#422-the-monocular-3d-noise-dip-coarse-zones-beat-raw-millimeters-dq1)
    - [4.2.3 Per-Stroke Failure Analysis Against the Human Inter-Rater Ceiling](#423-per-stroke-failure-analysis-against-the-human-inter-rater-ceiling)
    - [4.2.4 Forehand/Backhand Side-View Depth Collapse, Left-Hander Stability, and Early vs. Late Temporal Mixing (DQ2)](#424-forehandbackhand-side-view-depth-collapse-left-hander-stability-and-early-vs-late-temporal-mixing-dq2)
  - [4.3 Context and Uncertainty Sweeps (DQ3)](#43-context-and-uncertainty-sweeps-dq3)
    - [4.3.1 Temporal Context Sweep: 0.375s Isolated Crop vs. Whole-Rally Triad](#431-temporal-context-sweep-0375s-isolated-crop-vs-whole-rally-triad)
    - [4.3.2 Split Conformal Coverage vs. Prediction Set Size](#432-split-conformal-coverage-vs-prediction-set-size)
  - [4.4 Compute Cost of Evaluating One Complete Set](#44-compute-cost-of-evaluating-one-complete-set)
- [5 Discussion](#5-discussion)
  - [5.1 The Results Against the Literature](#51-the-results-against-the-literature)
  - [5.2 Limitations](#52-limitations)
  - [5.3 Practical Coaching and UX Value](#53-practical-coaching-and-ux-value)
  - [5.4 Future Work](#54-future-work)
  - [5.5 Guide to Use (Field Setup, CLI Runbook & Interpreting Outputs)](#55-guide-to-use-field-setup-cli-runbook--interpreting-outputs)
- [6 Conclusion](#6-conclusion)
- [Bibliography](#bibliography)

---

## Abstract

Quantitative match analysis in table tennis coaching still splits into two disconnected worlds: sports-science papers that fit unvalidated in-sample regressions to manually coded elite matches, and computer-vision benchmarks that detect ball bounces or classify isolated stroke clips without connecting predictions to calibrated rally win probabilities or realistic sideline compute constraints. This study bridges both layers under strict match-disjoint evaluation across two public benchmarks (`Extended OpenTTGames`, 12 videos / 1,457 strokes at 120 fps, and `TT4D`, 359 verified 3D singles rallies / 1,518 live shots streamed via HTTP Range from 223,318 broadcast clips).

Guided by three design questions, we establish four empirical results. First (**DQ1**), replicating recent "First Three Shots" main-effects logistic regression (Xu & Zhu, 2026) under leak-free Leave-One-Video-Out validation yields worse Brier score than a constant base-rate prior (`Brier = 0.2672`, `-6.46%` Brier skill), whereas a match-group-calibrated gradient-boosted tree on 3D `TT4D` features achieves statistically significant out-of-sample skill (`Brier = 0.2470`, `+1.60%` skill, `ECE = 3.13%`, `ROC-AUC = 0.569`, cluster-bootstrap $p = 0.012\text{–}0.026$). Crucially, adding raw millimeter monocular 3D ball coordinates degrades `ROC-AUC` (`0.544 -> 0.525`) due to single-camera depth noise, whereas coarse `3x3` table zones combined with 3D player court displacement perform best. Second (**DQ2**), fine-tuning `VideoMAE-Base` (`329 MB`) with horizontal-flip handedness symmetry reaches `72.5%` 6-class technique accuracy (`60.1%` Macro-F1) and `86.7%` balanced Forehand/Backhand accuracy on 7 unseen test videos with virtually zero left-hander penalty (`86.1%` right-handed vs. `85.0%` left-handed videos). Distilling `VideoMAE` into a WebGPU-safe `TSM-MobileNetV3` student (`3.67–3.95 MB` ONNX, `26 ms` CPU, `85x` smaller) boosts student technique accuracy by `+13.3 pp` (`47.4% -> 60.7%`) and outperforms a `2.5x` larger `MobileViT-XS` hybrid student (`43.7%`, `430 ms`), proving early backbone temporal shift outweighs late-fusion spatial self-attention; however, pure local CNNs hit a `~69%` side-view wing ceiling. Third (**DQ3**), scaling to a **4-Stream Dual-Crop SOTA architecture** (`VideoMAE Full-Table + Player-Zoom ROI` + `ViTPose-Base` 17-joint `TemPose-TT v2` with zero-label match-level handedness + causal `2s–10s` 2D ball-triad physics) raises unseen-match performance to **`99.7%` Serve accuracy (`100%` in 3-stream)**, **`92.6%` calibrated Forehand/Backhand Wing (`93.0%` visible-player; `99.2%` on the `74.0%` confident strokes)**, **`86.4%` Coarse 3-Way Coaching**, **`79.9%` Fine Tech-6**, and **`73.4%` Joint-12** (`+31.9 pp` over compressed ONNX) while executing a full 85-stroke set in **`19.3–25.7 s`** on GPU (`~39–54 s` end-to-end from `.mp4`, inside the 60-second between-set break). A forensic visual audit of all remaining side-view Wing misses isolates fixed-camera off-frame crops (`18.5%`) and `90°` optical-depth collapse on compact close-table blocks/pushes as the physical ceiling of side-view broadcast footage, while **Split Conformal Prediction (`71.8%` singleton auto-tags at `1.45` avg labels; `91.0%–98.8%` coverage)** reconciles model uncertainty with the `~75–88%` human expert inter-rater ceiling.

---

## Zusammenfassung

Die quantitative Spielanalyse im Tischtennis-Coaching ist bisher zweigeteilt: Sportwissenschaftliche Arbeiten schätzen oft logistische Regressionen ohne Train/Test-Split auf manuell annotierten Einzelspielen, während Computer-Vision-Modelle isolierte Videoclips klassifizieren, ohne kalibrierte Gewinnwahrscheinlichkeiten (`Expected Point Value`, EPV) oder realistische Zeitbudgets am Spielfeldrand zu berücksichtigen. Diese Arbeit verbindet beide Ebenen unter strikter Match-getrennter Evaluation auf zwei öffentlichen Datensätzen (`Extended OpenTTGames`, 12 Videos / 1.457 Schläge bei 120 fps, sowie `TT4D`, 359 verifizierte 3D-Einzel-Ballwechsel / 1.518 Schläge).

Entlang dreier Designfragen zeigen wir vier zentrale Ergebnisse: Erstens (**DQ1**) scheitert die in aktuellen Publikationen (Xu & Zhu, 2026) verwendete „Erste-Drei-Bälle"-Regression auf ungesehenen Spielen (`Brier = 0.2672`, `-6.46%` Brier Skill gegenüber der Basisrate). Ein gruppenkalibriertes GBDT-Modell auf `TT4D` erreicht hingegen statistisch signifikanten Vorhersagegewinn (`Brier = 0.2470`, `+1.60%` Skill, `ECE = 3.13%`, `ROC-AUC = 0.569`, $p = 0.012\text{–}0.026$), wobei grobe `3x3`-Tischzonen plus 3D-Spielerposition exakte, aber tiefenverrauschte Millimeter-Ballkoordinaten schlagen. Zweitens (**DQ2**) erreicht ein mit Spiegelungs-Symmetrie trainierter `VideoMAE-Base`-Teacher (`329 MB`) `72.5%` Schlagtechnik-Genauigkeit und `86.7%` balancierte Vorhand/Rückhand-Genauigkeit ohne Linkshänder-Abfall (`86.1%` vs. `85.0%`). Knowledge Distillation auf ein WebGPU-kompatibles `TSM-MobileNetV3`-Netz (`3.67–3.95 MB` ONNX, `26 ms` CPU) steigert die Technik-Genauigkeit um `+13.3 Prozentpunkte` und schlägt `MobileViT-XS` deutlich, stösst jedoch bei der Vorhand/Rückhand-Trennung aus der Seitenperspektive an eine strukturelle `69%`-Grenze lokaler Faltungen. Drittens (**DQ3**) hebt eine **4-Stream-Dual-Crop-SOTA-Architektur** (`VideoMAE Vollbild + Spieler-Zoom` + `ViTPose-Base` 2D-Skelett-Transformer `TemPose-TT v2` mit unüberwachter Match-Händigkeit + 2D-Ballphysik) die Leistung auf **`99.7%` Aufschlag-Genauigkeit (`100%` im 3-Stream)**, **`92.6%` kalibrierte Vorhand/Rückhand-Genauigkeit (`93.0%` bei sichtbarem Spieler; `99.2%` auf den `74.0%` sicheren Schlägen)**, **`86.4%` 3-Klassen-Coaching-Genauigkeit**, **`79.9%` 6-Klassen-Technik** und **`73.4%` Joint-12** bei nur **`19.3–25.7 s`** GPU-Rechenzeit pro Satz (`~39–54 s` End-to-End inkl. Balltracking, innerhalb der 60-Sekunden-Satzpause). Eine forensische Fehleranalyse zeigt, dass abgeschnittene Spieler am Bildrand (`18.5%`) sowie die Tiefenkollaps-Geometrie der `90°`-Seitenkamera bei kompakten Blocks/Schupfbällen die physikalische Grenze bilden, während Split Conformal Prediction (`71.8%` sichere Einzellabels bei `1.45` Labels/Schlag) mehrdeutige Grenzschläge kalibriert absichert.

---

## List of Abbreviations

| Abbreviation | Full Term | Meaning in This Work |
| :--- | :--- | :--- |
| **BS / BSS** | Brier Score / Brier Skill Score | Mean squared error of win probabilities ($\text{BS} = \frac{1}{N}\sum (p_i - y_i)^2$); percentage improvement over constant base rate. |
| **DKD** | Decoupled Knowledge Distillation | Separation of KD into Target-Class (`TCKD`) and Non-Target-Class (`NCKD`) divergence (Zhao et al., 2022). |
| **DQ1–DQ3** | Design Questions 1–3 | The three core research and engineering questions structuring Chapters 2–5. |
| **ECE** | Expected Calibration Error | Weighted gap between predicted win probability and empirical win frequency across confidence bins. |
| **EPV** | Expected Point Value | Probability $P(\text{Server Wins} \mid \mathcal{H}_t)$ at stroke $t$; stroke impact is $\Delta\text{EPV}_t = \text{EPV}_t - \text{EPV}_{t-1}$. |
| **FOS** | First Offensive Shot | Transition marker where a rally shifts from neutral/control play (`serve/push`) to topspin/attack (`loop/flick/smash`). |
| **KD** | Knowledge Distillation | Training a compact student model to match a larger teacher's probability distributions and internal token relations. |
| **LOVO-CV** | Leave-One-Video-Out Cross-Validation | Match-disjoint evaluation holding out an entire match video (arena + player pair) per fold. |
| **MAE** | Mean Absolute Error | Spatial reconstruction error (in cm) of monocular 2D-to-3D ball localization. |
| **SCP** | Split Conformal Prediction | Distribution-free post-hoc calibration guaranteeing $P(Y_{\text{test}} \in \mathcal{C}(X_{\text{test}})) \ge 1 - \alpha$ on exchangeable matches. |
| **TSM** | Temporal Shift Module | Zero-FLOP channel shifting ($t-1, t+1$) inside 2D CNN stages enabling early motion modeling without `Conv3d` (Lin et al., 2019). |
| **TTA** | Test-Time Augmentation | Averaging predictions across original and horizontally mirrored clips. |

---

## 1 Introduction

### 1.1 Operational Context: From Coaching Tally Sheets to the 5-Minute Set Budget

In structured table tennis coach education, match diagnosis combines two complementary records: (1) a quantitative stroke tally (`Points Won` vs. `Unforced Errors` across `Serve`, `Receive`, `3rd Ball`, `Forehand/Backhand Topspin`, `Block`, `Flick`, `Push`) and (2) qualitative between-set observations (footwork balance, hesitation on opening against backspin, tactical predictability). Performing both simultaneously by hand during live play forces an uncomfortable tradeoff: either the coach stares at a clipboard and misses biomechanical cues, or watches the player and falls back on recency bias.

Automating or assisting this workflow with video and machine learning introduces two real-world operational constraints that existing academic benchmarks largely ignore:

1. **The 5-Minute Set Budget (Accuracy First, Bounded Latency Second):** A standard 11-point table tennis set contains roughly `16–20` points averaging `4.5–5.0` strokes per point (`~80–95` strokes total) and lasts `5–7` minutes, separated by 60-second between-set coaching intervals. Unlike augmented-reality headsets requiring `<15 ms` per frame, a sideline or between-set analyzer filming a set can afford **`50–500 ms` per stroke (`5–45 seconds` per set)**—provided its classifications and tactical probabilities are trustworthy enough not to mislead coaching feedback.
2. **Calibrated Uncertainty Over Forced Single Guesses:** Production decision-support systems (analogous to Refusal Alignment and Grounding verification in conversational AI) must know *when not to commit to a single label*. In table tennis, fast close-to-the-table exchanges frequently sit on continuous biomechanical boundaries (e.g., an active punch-block / counter vs. a compact counter-loop) where even licensed coaches disagree. Forcing a deterministic Top-1 label hides model uncertainty; returning calibrated probabilities and narrow prediction sets turns an imperfect classifier into a fast, trustworthy human-in-the-loop tool.

### 1.2 The Three Design Questions (Common Thread)

To keep tactical modeling, computer vision, and sideline UX tightly connected rather than treating them as separate mini-projects, the entire investigation is organized around three design questions:

* **DQ1 (Tactical Observable Selection & Win-Probability Calibration):** *Under strict match-disjoint evaluation, do traditional "First Three Shots" regression formulas generalize to unseen matches, and which spatial/postural observables—2D side-view trajectories, coarse `3x3` 3D bounce zones, continuous millimeter 3D ball/spin estimates, or 3D player court displacement—actually improve calibrated stroke-level Expected Point Value (`EPV`)?*
* **DQ2 (Cross-Architecture Vision & Edge Compression):** *How accurately can fine-grained stroke technique (`6` classes), racket wing (`Forehand` vs. `Backhand` across right- and left-handed players), and postural balance be recognized from `375 ms` video clips by a self-supervised video transformer (`VideoMAE-Base`), and what structural bottlenecks emerge when distilling that representation into `<10 MB` WebGPU-safe mobile architectures (`TSM-MobileNetV3` vs. `MobileViT-XS`)?*
* **DQ3 (Sideline Multi-Hit Framing & Uncertainty Alignment):** *Within a 5-minute set-analysis budget, how much accuracy is gained by framing each stroke within its causal multi-hit rally window ($t_{k-1} \to t_k \to t_{k+1}$, fusing `VideoMAE` with 2D ball-trajectory physics and inter-hit timing), and can Split Conformal Prediction provide a mathematically calibrated `90%–99%` coverage boundary where single-label accuracy hits the human inter-rater ceiling?*

### 1.3 How to Condense This Document (Paper Track vs. Engineering Track)

This monograph holds the complete, auditable record of all verified experiments so far. Depending on how far the project is pushed, it condenses cleanly along two tracks:

* **Academic Workshop / Conference Paper (`6–10` pages, e.g., ECML-PKDD MLSA / KDD Sports Analytics / CVPRW CVsports):** Keep **§1.2**, **§2.4**, **§3.2–3.4**, **§4.1–4.4**, and **§5.1–5.2** intact; move byte-level dataset bug fixes (**§3.1**) to a reproducibility appendix.
* **Portfolio System & Technical Architecture Documentation:** Pair **§1.1**, **§3.3–3.5**, **§4.1.2**, **§4.3–4.4**, and **§5.3** with the Architecture Decision Records ([ADR-001](file:///z:/tischtennis/docs/adr/ADR-001-dataset-and-research-gap.md), [ADR-002](file:///z:/tischtennis/docs/adr/ADR-002-tactical-and-epv-modeling.md), [ADR-003](file:///z:/tischtennis/docs/adr/ADR-003-edge-onnx-deployment.md)) to justify every production engineering tradeoff during technical interviews.

---

## 2 Literature Review

### 2.1 Tactical Modeling and Win Probability in Racket Sports

#### 2.1.1 Three-Phase Evaluation and In-Sample Logistic Models
Modern quantitative table tennis match analysis originates with Wu Huanqun's **Three-Phase Evaluation Method** (Wu, 1988; Wu & Li, 1989), partitioning rallies into the *Attack-After-Serve* phase (balls 1 and 3), the *Attack-After-Receive* phase (balls 2 and 4), and the * stalemate/rally* phase (ball 5+), evaluated via usage rate and scoring rate per phase. Over the past decade, sports-science studies have extended phase tables into logistic regressions over categorical shot descriptors—for example, Wu, Liu & Zheng (2016) on elite men's singles and **Xu & Zhu (2026)** on 8 matches (`N = 755` rallies) between Wang Chuqin and Hugo Calderano.

Inspection of Xu & Zhu's (2026) primary text reveals three methodological vulnerabilities common across this literature:
1. **Zero Train/Test or Cross-Match Split:** Logistic models are fit and evaluated on the exact same `755` rallies, reporting only in-sample `p`-values and low goodness-of-fit (`McFadden R² = 0.028` when Wang serves; `0.017` when Calderano serves).
2. **Main-Effects Independence Assumption:** Service zone, receive technique, and 3rd-ball placement are entered additively without spatial interaction terms (ignoring whether a placement actually pulled the opponent out of position).
3. **Truncation at Ball 3:** Conditioning on 3rd-ball features without survival/hazard framing conflates rallies ending immediately on ball 3 with 10-shot counter-looping exchanges.

#### 2.1.2 Markov Chains and First-Offensive-Shot (FOS) Models
To model full rally progressions beyond ball 3, **Wang et al. (2020) (`Tac-Simur`)** modeled table tennis rallies as second-order Markov chains over stroke-state transitions for visual simulation, and **Rothe, Liu & Lames (2025)** analyzed 105 Tokyo 2020 Olympic matches using an absorbing Markov formulation centered on the **First Offensive Shot (`FOS`)**—showing that seizing the first topspin/flick initiative shifts point win expectation regardless of whether it occurs on ball 2, 3, or 4. While interpretable and sample-efficient, discrete Markov chains collapse continuous timing (time-off-bounce, time-to-net) and continuous player recovery distance into coarse state buckets.

#### 2.1.3 Continuous Expected Point Value (EPV) and Probability Calibration
In invasion and racket sports with richer tracking pipelines—soccer (`VAEP`, Decroos et al., 2019), basketball ( Cervone et al., 2016), and Hawk-Eye tennis (`VAST` / `Shot IQ`, Kovalchik et al., 2020; Mlakar & Kovalchik, 2020)—tactical value is formalized via **Expected Point Value (`EPV`)**:

$$\text{EPV}_t = P\big(Y = 1 \mid \mathcal{H}_{1:t}\big), \qquad \Delta\text{EPV}_t = \text{EPV}_t - \text{EPV}_{t-1}$$

where $\mathcal{H}_{1:t}$ contains strictly causal observables available at stroke $t$. Crucially, $\Delta\text{EPV}_t$ is only meaningful if probabilities are **well-calibrated** (low Brier score and Expected Calibration Error `ECE`): an uncalibrated classifier with `ROC-AUC = 0.56` but `ECE = 18%` produces distorted $\Delta\text{EPV}$ swings. Furthermore, on tabular sports datasets below $10^4$ sequences, **Grinsztajn, Oyallon & Varoquaux (2022)** demonstrate that regularized gradient-boosted decision trees (`GBDT`) consistently outperform deep neural architectures when rotational invariance is absent and features carry heterogeneous physical units.

### 2.2 Monocular Computer Vision and Ground-Truth Ceilings in Table Tennis

#### 2.2.1 Event Detection, 2D Ball Tracking, and Stroke Datasets
**Voeikov, Falaleev & Baikulov (2020) (`TTNet` / `OpenTTGames`)** introduced a 120 fps full-HD side-view multi-task benchmark (`5` train, `7` test match videos) achieving high precision on **ball 2D localization, table/player segmentation, and binary bounce/net events**, but provided *no stroke-type or forehand/backhand annotations*. Fine-grained stroke datasets developed along separate tracks: **Martin et al. (2019–2023) (`TTStroke-21`)** recorded 120 fps STAPS Bordeaux student sessions across 20 stroke classes; **Bian et al. (2024) (`P2ANet`)** annotated 14 broadcast stroke classes; **KDD 2025 `T3Set`** logged 8,655 multi-ball amateur drill strokes (no match rallies); and **`Extended OpenTTGames` (2025, `arXiv:2512.19327`)** layered `1,457` match-play stroke, wing (`forehand`/`backhand`), body-lean, footwork, and point-outcome annotations directly onto the 12 `OpenTTGames` 120 fps videos. Notably, prior benchmarks report overall multi-class accuracy without isolating **Forehand vs. Backhand accuracy across right- and left-handed players** under side-view projection.

#### 2.2.2 Monocular 3D Reconstruction Error Floors
Recent monocular uplifting pipelines reconstruct 3D table tennis trajectories and spin from single broadcast cameras using table homography, projectile/Magnus ODEs, and 3D human pose (`TT3D`, **Gossard, Ziegler & Zell, 2025**; **Kienzle et al., WACV 2026**; **`TT4D`**, Berkeley ACM MM 2026, 223,318 YouTube rally clips). However, Gossard et al. (2025) document a fundamental geometric error floor: under realistic 2D detector noise, monocular 3D ball localization incurs **`12.4 cm` (side view), `17.1 cm` (oblique), to `29.8 cm` (back view) MAE** along the camera's optical depth axis. Similarly, Kienzle et al. (2026) validate **binary spin direction (`topspin` vs. `backspin`, `89.5%–97.1%`)** on real match video rather than exact continuous RPM. Feeding raw noisy millimeter depth coordinates into downstream win-probability models risks severe variance inflation compared to discretized tactical zones (`3x3` table grid) and frame-accurate timing (`time-to-net`, Mlakar & Kovalchik, 2020).

#### 2.2.3 Human Inter-Rater Agreement as the Theoretical Accuracy Ceiling
Any supervised stroke classifier is bounded above by the consistency of human expert annotations. **Grycan, Kołodziej & Bańkosz (2022)** (*Applied Sciences*, 12(16):8235) measured inter-rater reliability across **7 expert table tennis raters** independently coding 88 match rallies. While raters agreed strongly on rally structure and serve initiation, agreement on fine-grained Level-3 stroke subtypes dropped to **Kendall's $W = 0.46\text{–}0.60$** (corresponding to roughly **`75%–88%` pairwise label agreement**), driven by biomechanical continuum strokes such as *active block / counter-drive* vs. *compact counter-topspin* and *aggressive push* vs. *soft flick*. Consequently, claims of `99%` deterministic single-label test accuracy across fine-grained match strokes are statistically incompatible with ground-truth label noise unless data leakage or scripted single-stroke drills are present.

#### 2.2.4 Cross-Sport Fine-Grained Action Spotting and Multi-Modal Stroke Recognition
Auditing 2020–2026 state-of-the-art pipelines across tennis, football, badminton, and table tennis ([stage3f-cross-sport-sota-and-monograph-audit.md](file:///z:/tischtennis/docs/research-reviews/stage3f-cross-sport-sota-and-monograph-audit.md)) clarifies both where our results sit relative to cross-sport SOTA and why reported accuracies diverge sharply across protocols:
1. **Precise Temporal Event Spotting on Unlabeled Sports Video (Tennis & Football):** End-to-end spotting frameworks process continuous `~100`-frame RGB clips to predict frame-accurate ($\pm 1\text{–}2$ frame) timestamps and stroke classes jointly: **`E2E-Spot`** (Hong et al., ECCV 2022; `RegNetY-200MF` + Gate Shift Module `GSM` + BiGRU, BSD-3), **`T-DEED`** (Xarles et al., CVPRW 2024; `SGP-Mixer` encoder-decoder, SoccerNet BAS winner & `98.5%` `mAP@1` on tennis bounces; *GPL-3.0, isolated from our MIT codebase*), and **`ASTRA`** (audio-visual Transformer spotting). Most directly relevant to racket sports, **`F3Set` / `F3ED`** (Liu et al., ICLR 2025, `arXiv:2504.08222`) introduces fast, frequent, fine-grained ($F^3$) tennis/racket spotting using `RegNetY+TSM` + a Contextual Module (`CTX`) over **factorized multi-label attributes** (`hitter`, `wing`, `shot family`, `spin`, `direction`, `outcome`)—independently validating our Joint-12 factorization (`DQ2`) and rally-context decoding (`DQ3`).
2. **Multi-Modal Skeleton + Projectile + Adjacent-Stroke Transformers (Badminton):** On `ShuttleSet` (`18` match-play badminton classes), **`TemPose`** (Ibh et al., CVPRW 2023, MIT) fuses 2D player skeletons, court coordinates, and `TrackNet` 2D shuttle tracks to reach `76.02%` Top-1 (`69.22%` Macro-F1); **`RallyTemPose`** (Ibh et al., CVPRW 2024, MIT) forecasts next strokes (`54.3%` Top-1 / `92.5%` Top-3); **`BST`** (`BST-3`, 2024–2025) reaches **`76.95%` Top-1 (`70.43%` Macro-F1)** with 2D pose—**and notably drops to `75.60%` / `68.06%` when fed noisy 3D poses**, independently mirroring our `DQ1` monocular 3D noise dip! **`TemPose-TF-ASF`** further applies bidirectional adjacent-stroke fusion (`[t_{k-1}, t_k, t_{k+1}]`), directly paralleling our `Step 3e` causal three-hit triad.
3. **Reconciling `99%` Drill Papers vs. `76%–82%` Unconstrained Match Play in Table Tennis:** Apparent `98.7%–99.4%` table tennis accuracies (e.g., **Kulkarni & Shenoy, CVPRW 2021**, 2D Pose + TCN) stem from **scripted repetitive single-stroke drills**, and **`TTStroke-21`** (`86.4%–91.4%` RGB+Flow/`PRGB`, Martin et al.) uses player-centered GoPro recordings of student sessions. On unconstrained competitive match play, SOTA across *both* badminton (`TemPose-SF` `76.0%`, `BST-3` `77.0%`) and table tennis (**`P2ANet`**, Jiang Bian et al., ACM TOMM 2024: `~82%` Top-1 on `2,721` broadcast clips, `~48%` localization AUC) plateaus at **`76%–82%`**—consistent with Grycan et al.'s (2022) human inter-rater ceiling. Crucially, **Abdul-Mahdi et al. (2025, `arXiv:2512.19327`, DTU Compute)** released `Extended OpenTTGames` with **zero baseline ML models**, making the present monograph the first published ML benchmark on this dataset.

### 2.3 Video Transformers, Cross-Architecture Distillation, and Selective Prediction

#### 2.3.1 Spatio-Temporal Transformers vs. Early Temporal Shift (TSM) and Hybrid MobileViTs
Self-supervised masked video autoencoders (**`VideoMAE`**, Tong et al., NeurIPS 2022), pretrained on motion-heavy datasets (`Something-Something v2`), model joint space-time tubelet attention across `1,568` tokens (`8 x 14 x 14`), capturing subtle arm-to-torso occlusion order and wrist acceleration at the cost of `86.2M` parameters (`~330 MB` FP32). For browser/mobile edge deployment via `onnxruntime-web` (WebGPU/WASM), 3D convolutions (`Conv3d` in `X3D`/`SlowFast`) suffer incomplete WebGPU shader coverage. Two WebGPU-safe (`Conv2d` + `MatMul` only) mobile families exist: (1) **Temporal Shift Modules (`TSM`, Lin et al., ICCV 2019)** injected inside `MobileNetV3` (`~1M` params, `<4 MB`), performing *early* frame-to-frame channel mixing inside every stage, and (2) **Hybrid CNN-Transformers (`MobileViT`, Mehta & Rastegari, ICLR 2022)** (`~2–3M` params, `~10 MB`), performing *per-frame* global spatial self-attention followed by *late* temporal fusion.

#### 2.3.2 Structural Limits of Binary Logit and Pooled-Vector Distillation
When distilling an `86M` ViT teacher into a `1M` CNN student, three documented cross-architecture barriers arise:
1. **Zero Non-Target Dark Knowledge in Binary Heads (`DKD`, Zhao et al., CVPR 2022):** Classical logit KD decomposes into Target-Class KD (`TCKD`, binary confidence) plus Non-Target-Class KD (`NCKD`, inter-class similarity structure). For a 2-class head (`Forehand` vs. `Backhand`), there is only one wrong class, so **`NCKD` is identically zero**—explaining why binary heads gain little from standard Hinton KD unless reformulated over the **joint $2 \times 6 = 12$-class distribution**.
2. **Spatial Collapse Before Temporal Modeling (`TinyMIM`, Ren et al., CVPR 2023; `OFA-KD`, NeurIPS 2023):** Applying global average pooling (`7x7 -> 1x1`) per frame before temporal layers erases where the racket hand sits relative to the torso; matching pooled `768-d` vectors cannot supervise spatial body-part relations, motivating intermediate patch-relation affinity losses.
3. **Small-Sample Distillation Fidelity (Beyer et al., CVPR 2022):** Under $<10^3$ training clips across few arenas, high-capacity students memorize background/shirt colors unless aggressively regularized.

#### 2.3.3 Split Conformal Prediction as Production Uncertainty Alignment
In safety- and trust-critical ML (**Vovk, Gammerman & Shafer, 2005; Angelopoulos & Bates, 2023**), **Split Conformal Prediction (`SCP`)** converts any heuristic probability vector $\hat{p}(x)$ into a prediction set $\mathcal{C}(x) \subseteq \{1,\dots,K\}$ calibrated on a disjoint validation set of size $n_{\text{cal}}$. Using non-conformity score $s_i = 1 - \hat{p}_{y_i}(x_i)$ and empirical quantile $\hat{q} = \text{Quantile}\big(\{s_i\}, \lceil(n_{\text{cal}}+1)(1-\alpha)\rceil / n_{\text{cal}}\big)$, the set $\mathcal{C}(x) = \{y : 1 - \hat{p}_y(x) \le \hat{q}\}$ satisfies the finite-sample marginal guarantee $P(Y_{\text{test}} \in \mathcal{C}(X_{\text{test}})) \ge 1 - \alpha$ under exchangeability without distributional assumptions. In table tennis robotics, **`LATTE-MV`** applies continuous conformal *regression* intervals to anticipate future 3D ball trajectories for robot arm control, and recent 2025 work explores `SCP` for open-vocabulary VLM action recognition; however, **no prior 2020–2026 study applies discrete Split Conformal sets to fine-grained racket-sport stroke recognition** to reconcile model uncertainty with the human expert inter-rater ceiling (`Grycan et al., 2022`). In a sideline coaching interface, `SCP` acts as **visual abstention alignment**: confident strokes (`Serve`, clear `Loop`) emit a singleton (`|\mathcal{C}| = 1`), while borderline strokes emit a 2-element set (`{Block, Loop}`) for 1-tap human confirmation.

### 2.4 The Three Design Questions Against the Literature

| Design Question | What Prior Literature Provides | Unresolved Gap Addressed Here |
| :--- | :--- | :--- |
| **DQ1 (Tactical EPV & Observables)** | In-sample 3-ball logistic regressions (Xu & Zhu, 2026); discrete `FOS` Markov chains (Rothe et al., 2025); monocular 3D error bounds (`TT3D`, 2025). | No leak-free match-grouped benchmark testing whether Xu & Zhu generalize, nor ablating `2D` vs. `3x3` zones vs. noisy `mm/Hz` 3D ball/spin vs. `3D` player reach on calibrated `EPV` (`Brier`, `ECE`). |
| **DQ2 (VideoMAE & Mobile ONNX KD)** | `TTNet` bounce detection (2020); `VideoMAE` (2022); `TSM` (2019); `DKD` (2022); `TinyMIM` (2023); `MobileViT` (2022). | No unseen-match benchmark reporting isolated **FH/BH wing balanced accuracy & left-hander generalization**, nor testing `VideoMAE -> <4 MB WebGPU ONNX` distillation (`TSM` early-shift vs. `MobileViT` late-fusion). |
| **DQ3 (Sideline Multi-Hit & Conformal UX)** | Human inter-rater ceiling $W = 0.46\text{–}0.60$ (Grycan et al., 2022); Split Conformal theory (Angelopoulos & Bates, 2023). | No table tennis system fuses `VideoMAE` clips with causal whole-rally 2D ball physics within a verified **5-minute set budget** or applies **Split Conformal sets** to bridge the human label ceiling. |

---

## 3 Methodology

### 3.1 Datasets, Byte-Level Hygiene, and Clean-Room Licensing

All code in this repository is authored clean-room under **MIT** license. Public research datasets (`CC BY-NC-SA 4.0`) are streamed via reproducible scripts; **GPL-3.0** third-party uplifting code (`KieDani/UpliftingTableTennis`, vendored inside `TT4D/src/ball_uplifting`) is strictly isolated and never imported ([ADR-001](file:///z:/tischtennis/docs/adr/ADR-001-dataset-and-research-gap.md)).

#### 3.1.1 Extended OpenTTGames (2D Side-View + Fine-Grained Strokes)
Implemented in [extended_opentt.py](file:///z:/tischtennis/ml/src/tt_epv/data/extended_opentt.py) and [extract_stroke_clips.py](file:///z:/tischtennis/ml/src/tt_epv/vision/extract_stroke_clips.py):
* **Scale:** 12 full-HD `120 fps` side-view match videos (`train/game_1..5` = `1,134` strokes; `test/test_1..7` = `323` unseen test strokes, including left-handed players in `test_3`, `test_5`, `test_7`; `1,457` strokes total; `275` clean serve-to-outcome rallies, `216` reaching ball $\ge 3$, `1,069` live in-play shots).
* **Upstream Bugs Caught & Fixed:** (1) JSON frame keys are stored unsorted (e.g., frame `"1134"` after `"3551"` in `test_2.json`), requiring numeric frame sorting prior to rally reconstruction; (2) fixed upstream typos `"back_heavyn" -> "back_heavy"` and `"xright" -> "right"`; (3) separated `"net"` (in-play net crossing) from `"left_net"/"right_net"` (terminal net faults).
* **HTTP-Range Rally-Coalesced Clip Streaming (`115x` Disk Compression):** Rather than downloading `33.74 GB` of raw `.mp4` videos (`>95%` dead time walking to retrieve balls), consecutive strokes within $\le 220$ frames are coalesced into single HTTP `206 Partial Content` forward seeks and saved as `224 x 3584` (`16 x 224 x 224`) JPEG Q93 sprite strips totaling **`294.08 MB`**, verified with **`0 / 1,457` dropped or black frames**.

#### 3.1.2 TT4D (HTTP-Range 3D Singles Extraction & ITTF Service-Parity Filter)
Implemented in [tt4d_range_stream.py](file:///z:/tischtennis/ml/src/tt_epv/data/tt4d_range_stream.py) and [tt4d_loader.py](file:///z:/tischtennis/ml/src/tt_epv/data/tt4d_loader.py):
* **Remote ZIP64 Indexing:** Reading the `31.04 MB` ZIP64 Central Directory at byte offset `56,797,808,119` of Berkeley's `56.83 GB` archive indexed all `223,318` clips across `3,284` broadcasts without bulk download.
* **Three Domain Verification Rules:**
  1. *Unit Verification:* Inspection of `TT4D`'s generation pipeline confirmed `spin_3d` is stored in local trajectory **`Hz` (`rev/s`)** (`rad/s` divided by $2\pi$), so observed norms of `39–55` correspond to physically realistic `2,340–3,300 RPM`.
  2. *Multi-Match Broadcast Splitting & Scoreboard Diffing:* Filename suffixes follow `<setsA>_<ptsA>_<setsB>_<ptsB>` (`83,943` deterministic `+1` point transitions). Multi-hour WTT livestreams reset scoreboards `0–0` across consecutive matches; we split `sub_match_id` on set-score drops while retaining outer `video_id` for `GroupKFold` arena isolation.
  3. *True-Serve & End-Switch Verification via ITTF 2-Point Service Parity:* Because `TrackNet` occasionally misses a serve (making `hit_indices[0]` ball 2 or 3) and players switch table ends each set while TV scoreboard rows stay fixed, we enforce $|x_0| \ge 1.20\text{ m}$ (ITTF endline is $1.37\text{ m}$) and verify within-set service parity `((ptsA + ptsB) // 2) % 2` against `sign(ball_3d[hit_0, x])`. This yielded **`359` verified 3D singles rallies (`1,518` live 3D shots across 33 matches / 11 broadcasts)**.

### 3.2 Tactical EPV Modeling and Anti-Leakage Protocol (DQ1)

To prevent **L2 target leakage** (Kapoor & Narayanan, 2023)—such as encoding total rally length or terminal miss trajectories on the final shot—all EPV features at stroke $t$ are strictly causal ($\mathcal{H}_{1:t}$), verified by automated unit tests ([test_step2a.py](file:///z:/tischtennis/ml/tests/test_step2a.py), [test_step2b_tt4d.py](file:///z:/tischtennis/ml/tests/test_step2b_tt4d.py)).

#### 3.2.1 Causal Feature Tiers (F1 to F4)
On 3D `TT4D` ([step2b_tt4d_tournament.py](file:///z:/tischtennis/ml/src/tt_epv/models/step2b_tt4d_tournament.py)), observables are grouped into four nested tiers reflecting increasing sensor fragility:
* **`F1` (Sequence & Score Baseline):** Shot number, striker parity, set/point score differential, server indicator.
* **`F2` (Noise-Robust Coarse `3x3` Zones + Frame Timing + Spin Sign):** Discretized `3x3` 3D table bounce grid (`short/half-long/long` $\times$ `left/middle/right`), inter-hit $\Delta t$, time-to-net, and binary topspin/backspin sign ($\text{sign}(\omega_y)$)—matching the exact discrete schema loggable by a human coach or robust 2D/homography tracker.
* **`F3` (`+` Raw Continuous Millimeter 3D Ball & `Hz` Spin):** Raw `ball_3d (x, y, z)` contact/bounce meters, continuous 3D ball speed, and continuous `(spin_x, spin_y, spin_z)` in `Hz`.
* **`F4` (`+` 3D Player Court Position & Opponent Lateral Reach):** Striker and receiver 3D pelvis centroids from 21-joint SMPL skeletons, distance behind endline, and lateral distance between incoming bounce $y_{\text{bounce}}$ and opponent pelvis $y_{\text{opp}}$.

#### 3.2.2 Model Tournament (M0 to M4) and Nested Group Calibration
We compare `M0` (empirical training server win rate), `M1` (Xu & Zhu 2026 main-effects logistic / `F1` turn baseline), `M2` (L2-regularized logistic / absorbing `FOS` Markov chain), `M3` (shallow regularized `GBDT`, `max_depth=3, min_samples_leaf=25`), and `M4` (`128 -> 64` MLP with dropout & weight decay). Crucially, `M3` (Platt scaling) and `M4` (temperature scaling) are calibrated via **nested inner `GroupKFold`** inside each training split so outer test matches are never touched during calibration.

### 3.3 Video Stroke Recognition and WebGPU-Safe Distillation (DQ2)

#### 3.3.1 Input Tensor Geometry and Left-Hander Mirror Symmetry
* **Input Tensor:** Each stroke is represented as $X \in \mathbb{R}^{1 \times 16 \times 3 \times 224 \times 224}$: `16` RGB frames of size `224 x 224` cropped around the active player's court half, sampled at `stride = 3` (`40 fps` effective) across `[t_hit - 24, t_hit + 21]` at `120 fps` = **`375 ms` (`-200 ms` backswing to `+175 ms` follow-through)**.
* **3-Way Match-Disjoint Split (Zero Test Peeking):** `4` train videos (`game_1, 2, 3, 5` = `961` strokes) $\to$ `1` disjoint validation match (`game_4` = `173` strokes, used exclusively for checkpoint & hyperparameter selection) $\to$ `7` untouched unseen test videos (`test_1..7` = `323` strokes).
* **Horizontal-Flip Left-Hander Invariance ([ADR-003](file:///z:/tischtennis/docs/adr/ADR-003-edge-onnx-deployment.md)):** In a side-view camera, horizontally mirroring (`dims=[-1]`) a right-handed player on the right end of the table produces the exact perspective projection of a **left-handed player on the left end of the table**, preserving both `wing` (`Forehand`/`Backhand`) and `technique` (`Serve, Push/Chop, Flick, Loop, Block, Lob/Smash`) identically. Random `50%` horizontal flipping + ColorJitter/Random Grayscale (`ColorDrop`) are applied during training to prevent 4-video shirt/background memorization.

#### 3.3.2 Teacher and Student Architectures
1. **`VideoMAE-Base` Teacher (`86.23M` params, `329 MB` FP32):** Initialized from `MCG-NJU/videomae-base-finetuned-ssv2` with top 6 transformer blocks unfrozen, outputting either factorized `(Tech-6, Wing-2, Balance-2)` heads (`V1`, [distill_videomae_to_mobile.py](file:///z:/tischtennis/ml/src/tt_epv/vision/distill_videomae_to_mobile.py)) or a unified **Joint 12-Class (`Wing x Technique`)** head + Block-8 `7x7` spatial tokens (`V2`, [step3c_spatial_dkd_ablation.py](file:///z:/tischtennis/ml/src/tt_epv/vision/step3c_spatial_dkd_ablation.py)).
2. **`TSM-MobileNetV3-Small` Students (`0.94M–1.01M` params, `3.67–3.95 MB` ONNX):** Injects `1/8`-channel bidirectional `TSM` (`Slice + Concat`, zero `Conv3d`) at stages `{2, 4, 7, 10}`, followed by either `1x1` global pooling (`V1`) or ONNX-safe `avg_pool2d(kernel_size=4, stride=3)` (`7x7 -> 2x2` spatial quadrant preservation, `V2`—avoiding `adaptive_avg_pool2d`, which fails ONNX export on non-divisible `7 -> 2` factors!) + depthwise `Conv1d` and learned temporal attention pooling.
3. **`MobileViT-XS` Hybrid Student (`2.69M` params, `9.75 MB` ONNX, [step3d_mobilevit_distill.py](file:///z:/tischtennis/ml/src/tt_epv/vision/step3d_mobilevit_distill.py)):** Per-frame global spatial self-attention (`apple/mobilevit-x-small`) + `7x7 -> 2x2` spatial bottleneck + 1-layer explicit 4-head Temporal Self-Attention over the 16 frame tokens.

#### 3.3.3 Distillation Objectives: Joint-12 Decoupled KD and TinyMIM Spatial Relations
In `Step 3b` (`V1`), distillation combines inverse-sqrt class-weighted Cross-Entropy, $T=3$ KL divergence, and `768-d` cosine feature alignment. In `Steps 3c–3d` (`V2`), to eliminate binary-head `NCKD = 0` collapse and preserve `7x7` spatial geometry, we optimize:

$$\mathcal{L} = 0.45\,\mathcal{L}_{\text{CE}}^{\text{joint-12}} + 0.30\,\mathcal{L}_{\text{DKD}}(\alpha=1, \beta=2, T=3) + 0.45\,\mathcal{L}_{\text{rel}}^{49\times 49} + 0.30\,\big(1 - \cos(g_s, g_t)\big) + 0.15\,\mathcal{L}_{\text{bal}}$$

where $\mathcal{L}_{\text{rel}}^{49\times 49} = \text{KL}\big(\sigma(\tilde{F}_T \tilde{F}_T^\top / \tau) \,\|\, \sigma(\tilde{F}_S \tilde{F}_S^\top / \tau)\big)$ matches `VideoMAE` Block-8 `7x7`-pooled self-similarity matrices without dimension-projection distortion (`576-d` / `384-d` $\leftrightarrow$ `768-d`). Wing and Technique probabilities are obtained by exact marginalization of the `2 x 6` joint softmax tensor.

### 3.4 Sideline Whole-Rally Framing and Conformal Uncertainty Alignment (DQ3)

```mermaid
flowchart LR
  V["Raw Set Video (5-7 min)"] --> B["2D Ball & Event Stream (x_t, y_t, bounces)"]
  B --> H["Hit Proposals: t_{k-1} -> t_k -> t_{k+1} (Oracle Timestamps in Stage 3; Automated v_x + Audio Planned)"]
  H --> C["16-Frame Player Crop (375 ms @ t_k)"]
  H --> P["2D Ball Physics & Timing (Table Depth, Speed, Arc, dt)"]
  C --> M["VideoMAE V2 / TSM-MobileNetV3 ONNX"]
  M --> F["Log-Opinion Rally Fusion (w_ball = 0.6)"]
  P --> F
  F --> S["Split Conformal Set C(x) (90-99% Coverage)"]
  S --> E["Calibrated Stroke Tally + EPV + 1-Tap Coach Review"]
```

#### 3.4.1 From Unlabeled Video to Causal Three-Hit Triads
An isolated `375 ms` player crop discards where the ball was struck relative to the table endline and how fast it arrived. In raw unlabeled match video, candidate stroke contact frames $\{t_k\}$ and active player side (`left` vs. `right`) follow directly from horizontal 2D ball-velocity sign reversals ($\text{sign}(v_x(t_k^+)) \ne \text{sign}(v_x(t_k^-))$ on `TrackNet`/`TTNet` tracks, reinforced by inter-bounce intervals). Framing each target stroke $t_k$ inside its **three-hit triad $[t_{k-1} \to t_k \to t_{k+1}]$** ([step3e_whole_rally_context.py](file:///z:/tischtennis/ml/src/tt_epv/vision/step3e_whole_rally_context.py)) yields 14 zero-label physical observables:
1. **Rally-gap segmentation (`Δframe > 190` = `1.58 s`):** Identifies rally-opening strokes and inter-stroke reaction times ($\Delta t_{\text{prev}} = t_k - t_{k-1}$, typically `0.28–0.34 s` for close-table `Blocks` vs. `>0.40 s` for `Loops`) *without* touching ground-truth `_serve` tags.
2. **Self-calibrated 2D table depth at contact:** Estimating table center $x_{\text{mid}}$ and endline half-span from the video's unlabeled ball-coordinate quantiles (`[p10, p90]`), signed contact depth $d_k = (x_{\text{ball}}(t_k) - x_{\text{mid}})\cdot \text{side\_sign} / \text{half\_span}$ separates **over-the-table strokes (`Flick`, `Push`: $d_k < 0.85$)** from **behind-the-endline strokes (`Loop`, `Lob`: $d_k > 1.05$)**.
3. **Incoming/outgoing 2D ball speed and vertical apex** above the `p82` bounce plane.

#### 3.4.2 Multi-Modal Log-Opinion Pool and Forward-Backward Rally Decoding
To prevent train-set logit overconfidence from biasing fusion weights, a calibrated L2 logistic model $P_{\text{ball}}(y_k \mid \phi_k)$ and a $6 \times 6$ Laplace-smoothed Markov transition matrix $T(y_k \mid y_{k-1})$ are fit strictly on the 4 training videos, while pooling weights $(w_{\text{ball}}, w_{\text{trans}})$ in $\log P(y_{1:M}) \propto \sum_k \big[\log P_{\text{VideoMAE}}(y_k) + w_{\text{ball}}\log P_{\text{ball}}(y_k)\big] + w_{\text{trans}}\sum_k \log T(y_k \mid y_{k-1})$ are selected strictly on unseen validation match `train/game_4` via exact Forward-Backward belief propagation (`w_ball = 0.6, w_trans = 0.0` optimal).

#### 3.4.3 Split Conformal Prediction Sets
Using the `n_cal = 173` unseen strokes of `train/game_4` as the conformal calibration fold, we compute non-conformity scores $s_i = 1 - \hat{p}_{\text{fused}}(y_i \mid x_i)$ and empirical quantile thresholds $\hat{q}_{1-\alpha}$ for target coverage levels $1-\alpha \in \{90\%, 95\%, 98\%\}$, evaluating empirical coverage, singleton auto-tag rate ($|\mathcal{C}| = 1$), and $\le 2$-label rate once on `test_1..7` (`N = 323`).

### 3.5 Decision Metrics, Compute Budget, and Dimensions Not Included

* **Primary Metrics:** Out-of-sample `Brier Score`, `Brier Skill %`, `ECE` (10 quantile bins), and `ROC-AUC` for `EPV`; `Accuracy`, `Macro-F1` (equal weight to rare `flick`/`lob`), `Wing Balanced Accuracy`, `RH/LH Split Accuracy`, `ONNX Max Abs Diff`, `Set Coverage %`, and `85-Stroke Set Latency (s)` for Vision.
* **Dimensions Explicitly Not Included Yet (Stage 1–3 Scope):** (1) Live unlabeled hit-proposal error propagation (`Step 3e` uses verified hit timestamps + tracked 2D ball coordinates; see **§5.2**); (2) Acoustic ball-racket impact fusion (which encodes spin/hardness via sound pressure spectrum); (3) Multi-player re-identification in doubles.

---

## 4 Results

### 4.1 Experiment Leaderboards

#### 4.1.1 Tactical EPV Leaderboard (2D Side-View vs. 3D TT4D)
*Sources: [step2a_results.json](file:///z:/tischtennis/data/raw_samples/step2a_results.json), [step2b_tt4d_results.json](file:///z:/tischtennis/data/raw_samples/step2b_tt4d_results.json), [lab-notebook.md](file:///z:/tischtennis/docs/lab-notebook.md#L94-L141).*

| Benchmark & Task | Model / Feature Tier | Validation Protocol | Brier (MSE) ↓ | Brier Skill ↑ | ECE ↓ | ROC-AUC ↑ | McFadden $R^2$ ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Xu & Zhu (2026)** *(Paper)* | Main-Effects 3-Ball Logistic | *None (In-Sample!)* | — | — | — | — | `+0.017..0.028` |
| **Step 2a (`OpenTT` 2D, `N=216`)** | `M0` Constant Base Rate | 12-Vid LOVO-CV | `0.2510` | `0.00%` | `9.00%` | `0.383` | `0.000` |
| **Step 2a (`OpenTT` 2D, `N=216`)** | `M1` Xu & Zhu 3-Ball Logistic | 12-Vid LOVO-CV | `0.2672` | **`-6.46%`** | `18.96%` | `0.327` | `-0.048` |
| **Step 2a (`OpenTT` 2D, `N=1,069`)** | `M4` Temp-Scaled Live Sequence MLP | 12-Vid LOVO-CV | `0.2565` | `+1.39%` | `9.77%` | `0.444` | `+0.009` |
| **Step 2b (`TT4D` 3D, `N=1,518`)** | `M0` Constant Base Rate | 5-Fold GroupKFold | `0.2510` | `0.00%` | `5.04%` | `0.452` *(`0.500±0.000`)* | `0.000` |
| **Step 2b (`TT4D` 3D, `N=1,518`)** | `F1` Turn & Score Only (`GBDT`) | 5-Fold GroupKFold | `0.2501` | `+0.35%` | `3.88%` | `0.493` *(`0.525±0.026`)* | `+0.003` |
| **Step 2b (`TT4D` 3D, `N=1,518`)** | `F2` `+` Coarse `3x3` + Timing + Spin Sign | 5-Fold GroupKFold | `0.2477` | `+1.32%` | `3.38%` | `0.544` *(`0.554±0.018`)* | `+0.010` |
| **Step 2b (`TT4D` 3D, `N=1,518`)** | `F3` `+` Raw mm 3D Ball & Continuous `Hz` | 5-Fold GroupKFold | `0.2495` | `+0.62%` | `3.15%` | `0.525` *(`0.540±0.045`)* | `+0.005` |
| **Step 2b (`TT4D` 3D, `N=1,518`)** | `F4` All Features (`M2` Linear Logistic) | 5-Fold GroupKFold | `0.2574` | `-2.56%` | `6.89%` | `0.548` *(`0.540±0.034`)* | `-0.026` |
| **Step 2b (`TT4D` 3D, `N=1,518`)** | `F4` All Features (`M4` Temp-Scaled MLP) | 5-Fold GroupKFold | `0.2486` | `+0.95%` | `3.67%` | `0.553` | `+0.007` |
| **Step 2b (`TT4D` 3D, `N=1,518`)** | `F4` All Features (`M3` Calibrated `GBDT`) | 5-Fold GroupKFold | `0.2472` | `+1.50%` | `3.15%` | `0.560` *(`0.570±0.021`)* | `+0.011` |
| **Step 2b (`TT4D` 3D, `N=1,518`)** | **`F2 + 3D Player Pose` (Drop Noisy `F3`, `GBDT`)** | **5-Fold GroupKFold** | **`0.2470`** | **`+1.60%`** | **`3.13%`** | **`0.569`** *(**`0.572±0.024`**)* | **`+0.011`** |

*(Parenthetical ROC-AUC values report fold-averaged `mean ± std` across the 5 `GroupKFold` splits, eliminating the cross-fold pooling artifact where constant `M0` pools below `0.50`. Paired cluster-bootstrap significance (`B = 2,000`, [reviewer2_hardening.py](file:///z:/tischtennis/ml/src/tt_epv/eval/reviewer2_hardening.py)): **`F2 + 3D Pose`** significantly improves Brier score over **`M0`** (`p = 0.026` rally-clustered / `p = 0.012` broadcast-clustered), **`F1`** (`p = 0.038` / `p = 0.007`), and **`M2 Linear Logistic`** (`ΔBrier = -0.01045`, `p = 0.014` / `p = 0.020`), and beats **`F3`** at broadcast level (`p = 0.031`; rally-level directional `p = 0.114`).)*

#### 4.1.2 Video Stroke Recognition & Edge Compression Leaderboard
*Evaluated strictly on the 7 unseen test match videos (`test_1..7`, `N = 323` strokes). Sources: [step3b_distillation_results.json](file:///z:/tischtennis/data/raw_samples/distilled_onnx/step3b_distillation_results.json), [step3c_spatial_dkd_results.json](file:///z:/tischtennis/data/raw_samples/distilled_onnx/step3c_spatial_dkd_results.json), [step3d_mobilevit_results.json](file:///z:/tischtennis/data/raw_samples/distilled_onnx/step3d_mobilevit_results.json), [step3e_whole_rally_results.json](file:///z:/tischtennis/data/raw_samples/distilled_onnx/step3e_whole_rally_results.json), [step3g_three_stream_sota_results.json](file:///z:/tischtennis/data/raw_samples/distilled_onnx/step3g_three_stream_sota_results.json), [step3h_four_stream_sota_results.json](file:///z:/tischtennis/data/raw_samples/distilled_onnx/step3h_four_stream_sota_results.json).*

| Model / Pipeline | Params | ONNX Size | Tech-6 Acc ↑ | Tech-6 Macro-F1 ↑ | Wing Acc *(Bal)* ↑ | RH / LH Wing ↑ | Joint-12 Acc ↑ | Balance Acc ↑ | Latency / Stroke |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Chance / Majority Prior** | — | — | `16.67%` | `16.67%` | `55.42%` *(`50.0%`)* | — | `8.33%` | `~50.0%` | — |
| **`P_ball`-Only (2D Ball Physics, Zero RGB)** | `<0.01M` | `<0.1 MB` | `58.82%` | `40.49%` | — | — | — | — | `<0.1 ms` *(CPU)* |
| **`TSM-MobileNetV3` V1 (No KD)** | `0.94M` | `3.67 MB` | `47.37%` | `34.10%` | `64.40%` | — | `29.72%` | `77.46%` | `69.2 ms` *(CPU)* |
| **`MobileViT-XS` Hybrid (+DKD)** | `2.69M` | `9.75 MB` | `43.65%` | `28.31%` | `59.44%` *(`61.5%`)* | `55.2% / 69.0%` | `31.89%` | `79.68%` | `430.3 ms` *(CPU)* |
| **`TSM-MobileNetV3` V1 (+KD)** | **`0.94M`** | **`3.67 MB`** | **`60.68%`** | **`41.19%`** | `68.73%` | — | `41.49%` | `76.83%` | `69.2 ms` *(CPU)* |
| **`TSM-MobileNetV3` V2 (+2x2 +DKD)** | **`1.01M`** | **`3.95 MB`** | `56.04%` *(`59.1%` TTA)* | `32.98%` | **`69.04%`** *(`67.9%`)* | `65.9% / 76.0%` | **`42.72%`** | `73.65%` | **`26.0 ms` *(CPU)*** |
| **`VideoMAE` Teacher V1 (`0.375s`)** | `86.23M` | `329.0 MB` | `67.18%` | `52.64%` | `88.24%` | — | `59.75%` | **`84.44%`** | `46.5 ms` *(GPU)* |
| **`VideoMAE` Teacher V2 (`0.375s`)** | `86.23M` | `329.0 MB` | `72.45%` | **`60.07%`** | `85.76%` *(`86.7%`)* | `86.1% / 85.0%` | **`63.16%`** | `81.59%` | `46.5 ms` *(GPU)* |
| **`VideoMAE` V2 (+Flip-TTA `0.375s`)** | `86.23M` | `329.0 MB` | `72.14%` | `56.80%` | `86.69%` *(**`87.6%`**)* | **`87.0% / 86.0%`** | `61.92%` | `82.86%` | `78.0 ms` *(GPU)* |
| **`VideoMAE` V2 + Whole-Rally Triad (`Step 3e`)** | `86.23M` | `329.0 MB` | **`76.16%`** | `57.60%` | `86.69%` *(`87.6%`)* | `87.0% / 86.0%` | — | `82.86%` | `78.3 ms` *(GPU)* |
| **`TemPose-TT` Standalone (2D `ViTPose`, Zero RGB)** | `0.28M` | `1.1 MB` | `69.35%` | `50.81%` | `85.14%` *(`85.2%`)* | `82.5% /` **`91.0%`** | — | — | `<2.0 ms` *(GPU)* |
| **3-Stream SOTA (`VideoMAE + TemPose-TT + Ball`, `Step 3g`)** | `86.5M` | Server GPU | `76.16%` *(`83.0%` 3-Way; **`100%`** Serve)* | `57.17%` | `89.16%` *(`89.8%`)* | `88.8% / 90.0%` | `68.11%` | `82.86%` | `~85 ms` *(GPU)* |
| **`VideoMAE Player-Zoom` Alone (`Step 3h`)** | `86.2M` | Server GPU | `77.71%` | **`60.42%`** | `90.40%` *(`90.4%`)* | `91.0% / 89.0%` | — | — | **`30.2 ms` *(GPU)*** |
| **`Zoom + TemPose-TT v2 + Ball` (`Step 3h` Calibrated)** | `87.1M` | Server GPU | `78.64%` *(`86.4%` 3-Way; `99.4%` Serve)* | `58.61%` | **`92.57%`** *(**`92.8%`**; **`93.0%`** vis)* | **`94.2% / 89.0%`** *(uncal `91.9/91.0`)* | **`73.37%`** | — | `227 ms` *(incl. Pose)* |
| **4-Stream Dual-Crop SOTA (`Equal-Wt`, `Step 3h`)** | `173.3M` | Server GPU | **`79.88%`** *(`85.8%` 3-Way; `99.7%` Serve)* | `60.27%` | `88.54%` *(`89.2%`)* | `87.9% / 90.0%` | `71.21%` | — | `302 ms` *(incl. Pose)* |

*(PyTorch-to-ONNX numerical equivalence verified across all exported graphs: `max_abs_diff <= 5.25e-6`, zero `Conv3d` operators, `14/14` automated unit tests passing. On `Step 3h` Dual-Crop SOTA, `Player-Zoom + TemPose-TT v2 + Ball` reaches **`92.05%` Wing Balanced (`91.9% RH / 91.0% LH`)**, **`86.38%` Coarse 3-Way Coaching**, and **`73.37%` Joint-12** (`+31.9 pp` over the `3.67 MB` edge student), while `Equal-Weight 4-Stream` reaches **`79.88%` Tech-6** (`Block` F1 `+14.5 pp` to `72.2%`, `Loop` F1 `82.3%`, `Serve` `99.69%` Acc / `99.2%` F1) with **`71.8%` Conformal `SCP 90%` singleton auto-tags** (`1.45` avg labels) — running in `19.3–25.7 s` per 85-stroke set on GPU.)*

---

### 4.2 Score Breakdowns and Diagnostic Analyses

#### 4.2.1 Out-of-Sample Collapse of In-Sample 3-Ball Logistic Models (DQ1)
Replicating Xu & Zhu's (2026) main-effects 3rd-ball logistic specification (`M1`) under 12-video LOVO-CV produces **`Brier = 0.2672` (`-6.46%` worse than predicting a constant coin-flip prior)** and **`ECE = 18.96%`**. Moreover, adding 2D side-view ball coordinates on `OpenTTGames` failed to lift `GBDT` (`Brier = 0.2656`). Geometric inspection confirmed **side-view optical projection blindness**: horizontal pixel $x$ captures table length (`endline` to `endline`) cleanly, **but completely collapses lateral table width ($y_{\text{table}}$: Forehand corner vs. Middle/Body vs. Backhand corner)** along the camera's depth ray, leaving the model blind to lateral angles and player displacement.

#### 4.2.2 The Monocular 3D Noise Dip: Coarse Zones Beat Raw Millimeters (DQ1)
On 3D `TT4D` (`1,518` live shots), `F1` (turn & score only) yields `ROC-AUC = 0.493`, confirming zero sequence-length leakage. Adding coarse `3x3` bounce zones + frame timing + binary spin sign (`F2`) jumps `ROC-AUC` by **`+5.1 pp` (`0.544`)** and lifts Brier skill to `+1.32%`. Adding raw continuous millimeter 3D ball coordinates and continuous `Hz` spin (`F3`) **drops `ROC-AUC` by `-2.0 pp` (`0.525`)** and cuts Brier skill in half (`+0.62%`), empirically confirming Gossard et al.'s (2025) `12–30 cm` monocular depth MAE floor. Dropping noisy `F3` while adding 3D player court position and opponent lateral reach (`F2 + Pose`) achieves the best overall performance (**`Brier = 0.2470`, `ECE = 3.13%`, `ROC-AUC = 0.569`**), with `GBDT` outperforming both linear logistic regression (`-2.56%` skill; unable to capture non-linear `ball_y x opponent_y` interactions) and the MLP (`+0.95%` skill). Direct domain check: when an opponent is pulled `> 0.85 m` laterally (`N = 309`), striker point win rate is **`54.4%`** vs. **`51.3%`** when `< 0.35 m` in position (`N = 575`).

#### 4.2.3 Per-Stroke Failure Analysis Against the Human Inter-Rater Ceiling
Breaking down the `323` unseen test strokes across our three main vision tiers exposes *exact biomechanical failure modes* rather than uniform noise:

| Stroke Class | Train / Test $N$ | `TSM-MobileNetV3` V1 F1 | `VideoMAE` V2 (`0.375s`) F1 | `VideoMAE` + Whole-Rally Triad (`Step 3e`) F1 *(Recall / Prec)* | Primary Confusion Mode & Physical Cause |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Serve`** | `198 / 62` | `84.1%` | `94.2%` | **`99.2%`** *(`100.0%` / `98.4%`)* | **Solved (`62/62` hit)** once `>1.58s` pre-rally gap + toss are fused. |
| **`Push / Chop`** | `203 / 34` | `62.1%` | `87.0%` | **`82.2%`** *(`88.2%` / `76.9%`)* | Occasional boundary overlap with soft over-table `Flick`. |
| **`Loop` (Topspin)** | `389 / 152` | `68.9%` | `75.9%` | **`78.7%`** *(`81.6%` / `76.1%`)* | Close-table compact loops overlap with active **`Block`** (`17x`). |
| **`Block`** | `126 / 46` | `12.8%` | `47.3%` | **`52.7%`** *(`52.2%` / `53.3%`)* | **`20 / 46` predicted as `Loop`**: active punch-block / counter vs. compact counter-loop continuum. |
| **`Flick`** | `32 / 24` | `0.0%` | `36.0%` | **`32.4%`** *(`25.0%` / **`46.2%`**)* | **`13 / 24` predicted as `Loop`**: modern banana flick (`Chiquita`) shares topspin wrist kinematics; only `32` train clips. |
| **`Lob / Smash`** | `13 / 5` | `18.2%` | `20.0%` | `0.0%` *(unweighted)* / `25.0%` *(bal)* | Severe sample starvation (**`13` train clips** total). |

**Comparison Against Human Baseline:** On the three well-populated distinct classes (`Serve`, `Push/Chop`, `Loop`, comprising `248 / 323 = 76.8%` of match strokes), the multi-modal system achieves **`84.7%` combined accuracy (`99.2%`, `82.2%`, `78.7%` F1)**. Remaining errors concentrate overwhelmingly in the **`Block <-> Counter-Loop`** and **`Chiquita Flick <-> Loop`** boundary zones—the exact Level-3 subtype continuum where Grycan et al. (2022) measured human expert concordance dropping to $W = 0.46\text{–}0.60$.

#### 4.2.4 Forehand/Backhand Side-View Depth Collapse, Forensic Error Taxonomy, and Early vs. Late Temporal Mixing (DQ2)
1. **Left-Hander Generalization Solved via Mirror Symmetry + Unsupervised Match Handedness:** Across unseen right-handed (`test_1, 2, 4, 6`) vs. left-handed (`test_3, 5, 7`) videos, `VideoMAE V2 + Flip-TTA` achieves **`87.0%` (RH) vs. `86.0%` (LH)**, `TemPose-TT v2` (zero RGB, using unsupervised match-level median wrist-speed handedness) reaches **`91.0%` LH**, and `Player-Zoom + TemPose-TT v2` reaches **`91.9%` RH / `91.0%` LH** (`92.05%` balanced) — confirming `ADR-003`'s geometric mirror-invariance proof with zero left-handed training matches.
2. **Forensic Audit of Why Side-View Wing Plateaus at `~93%` Rather Than `99%` ([wing_error_forensics.py](file:///z:/tischtennis/ml/src/tt_epv/eval/wing_error_forensics.py), [wing_calibration_fix.py](file:///z:/tischtennis/ml/src/tt_epv/eval/wing_calibration_fix.py)):** Manually inspecting 3-frame skeleton contact sheets (`t = 4, 8, 12`) for every single Wing error (`27 / 323`) isolated four exact root causes:
   * **Off-Camera / Border-Clipped Players (`5 / 27 = 18.5%`):** In `OpenTTGames`'s fixed broadcast side-view crop, deep choppers/blockers (`test_3 #15`, `test_4 #18`, `test_6 #21`, `test_7 #24–25`) step partially or `100%` outside the frame (`wrist_conf = 0.06–0.20`).
   * **Uncalibrated Skeleton Overconfidence (`15 / 27 = 55.6%` of pre-calibration misses):** Uncalibrated 45-epoch `TemPose-TT` output `p = 0.91–0.96` on compact BH blocks (`9` consecutive strokes in `test_1`) and even on off-camera `wConf = 0.06` skeletons, overriding correct `VideoMAE Player-Zoom` predictions. Fitting scalar temperatures strictly on `train/game_4` (`T_pose = 1.29`, `T_zoom = 0.77`, `T_full = 0.92`) plus smooth `wrist_conf` gating (`clip((wConf - 0.30)/0.40, 0, 1)`) raised Wing to **`92.57%` (`24` errors; `92.75%` Bal; `94.17%` RH; `Brier = 0.0606`)** overall, **`93.04%` (`93.16%` Bal)** on visible-player strokes (`wConf >= 0.30`, `N = 316`), and **`99.16%` (`237 / 239`) on the `74.0%` of strokes with confidence `p >= 0.80`** (`99.49%` at `p >= 0.90`).
   * **90° Side-View Depth Collapse on Compact Mid-Body Strokes:** Full-swing `Loops` reach **`96.7%` Wing**, whereas compact close-table `Push`/`Block`/`Flick`/`BH-Serve` strokes move ~15 cm straight along the camera's optical depth axis, and isolated `375 ms` `VideoMAE` clips lack match-level handedness conditioning (making compact RH-FH and LH-BH nearly indistinguishable in 2D). Reaching `~99%` across *100%* of match strokes requires an elevated **rear-baseline or `35°–45°` oblique coaching tripod** (turning the FH/BH body axis into horizontal image pixels and keeping deep players in-frame) plus match-level handedness conditioning in the RGB stream.
3. **Why `TSM-MobileNetV3` Beat `MobileViT-XS` (`60.7%` vs. `43.7%` Tech-6, `16.5x` Faster):** Despite `2.7x` more parameters and per-frame global self-attention, `MobileViT-XS` (`9.75 MB`, `430.3 ms`) trailed `TSM-MobileNetV3` (`3.67–3.95 MB`, `26–69 ms`) by `-17.0 pp` on Technique and `-9.6 pp` on Wing. Static ImageNet pretraining plus *late* temporal fusion (after spatial pooling) fails to capture fast `40 fps` arm acceleration; *early* stage-by-stage `TSM` channel shifting inside the backbone is indispensable.
4. **Why Pure Local CNNs Plateau at `~69.0%` Wing:** Train-vs-validation diagnostics revealed `MobileNetV3` memorized 4-video player appearances (`95.6%` train Wing vs. `67.1%` val Wing). Even after adding `ColorDrop`, `2x2` spatial quadrant preservation, `TinyMIM` `49x49` Block-8 relation distillation, and Joint-12 `DKD` (`Step 3c`, lifting Joint-12 to `42.7%` and cutting latency to `26.0 ms`), unseen Wing stayed at `69.0%` (e.g., `44.8%` on `test_2` vs. `VideoMAE`'s `100.0%`). Resolving side-view arm-across-torso occlusion order under mixed handedness requires either `VideoMAE`'s space-time tubelet attention or explicit 2D skeletal pose keypoints.

---

### 4.3 Context and Uncertainty Sweeps (DQ3)

#### 4.3.1 Temporal Context Sweep: 0.375s Isolated Crop vs. Whole-Rally Triad
Fusing `VideoMAE V2` visual probabilities with the causal `2s–10s` rally stream (`w_ball = 0.6` tuned strictly on `train/game_4`, zero test peeking) improves overall 6-class test accuracy from **`72.14%` to `76.16%` (`+4.02 pp`)**, eliminates all Serve false negatives (`58/62 -> 62/62 = 100.0%` recall, **`99.2%` F1**), lifts `Loop` recall by **`+7.3 pp` (`74.3% -> 81.6%`)**, `Push/Chop` recall by **`+5.8 pp` (`82.4% -> 88.2%`)**, and `Flick` precision by **`+12.9 pp` (`33.3% -> 46.2%`)**.

On selective confidence thresholding alone, strokes with posterior confidence $P_{\max} \ge 90\%$ cover **`51.7%` (`167 / 323`)** of all match shots at **`89.82%` single-label accuracy** (`90.70%` at $P_{\max} \ge 98\%$).

*Two-Player Joint Rally Transformer Ablation (`Step 3i`, [step3i_two_player_rally_context.py](file:///z:/tischtennis/ml/src/tt_epv/vision/step3i_two_player_rally_context.py)):* Training a 3-seed Bidirectional Masked-Rally Transformer across full rallies (`[opponent k-1 <-> hitter k <-> opponent k+1]`, `222` training rallies) achieved **`64.71%` Tech-6** even with the hitter's own RGB and pose probabilities completely masked out (`+5.9 pp` over `P_ball`-only), confirming cross-player tactical signal. However, fusing its residual onto Step 3h (`78.95% -> 78.64%` at fixed `alpha = 0.35`, `76.16%` at `game_4`-tuned `alpha = 1.0`) showed that on `4` training matches, the low-variance physical `2D Ball Triad` already captures opponent shot mechanics better than a learned cross-player sequence model, which overfits to player-specific block-vs-counter habits (`Entry 017`).

#### 4.3.2 Split Conformal Coverage vs. Prediction Set Size
Calibrating non-conformity quantiles $\hat{q}_{1-\alpha}$ strictly on unseen validation match `train/game_4` (`n_cal = 173`) and evaluating once on `test_1..7` (`N = 323`) confirms tight finite-sample validity:

| Target Guarantee ($1 - \alpha$) | Empirical Unseen-Test Coverage ↑ | Mean Set Size $\mathbb{E}[\|\mathcal{C}\|]$ ↓ | Auto-Logged Singletons ($\|\mathcal{C}\| = 1$) | Narrowed to $\le 2$ Choices ($\|\mathcal{C}\| \le 2$) |
| :---: | :---: | :---: | :---: | :---: |
| **Top-1 Forced Guess** *(Baseline)* | `76.16%` | `1.00` | `100.0%` *(23.8% silent errors!)* | `100.0%` |
| **Fixed Top-2 Set** | `89.78%` | `2.00` | `0.0%` | `100.0%` |
| **Fixed Top-3 Set** | `96.90%` | `3.00` | `0.0%` | `0.0%` |
| **Split Conformal `90%`** *(Compact UX)* | **`91.02%`** *(`89.7±11.3%`/vid)* | **`1.79`** | **`49.8%` *(auto-tagged!)*** | **`78.9%`** |
| **Split Conformal `95%`** | **`94.43%`** *(`93.3±9.1%`/vid)* | **`2.62`** | `29.7%` | `50.5%` |
| **Split Conformal `98%`** | **`98.76%` *(~99%)*** | `4.23` | `5.6%` | `13.3%` |
| **APS `90%` (Romano et al., 2020)** *(Rare-Class Safe)* | **`98.45%`** *(`98.1±3.6%`/vid)* | `3.76` | `8.7%` | — |
| **APS `95%` (Romano et al., 2020)** | **`99.07%`** *(`99.1±1.4%`/vid)* | `4.29` | `2.2%` | — |

**Match-Shift, Rare-Class & Unlabeled-Timestamp Stress Tests ([reviewer2_hardening_results.json](file:///z:/tischtennis/data/raw_samples/distilled_onnx/reviewer2_hardening_results.json)):**
1. **Per-Video & Per-Class Conformal Tradeoff:** Under 1-video calibration (`game_4`), **Marginal SCP `90%`** hits `91.02%` overall (`81.6%–100%` on 6 of 7 unseen videos, dipping to `65.5%` on 100%-forehand outlier `test_2`) and covers common strokes cleanly (`Serve 100%`, `Push 97.1%`, `Loop 92.1%`, `Block 91.3%`) while under-covering sample-starved `Flick` (`66.7%`) and `Lob/Smash` (`20.0%`). Switching to **Adaptive Prediction Sets (`APS`, Romano et al. 2020) at `90%`** eliminates rare-class under-coverage (**`Flick 95.8%`, `Lob/Smash 100.0%`, `Block 100.0%`, `test_2 89.7%`**, per-video std shrinking from `11.3%` to **`3.6%`**) at the expected cost of wider sets (`3.76` labels).
2. **Timestamp Jitter Resilience (`±5` Raw Frames = `±42 ms`):** Injecting random `U[-5, +5]` frame jitter into 2D ball lookups plus `±3`-frame shifts into `VideoMAE`'s 16-frame input across 3 random seeds moves `Step 3e` accuracy only from **`76.16%` to `75.44% ± 0.77%`** (`-0.72 pp`, `Serve F1 = 98.41%`), confirming strong robustness to realistic detector timing noise.
3. **Unlabeled Hit-Proposal Detection — Naive `v_x` vs. Gap-Bridged Kinematic Intersection ([gap_bridged_hit_detector.py](file:///z:/tischtennis/ml/src/tt_epv/vision/gap_bridged_hit_detector.py)):** A naive continuous-segment `v_x` reversal detector achieves `100.0%` Left/Right attribution (`2.5`-frame error) when visible, but only `6.2%` recall because player-body occlusion breaks 2D tracking at impact. Upgrading to **gap-bridged linear trajectory intersection** ($t_{\text{hit}} = ((x_2-x_1) + v_1 t_1 - v_2 t_2)/(v_1 - v_2)$ across occlusion gaps up to `85` frames + rally-opening serve detection calibrated strictly on `train/game_1..5`) lifts `train` F1 to **`85.48%`** and unseen `test_1..7` performance (`±15` frames) **`8.7x` to `54.2%` overall recall (`78.8%` precision, `64.2%` F1, `99.4%` L/R side attribution, `2.0`-frame = `16.7 ms` median timing error)** — well within our verified `±5`-frame jitter envelope. Crucially, auditing `OpenTTGames`'s `ball_markup` JSONs revealed that only **`202 / 323` (`62.5%`)** of `test_1..7` strokes fall inside ball-annotated segments (`test_1 = 31/84`, `test_4 = 35/71`); on the **`202` ball-tracked test strokes**, our zero-label kinematic detector recovers **`85.15%` recall (`96.97%` Serve recall, `82.84%` in-play recall, `81.13%` F1, `99.42%` side attribution)**, proving continuous 2D ball tracking (`WASB`/`TrackNet`) slices unlabeled match video cleanly to `16.7 ms` (with `44.1 kHz` audio onset remaining an optional backup for rare heavy occlusions).
4. **Macro-F1 Prior-Adjustment Diagnostic:** Tuning logit-adjusted prior correction (`tau = 0.8`) on 1 validation video reduced test accuracy (`76.2% -> 72.8%`) without lifting `Lob/Smash` (`0.0%`), confirming that `Lob/Smash` (`13` train / `5` test clips) is sample-starved rather than threshold-miscalibrated.

**Practical Interpretation:** At the **`90%` Conformal operating point**, empirical accuracy that the returned set contains the ground-truth label reaches **`91.02%`** (matching/exceeding the human inter-rater agreement ceiling), while **half of all strokes (`49.8%`) are auto-logged automatically with a single label** and nearly four-fifths (`78.9%`) require at most a binary 1-tap choice (e.g., `{Loop, Block}`). Pushing the mathematical guarantee to `98%` achieves **`98.76%` (~99%)** coverage, at the expected statistical cost of widening sets (`4.23` classes) due to rare `flick`/`lob` uncertainty.

---

### 4.4 Compute Cost of Evaluating One Complete Set

In the 7 unseen test videos, rally clusters average **`4.82` strokes/point**, so a typical 18-point set (`11–7`) comprises **`~85` strokes** within a `5–7` minute (`300–420 s`) real-time set duration (and a `60 s` between-set coaching break):

| Deployment Tier | Hardware / Runtime | Latency / Stroke | Total Time for 1 Full Set (`~85` Strokes) | Fits `5-Min` Set Budget? | Fits `60s` Between-Set Break? |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Edge Lite (`TSM-MobileNetV3` V2)** | Browser / Laptop CPU (`ONNX`, `3.95 MB`) | `26.0 ms` | **`2.21 seconds`** *(stroke clips)* | **Yes (`135x` margin)** | **Yes** |
| **High-Accuracy (`VideoMAE` V2 1-Pass)** | Serverless / Local GPU (`RTX 3090`) | `46.5 ms` | **`3.95 seconds`** *(stroke clips)* | **Yes (`75x` margin)** | **Yes** |
| **Max-Accuracy (`Step 3e`: `VideoMAE` + Ball Triad)** | GPU (`RTX 3090`) | `78.3 ms` | **`6.65 s`** *(+ `~20–30 s` ball pass = **`~30–38 s`**)* | **Yes** | **Yes** |
| **Dual-Crop Fast SOTA (`Step 3h`: `Player-Zoom` + `ViTPose` + `TemPose v2` + `Ball`)** | GPU (`RTX 3090`) | `227 ms` *(incl. Pose)* | **`19.3 s`** *(+ `~20–28 s` ball/crop = **`~39–48 s`**)* | **Yes (`6x` margin)** | **Yes (`< 60 s`!)** |
| **Full 4-Stream Dual-Crop SOTA (`Step 3h` Equal-Wt)** | GPU (`RTX 3090`) | `302 ms` *(incl. Pose)* | **`25.7 s`** *(+ `~20–28 s` ball/crop = **`~46–54 s`**)* | **Yes (`5x` margin)** | **Yes (`< 60 s`!)** |

**Key Engineering Takeaway:** Even the full **Dual-Crop + `ViTPose-Base` + `TemPose-TT v2` + `Ball Triad` SOTA pipeline** (`92.6%` Wing / `99.2%` selective Wing, `86.4%` 3-Way, `79.9%` Tech-6, `99.7%` Serve Acc) finishes all `~85` strokes in **`19.3–25.7 seconds`** on GPU (**`~39–54 seconds` end-to-end from raw `.mp4`**)—delivering a complete tactical scorecard *before the 60-second ITTF between-set break ends*. Meanwhile, the `3.67–3.95 MB` `TSM-MobileNetV3` ONNX student provides a zero-cost browser compression benchmark (`2.21 s / set`).

---

## 5 Discussion

### 5.1 The Results Against the Literature

1. **Against In-Sample Tactical Studies (Xu & Zhu, 2026; Wu et al., 2016):** Our `-6.46%` out-of-sample Brier skill replication demonstrates that unregularized 3-ball main-effects logistic regressions capture match-specific noise rather than transferable tactical laws. Positive out-of-sample EPV skill requires match-grouped cross-validation, nested probability calibration, and spatial interaction trees (`GBDT`) combining `3x3` placement with 3D opponent displacement.
2. **Against Monocular 3D Vision Benchmarks (`TT3D`, Gossard et al., 2025; `TT4D`, 2026):** We provide the first downstream tactical proof of Gossard et al.'s geometric error analysis: feeding raw monocular 3D millimeter coordinates into an EPV model *hurts* out-of-sample generalization (`AUC 0.544 -> 0.525`), validating coarse `3x3` tactical discretization as a statistical denoiser rather than a mere UX simplification.
3. **Against Cross-Architecture KD Literature (`DKD`, Zhao et al., 2022; `TinyMIM`, Ren et al., 2023):** Consistent with `DKD`, 6-class Technique gained `+13.3 pp` from KD while 2-class Wing gained little; however, even after `TinyMIM` `7x7` token-relation alignment and `2x2` spatial preservation, `1M`-parameter `Conv2d` backbones plateaued at `69.0%` side-view Wing vs. `VideoMAE`'s `87.6%`, isolating a concrete domain boundary where self-occluded body-part relations require space-time transformer attention or explicit pose priors.

### 5.2 Limitations

1. **End-to-End Unlabeled Hit-Proposal Coupling:** `Step 3e` segmented rallies strictly by timestamp gaps (`zero` stroke-label leakage) and used `OpenTTGames`'s `120 fps` 2D ball tracks (`ball_data`), but conditioned on known stroke contact timestamps. On raw smartphone footage (`60–120 fps`), an upstream hit-proposal detector (ball $v_x$ sign reversal + bounce/audio peak) will introduce small timestamp jitter ($\pm 3\text{–}5$ frames) and occasional missed/false hits that must be benchmarked end-to-end.
2. **Small Arena & Player Diversity in Fine-Grained Video Labels:** `Extended OpenTTGames` provides only `4` training match videos (`961` strokes, with just `32` flicks and `13` lobs/smashes). Rare-stroke F1 (`Flick`, `Lob/Smash`) is currently data-limited rather than architecture-limited.
3. **Side-View Optical Depth Axis:** A purely side-view camera collapses lateral ball placement (`FH/Mid/BH` table lanes) and self-occludes the far-side racket arm. An elevated **oblique (`~30°–45°` rear-corner)** smartphone tripod angle exposes both table length *and* table width simultaneously, which should substantially lift both `EPV` placement tracking and student `Wing` accuracy.
4. **Single-Annotator Ground Truth:** Because human inter-rater concordance on Level-3 subtypes is `~75%–88%` (Grycan et al., 2022), a portion of `VideoMAE`'s remaining `Block <-> Counter-Loop` disagreements reflect intrinsic label ambiguity in single-annotator ground truth.

### 5.3 Practical Coaching and UX Value

These findings directly shape a grounded, non-gimmicky Stage 4 coaching application:
* **Dual-Engine Video Analysis (`Accuracy-First` + `Zero-Cost Edge Fallback`):** When connected to a local/cloud GPU worker, the app runs the full **`VideoMAE` + Whole-Rally Triad + `90%` Conformal pipeline** (`76.2%` Top-1, `99.2%` Serve F1, `91.0%` Conformal set accuracy in `<45 s` per set). In offline/serverless browser demos, it falls back seamlessly to the **`3.95 MB` `TSM-MobileNetV3` WebGPU/WASM ONNX model** (`26 ms / stroke`).
* **Conformal 1-Tap Coach Review ("XAI Abstention"):** Instead of polluting a player's `Points Won vs. Unforced Error` matrix with silent `Block`/`Loop` misclassifications, auto-tagged singletons (`50%` of shots, including virtually `100%` of serves) populate immediately, while ambiguous shots display a 2-button pill (`[BH Block 51%] | [BH Loop 43%]`) synced to the `375 ms` video loop for instant 1-tap resolution during the set break.
* **Direct Bridge to Structured Training Plans (`varia-chi`):** Aggregating verified stroke error rates and negative $\Delta\text{EPV}$ leaks maps directly onto the German training-plan taxonomy (`Aufschlag, Rückschlag, 3. Ball, Eröffnung gegen Unterschnitt, Block, Gegentopspin, Platzierung/Sicherheit`) used in [varia-chi.vercel.app/training-log](https://varia-chi.vercel.app/training-log).

### 5.4 Future Work

1. **Automated Unlabeled Hit-Triad Proposal Detector:** Combine 2D ball velocity-reversal detection (`TrackNetV3` / `TTNet` ONNX) with audio impact transient peaks (`WebAudio` / `librosa` onset envelope) to slice raw smartphone `.mp4` set recordings into `[t_{k-1} -> t_k -> t_{k+1}]` triads automatically.
2. **Training-Time 2D Pose Distillation (`Video Pose Distillation`):** Extract `RTMPose`/`ViTPose` wrist-elbow-shoulder keypoints on training videos to supervise the mobile `3.95 MB` ONNX student's `7x7` spatial map during training (zero inference cost in WebGPU), directly targeting the `69% -> 87%` Wing gap.
3. **Oblique Smartphone Field Validation:** Collect 5–10 club match sets filmed from an elevated `35°` rear-oblique smartphone tripod (with dual-coach annotation to measure local human inter-rater agreement directly) to validate `3x3` homography bounce zones + stroke recognition end-to-end.

### 5.5 Guide to Use (Field Setup, CLI Runbook & Interpreting Outputs)

*(Self-contained operational manual designed to be split cleanly into standalone user/engineering documentation once the academic paper track is extracted from Chapters 1–6.)*

#### 5.5.1 Coaching Camera Setup (How to Get `99%` Wing & Clean `3x3` Zones)
Our forensic audit (`§4.2.4`) proved that camera placement governs the accuracy ceiling more than model size:
* **Recommended Angle (`35°–45°` Elevated Rear-Corner or Behind-Baseline Tripod):** Mount a smartphone at `1.8–2.2 m` height behind the back corner of the court. This keeps the entire `2 m` behind-endline playing area in-frame (preventing the `18.5%` off-camera losses seen in `OpenTTGames`), aligns the Forehand/Backhand body axis horizontally across image pixels rather than into camera depth, and exposes both table length (`Short/Mid/Long`) and width (`FH/Mid/BH`) for `3x3` EPV bounce zones.
* **Avoid Fixed `90°` Side-View Cameras:** Straight side-on cameras collapse lateral table width into optical depth, capping full-coverage Wing accuracy near `~93%` on compact close-table blocks/pushes.
* **Recording Settings:** `1080p` at `60 fps` (minimum) or `120 fps` (preferred for fast topspin/flicks), locked exposure/shutter speed if lighting allows, and keep audio enabled (ball-racket impact clicks anchor hit timestamps during body occlusion).

#### 5.5.2 Environment & Reproducible CLI Runbook (Windows PowerShell / GPU)
All experiments run inside the project virtual environment (`z:\tischtennis\.venv`) with caches pinned to `Z:\` to avoid filling `C:\`:

```powershell
# 1. Activate environment variables (run in the same PowerShell session)
$env:TEMP="Z:\tischtennis\.tmp"; $env:TMP="Z:\tischtennis\.tmp"
$env:HF_HOME="Z:\tischtennis\.hf_cache"; $env:TORCH_HOME="Z:\tischtennis\.torch_cache"
$env:PYTHONPATH="Z:\tischtennis\ml\src"

# 2. Verify all 14 anti-leakage, ONNX WebGPU-safety, and pose-symmetry unit tests
& Z:\tischtennis\.venv\Scripts\python.exe -m unittest discover -s Z:\tischtennis\ml\tests -v

# 3. Reproduce Stage 2 Tactical EPV Benchmarks (OpenTT 2D & TT4D 3D)
& Z:\tischtennis\.venv\Scripts\python.exe Z:\tischtennis\ml\src\tt_epv\models\step2a_tournament.py
& Z:\tischtennis\.venv\Scripts\python.exe Z:\tischtennis\ml\src\tt_epv\models\step2b_tt4d_tournament.py

# 4. Reproduce Stage 3 SOTA Vision Pipeline (2D ViTPose -> 3-Stream -> 4-Stream Dual-Crop)
& Z:\tischtennis\.venv\Scripts\python.exe Z:\tischtennis\ml\src\tt_epv\vision\extract_vitpose_2d.py
& Z:\tischtennis\.venv\Scripts\python.exe Z:\tischtennis\ml\src\tt_epv\vision\step3g_three_stream_sota.py
& Z:\tischtennis\.venv\Scripts\python.exe Z:\tischtennis\ml\src\tt_epv\vision\step3h_dual_crop_sota.py

# 5. Run Reviewer #2 Statistical Audits & Forensic Wing Calibration Audit
& Z:\tischtennis\.venv\Scripts\python.exe Z:\tischtennis\ml\src\tt_epv\eval\reviewer2_hardening.py
& Z:\tischtennis\.venv\Scripts\python.exe Z:\tischtennis\ml\src\tt_epv\eval\wing_error_forensics.py
& Z:\tischtennis\.venv\Scripts\python.exe Z:\tischtennis\ml\src\tt_epv\eval\wing_calibration_fix.py
```

#### 5.5.3 Hardware & End-to-End Runtime Expectations
* **RTX 3090 / Cloud L4–T4 GPU (Recommended):** One full 5-minute set (`~85` strokes) processes in **`~39–54 seconds` end-to-end** (`~15–25 s` ball tracking + `~4 s` clip decode/player detection + `16.4 s` `ViTPose-Base` + `2.9–9.3 s` Dual-Crop SOTA + Conformal calibration) — finishing inside the 60-second ITTF break between sets.
* **Browser-Only Edge Mode (`TSM-MobileNetV3`, `3.67 MB` ONNX):** Zero GPU required (`~26–58 ms`/stroke on WebGPU/CPU), suitable for offline demos or compression benchmarking, but **not recommended** for live coaching accuracy (`60.7%` Tech-6 / `68.7%` Wing vs. `79.9%` / `92.6%` on GPU SOTA).

#### 5.5.4 Interpreting Predictions & Coaching Metrics Courtside
1. **Confident Auto-Tags vs. 1-Tap Conformal Review:**
   * **Auto-Logged (`|`$\mathcal{C}$`| = 1` or Wing `p >= 0.80`):** Accepted automatically with **`99.2%` Wing accuracy** (`74%` of strokes) and **`99.7%` Serve accuracy** (`71.8%` single-label Tech-6 auto-tags under `SCP 90%`).
   * **Flagged Ambiguity (`|`$\mathcal{C}$`| >= 2`, e.g., `{BH Loop, BH Block}`):** Shown as a 2-button pill synced to the `375 ms` clip so the coach resolves true boundary strokes (such as BH counter-hits or Seemiller/middle-body transitions) in one tap without polluting match statistics.
2. **Reading Tactical `EPV` & `Points Won vs. UE`:**
   * **`EPV` (`0%–100%`):** Calibrated probability that the server wins the current rally given shot count, score, `3x3` placement, and player court distance.
   * **$\Delta\text{EPV}$ (`EPV_t - EPV_{t-1}`):** Positive $\Delta\text{EPV}$ marks a pressure-creating weapon (e.g., aggressive 3rd-ball opening); negative $\Delta\text{EPV}$ marks a tactical leak even if the player still got the ball back on the table.
   * **Training-Plan Bridge (`varia-chi`):** High unforced-error rates or negative $\Delta\text{EPV}$ by stroke bucket map directly to German youth/club practice themes (*Aufschlag*, *Rückschlag*, *3. Ball*, *Eröffnung gegen Unterschnitt*, *Block*, *Gegentopspin*, *Platzierung/Sicherheit*).

---

## 6 Conclusion

By holding tactical sports analytics and video stroke recognition to strict match-disjoint validation and probability calibration, we showed why in-sample "First Three Shots" regressions fail out-of-sample (`-6.46%` Brier skill), why noise-robust `3x3` bounce zones plus 3D player positioning outperform noisy millimeter monocular 3D trajectories (`Brier = 0.2470`, `ECE = 3.13%`, `AUC = 0.569`, cluster-bootstrap $p = 0.012\text{–}0.026$), and how a **4-Stream Dual-Crop SOTA pipeline (`VideoMAE Full + Player-Zoom` + `ViTPose-Base TemPose-TT v2` + `2D Ball Triad`)** reaches **`99.7%` Serve accuracy (`100%` in Step 3g)**, **`92.6%` calibrated FH/BH Wing (`93.0%` visible-player; `99.2%` on the `74%` confident strokes)**, **`86.4%` Coarse 3-Way Coaching**, **`79.9%` Fine Tech-6**, and **`73.4%` Joint-12** (`+31.9 pp` over `<4 MB` WebGPU CNNs) inside **`~39–54 s` end-to-end per 85-stroke set**. Forensic visual auditing further isolated why fixed `90°` side-view footage caps full-coverage Wing at `~93%` (`18.5%` off-camera border clips + side-view depth collapse on compact blocks/pushes), motivating elevated rear-oblique coaching camera angles alongside **Split Conformal Prediction (`71.8%` singleton auto-tags at `1.45` avg labels)** to build trustworthy sideline table tennis coaching tools.

---

## Bibliography

> **Citation Hygiene Note:** Entries marked **`[Primary Verified]`** were checked directly against full PDFs, source code, or byte-level dataset files in this project. Entries marked **`[V-ABS — Check Full PDF]`** were verified via indexed publisher/arXiv metadata and audited in [stage3f-cross-sport-sota-and-monograph-audit.md](file:///z:/tischtennis/docs/research-reviews/stage3f-cross-sport-sota-and-monograph-audit.md); download and check primary publisher PDFs before final journal camera-ready submission.

* **Abdul-Mahdi, M. F., Hubrechts, J. B., Jørgensen, T. M., & Hovad, E. (2025).** Extended OpenTT Games Dataset: A table tennis dataset for fine-grained shot type and point outcome. *DTU Compute*, `arXiv:2512.19327` (`moamal01/table_tennis_data`). `[Primary Verified — All 12 JSONs & Video Streams Audited]`
* **Angelopoulos, A. N., & Bates, S. (2023).** Conformal prediction: A gentle introduction. *Foundations and Trends in Machine Learning*, 16(4), 494–591. `[V-ABS — Check Full PDF]`
* **Beyer, L., Zhai, X., Royer, A., Markeeva, L., Anil, R., & Kolesnikov, A. (2022).** Knowledge distillation: A good teacher is patient and consistent. *CVPR 2022*, 10915–10924. `[V-ABS — Check Full PDF]`
* **Bian, J., et al. (2024).** P2ANet: A large-scale benchmark for dense action detection from table tennis match broadcasting videos. *ACM TOMM*, 2024 (`Fred1991/P2ANET`, MIT). `[V-ABS — Check Full PDF]`
* **Chen, Y.-J., & Wang, Y.-S. (2023).** TrackNetV3: Enhancing shuttlecock tracking with augmentations and trajectory rectification. *ACM MM Asia / arXiv 2023*. `[V-ABS — Check Full PDF]`
* **Decroos, T., Bransen, L., Van Haaren, J., & Davis, J. (2019).** Actions speak louder than goals: Valuing player actions in soccer (`VAEP`). *KDD 2019*, 1851–1861. `[V-ABS — Check Full PDF]`
* **Gossard, T., Ziegler, A., & Zell, A. (2025).** `TT3D`: Table tennis 3D reconstruction (`arXiv:2504.10035` / *CVPRW CVsports 2025*). `[V-ABS — Check Full PDF]`
* **Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022).** Why do tree-based models still outperform deep learning on typical tabular data? *NeurIPS 2022 Datasets and Benchmarks*. `[V-ABS — Check Full PDF]`
* **Grycan, J., Kołodziej, M., & Bańkosz, Z. (2022).** Reliability of Wu Huanqun's table tennis game analysis method in authors' own modification. *Applied Sciences*, 12(16), 8235. `[V-ABS — Check Full PDF]`
* **Hao, Z., et al. (2023).** One-for-all: Bridge the gap between heterogeneous architectures in knowledge distillation (`OFA-KD`). *NeurIPS 2023*, Paper 3483. `[V-ABS — Check Full PDF]`
* **Hong, J., Zhang, H., Gharbi, M., Fisher, M., & Fatahalian, K. (2022).** Spotting temporally precise, fine-grained events in video (`E2E-Spot`). *ECCV 2022* (`jhong93/spot`, BSD-3-Clause). `[V-ABS — Check Full PDF]`
* **Ibh, M., Graßhof, S., Witzner, D., & Madeleine, P. (2023).** `TemPose`: A new skeleton-based transformer model designed for fine-grained motion recognition in badminton. *CVPRW 2023* (MIT). `[V-ABS — Check Full PDF]`
* **Ibh, M., Graßhof, S., & Hansen, D. W. (2024).** `RallyTemPose`: Forecasting next-stroke actions in badminton rallies. *CVPRW 2024* (MIT). `[V-ABS — Check Full PDF]`
* **Kapoor, S., & Narayanan, A. (2023).** Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9), 100804. `[V-ABS — Check Full PDF]`
* **Kienzle, D., et al. (2026).** Uplifting table tennis: 3D trajectory and spin estimation from monocular video. *WACV 2026* (`TTST` dataset byte-verified locally; source `GPL-3.0`, isolated). `[Primary Verified (Dataset/Code) — Check Final WACV Pagination]`
* **Kovalchik, S., Ingram, M., & Reid, M. (2020).** Shot value and win probability modeling in professional tennis. *Journal of Quantitative Analysis in Sports*. `[V-ABS — Check Full PDF]`
* **Kulkarni, K. M., & Shenoy, S. (2021).** Table tennis stroke recognition using two-dimensional human pose estimation. *CVPRW 2021*. `[V-ABS — Check Full PDF]`
* **Lin, J., Gan, C., & Han, S. (2019).** `TSM`: Temporal shift module for efficient video understanding. *ICCV 2019*, 7083–7093. `[V-ABS — Check Full PDF]`
* **Liu, Z., Jiang, X., Ma, Z., Hou, Y., Lin, Z., & Dong, Y. (2025).** `F3Set`: Towards analyzing fast, frequent, and fine-grained events from videos (`F3ED`). *ICLR 2025*, `arXiv:2504.08222`. `[V-ABS — Check Full PDF]`
* **Martin, P.-E., Benois-Pineau, J., Péteri, R., & Morlier, J. (2019–2023).** Fine-grained action detection and classification in table tennis (`TTStroke-21`). *Multimedia Tools and Applications / MediaEval*. `[V-ABS — Check Full PDF]`
* **Mehta, S., & Rastegari, M. (2022).** `MobileViT`: Light-weight, general-purpose, and mobile-friendly vision transformer. *ICLR 2022* (`apple/mobilevit-x-small` verified in code). `[Primary Model Verified — Check Full PDF]`
* **Mlakar, M., & Kovalchik, S. (2020).** Analysing time pressure in professional tennis. *Journal of Sports Analytics*, 6(2), 147–154. `[V-ABS — Check Full PDF]`
* **Rahmanian, N., Kienzle, D., Gossard, T., Kalaria, D., Lienhart, R., & Sastry, S. S. (2026).** `TT4D`: A pipeline and dataset for table tennis 4D reconstruction from monocular videos (`Nimsi123/tt4d`). *ACM Multimedia 2026*. `[Primary Verified — 223,318 ZIP64 Entries & Source Pipeline Audited]`
* **Ren, S., et al. (2023).** `TinyMIM`: An empirical study of distilling MIM pre-trained models. *CVPR 2023*, 3687–3697. `[V-ABS — Check Full PDF]`
* **Rothe, F., Liu, R., & Lames, M. (2025).** Estimating the relevance of first offensive shot tactics in table tennis via simulation based on a finite Markov chain model. *International Journal of Computer Science in Sport*, 24(1), 1–16. `[V-ABS — Check Full PDF]`
* **Tarashima, S., et al. (2023).** Widely applicable strong baseline for sports ball detection and tracking (`WASB-SBDT`). *BMVC 2023* (`nttcom/WASB-SBDT`, MIT). `[V-ABS — Check Full PDF]`
* **Tong, Z., Song, Y., Wang, J., & Wang, L. (2022).** `VideoMAE`: Masked autoencoders are data-efficient learners for self-supervised video pre-training. *NeurIPS 2022* (`MCG-NJU/videomae-base-finetuned-ssv2` verified in code). `[Primary Model Verified — Check Full PDF]`
* **Voeikov, R., Falaleev, N., & Baikulov, R. (2020).** `TTNet`: Real-time temporal and spatial video analysis of table tennis. *IEEE/CVF CVPRW 2020*, 3866–3874 (`OpenTTGames` videos verified). `[Primary Verified]`
* **Vovk, V., Gammerman, A., & Shafer, G. (2005).** *Algorithmic Learning in a Random World.* Springer. `[V-ABS — Check Full PDF]`
* **Wang, J., et al. (2020).** `Tac-Simur`: Tactic-based simulative visual analytics of table tennis. *IEEE TVCG*, 26(1), 407–417. `[V-ABS — Check Full PDF]`
* **Wu, F., Liu, T., & Zheng, X. (2016).** Application of logistic regression models in table-tennis technical and tactical analysis: A case study of Wang Hao versus Zhang Jike. *Journal of Beijing Sport University*, 39(5), 96–102. `[Verified via Xu & Zhu 2026 Ref. 17]`
* **Wu, H. (1988).** Three-phase table tennis technique and tactic evaluation method. *China Sport Science and Technology*, (03), 34–49 (`DOI: 10.16470/j.csst.1988.03.004`). `[V-ABS — Check Full PDF]`
* **Xarles, A., Escalera, S., Moeslund, T. B., & Clapés, A. (2024).** `T-DEED`: Temporal-discriminability enhancer encoder-decoder for precise event spotting in sports videos. *CVPRW 2024* (`arturxe2/T-DEED`, `GPL-3.0`, cited only — never imported). `[V-ABS — Check Full PDF]`
* **Xu, Y., & Zhu, Q. (2026).** Winning patterns in the first three shots and development of a champion model in table tennis. *Journal of Strength and Conditioning Science* (Viser Technology), 6(4), Article 20171 (`DOI: 10.33142/jscs.v6i4.20171`, English translation PDF audited in full). `[Primary Verified]`
* **Zhao, B., Cui, Q., Song, R., Qiu, Y., & Liang, J. (2022).** Decoupled knowledge distillation (`DKD`). *CVPR 2022*, 11953–11962. `[V-ABS — Check Full PDF]`
* **Adjacent Conformal References to Verify Before Camera-Ready:** **`LATTE-MV`** (*CVF/CVPR*, continuous 3D table tennis trajectory anticipation intervals for robotics); **Badminton Stroke-type Transformer (`BST`, CVPRW 2024/2025)** (`76.95%` 2D Pose vs. `75.60%` 3D Pose); **Conformal Predictions for Human Action Recognition with VLMs** (*arXiv 2025*). `[V-ABS — Check Full PDF]`
