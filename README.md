# TT-Coach: Calibrated Expected Point Value, 4-Stream Dual-Crop Stroke SOTA & Grounded Coaching XAI

[![Live Demo](https://img.shields.io/badge/Live_App-tt--coach--ten.vercel.app-0f766e?style=flat-square)](https://tt-coach-ten.vercel.app/)
[![CI/CD & k3d](https://github.com/BrunoKreiner/tt-coach/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/BrunoKreiner/tt-coach/actions/workflows/ci-cd.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-1b365d?style=flat-square)](LICENSE)

**Live App (Installable Phone PWA):** [https://tt-coach-ten.vercel.app/](https://tt-coach-ten.vercel.app/) · **Training Log Bridge:** [varia-chi.vercel.app/training-log](https://varia-chi.vercel.app/training-log)  
**Author:** Bruno Baptista Kreiner (MSc Data Science, ZHAW · Zurich)  
**License:** Clean-Room MIT / Apache-2.0 / BSD-3 *(zero GPL-3.0 code; zero non-commercial SMPL/Human3.6M weights)*

An end-to-end research & production coaching system for table tennis that unifies:
1. **Leak-Free Tactical Expected Point Value (`EPV`)** on 3D match trajectories (`TT4D`, 1,518 live shots),
2. **4-Stream Dual-Crop Video Stroke Recognition (`Step 3h`)** establishing the first ML benchmark on `Extended OpenTTGames` (`arXiv:2512.19327`),
3. **Deterministic Biomechanical Concept Bottlenecks (`C1–C8`) + Split Conformal Prediction + a Grounding & Refusal-Alignment Coaching Judge** (zero hallucinated metrics or low-sample advice), and
4. **A CHF 0/Month Cloud-Native & Lakehouse Stack** (React/Vite + FastAPI + Neon Postgres + Azure Container Apps `switzerlandnorth` scale-to-zero + ephemeral `k3d`/Helm CI + Databricks Medallion Delta Lake).

---

## System Architecture

```mermaid
flowchart LR
  V["Match Video (1080p60/120)"] --> H["Gap-Bridged Kinematic Hit Detector (16.7 ms med err)"]
  H --> S["Step 3h 4-Stream Dual-Crop SOTA<br/>(VideoMAE Full + Player-Zoom + ViTPose TemPose-TT v2 + 2D Ball Triad)"]
  S --> C["Deterministic Concepts C1–C8<br/>+ Split Conformal 90% Sets"]
  C --> J["Grounded Coaching Brief (EN/DE)<br/>+ Deterministic Grounding & Refusal Judge"]
  J --> UI["Stage 4 Progressive-Disclosure App<br/>(1-Tap Sheet · Auto-Labeler · varia-chi Export)"]
  UI --> API["FastAPI + OpenCV 4-Corner Homography<br/>(Docker · Azure ACA min=0 · k3d Helm CI)"]
  API --> DB["Neon/Supabase Postgres<br/>+ Databricks Bronze/Silver/Gold + MLflow"]
```

---

## Verified Empirical Highlights (Match-Disjoint Unseen Test Splits)

| Pillar | Benchmark & Protocol | Key Verified Result | Reference |
| :--- | :--- | :--- | :--- |
| **Tactical EPV (`DQ1`)** | `TT4D` 3D Singles (`359` rallies / `1,518` shots, 5-Fold `GroupKFold`) | **`Brier = 0.2470`** (`+1.60%` skill, `ECE = 3.13%`, `AUC = 0.569`, cluster-bootstrap $p = 0.012\text{–}0.026$). Proved coarse `3×3` zones + 3D player pose beat noisy raw mm 3D trajectories (`0.544 → 0.525`). | [step2b_tt4d_tournament.py](ml/src/tt_epv/models/step2b_tt4d_tournament.py) |
| **In-Sample Critique (`DQ1`)** | `Extended OpenTTGames` LOVO-CV Replication of Xu & Zhu (2026) | Main-effects 3-ball logistic drops to **`-6.46%` Brier skill** (`Brier = 0.2672`) out-of-sample. | [step2a_tournament.py](ml/src/tt_epv/models/step2a_tournament.py) |
| **4-Stream Dual-Crop Vision (`DQ2`)** | Unseen `test_1..7` (`N = 323`, incl. 3 left-handed videos; zero test peeking) | **`99.7%` Serve Acc (`100%` in 3-stream)** · **`92.6%` Calibrated Wing** (`93.0%` visible; **`99.2%`** on `74%` confident strokes `p >= 0.80`) · **`86.4%` Coarse 3-Way** · **`79.9%` Tech-6** · **`73.4%` Joint-12** (`+31.9 pp` over `3.67 MB` edge CNN) · **`~39–54 s`/set** on RTX 3090. | [step3h_dual_crop_sota.py](ml/src/tt_epv/vision/step3h_dual_crop_sota.py), [wing_calibration_fix.py](ml/src/tt_epv/eval/wing_calibration_fix.py) |
| **Unlabeled Hit Proposals (`DQ3`)** | Gap-Bridged Linear Trajectory Intersection (`test_1..7` ball-tracked, `N = 202`) | **`85.2%` Recall** (`97.0%` Serve recall, `81.1%` F1, **`99.4%` L/R side acc**, **`16.7 ms`** median error) — `8.7×` jump over naive continuous `v_x`. | [gap_bridged_hit_detector.py](ml/src/tt_epv/vision/gap_bridged_hit_detector.py) |
| **Grounded XAI & Judge (`DQ3`)** | `C1–C8` Concept Bottleneck + 100-Case Adversarial Stress Benchmark | **`74.9%` Concept-to-SOTA Fidelity** (`12` physical scalars) · **Judge F1 = `100.0%`** (`80/80 TP, 0 FP`) · **`100/100` brief pass rate** · **`0` ungrounded numbers** (EN & DE). | [concept_bottleneck.py](ml/src/tt_epv/xai/concept_bottleneck.py), [grounding_refusal_judge.py](ml/src/tt_epv/xai/grounding_refusal_judge.py) |

---

## Key Publication Figures (Reproduced from Verified JSON Artifacts)

> Regenerate all vector PDFs (`paper/figures/`) and 300-DPI PNGs (`docs/figures/`) via `python scripts/generate_paper_figures.py`.

### 1. Tactical EPV Feature-Tier Ablation (`TT4D`, `N = 1,518` Live Shots)
![Stage 2b TT4D EPV Ablation](docs/figures/fig1_epv_ablation.png)

### 2. Extended OpenTTGames Benchmark & Forensic Wing Calibration (`test_1..7`, `N = 323`)
![Extended OpenTTGames SOTA & Forensic Wing Curve](docs/figures/fig2_vision_frontier_and_wing_forensics.png)

### 3. Conformal Rare-Class Safety & 100-Case Grounding/Refusal Judge Benchmark
![Conformal Coverage & Grounding Judge Stress Benchmark](docs/figures/fig3_conformal_and_judge.png)

---

## Quickstart

### 1. Run All 26 Automated Tests (ML, Vision ONNX, XAI Judge, Stage 5 Infra & Stage 8 Full-Match Pipeline)
```powershell
$env:PYTHONPATH="Z:\tischtennis\ml\src;Z:\tischtennis"
& Z:\tischtennis\.venv\Scripts\python.exe -m unittest discover -s Z:\tischtennis\ml\tests -v
```

### 2. Run the App Locally (RTX 3090 Full-Match `.mp4` Pipeline + React/Vite Workbench)
```powershell
# Terminal 1 — FastAPI SOTA, Full-Match .mp4 GPU Worker & Grounded XAI API (http://127.0.0.1:8000/docs)
$env:PYTHONPATH="Z:\tischtennis\ml\src;Z:\tischtennis"
& Z:\tischtennis\.venv\Scripts\python.exe -m uvicorn services.api.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Stage 4/8 Coaching Workbench (http://127.0.0.1:5173)
Set-Location Z:\tischtennis\apps\web
npm install; npm run dev
```
Open **Tab 2 (`AI Auto-Labeler`) → *"Analyze Your Own Match Video (.mp4) on Local GPU"***, drop a clip or paste a 20–45 min local `.mp4` path (zero-copy), click the **4 table corners** to lock ITTF `3×3` zones + the multi-table gym **Play-Zone mask**, and launch RTX 3090 analysis. Once `>= 50` club strokes are confirmed, adapt Step 3h to your gym angle via:
```powershell
& Z:\tischtennis\.venv\Scripts\python.exe -m tt_epv.vision.lp_lora_club_adapt `
  --labels-json Z:\tischtennis\.tmp\tt-lp-lora-active-labels-50.json `
  --strips-dir  Z:\tischtennis\.tmp\jobs\<job_id>\strips
```

### 3. Docker Compose / Cloud / Databricks
- **Local Full Stack (Postgres + API):** `docker compose up --build`
- **Azure Container Apps (`switzerlandnorth`, `min_replicas = 0`):** `cd infra/terraform && terraform init && terraform plan`
- **Kubernetes CI Smoke Test:** Automated via `k3d` + Helm in [.github/workflows/ci-cd.yml](.github/workflows/ci-cd.yml)
- **Databricks Free Edition Lakehouse:** `cd databricks && databricks bundle validate && databricks bundle deploy -t dev`

---

## Documentation Index
- **Coach & Engineer Manual:** [docs/USER_GUIDE.md](docs/USER_GUIDE.md)
- **Research Paper Draft (LaTeX + BibTeX):** [paper/main.tex](paper/main.tex) · [paper/references.bib](paper/references.bib)
- **Complete Living Monograph (EN + DE):** [docs/monograph-tactical-epv-and-stroke-recognition.md](docs/monograph-tactical-epv-and-stroke-recognition.md)
- **Chronological Lab Notebook (Entries 001–022):** [docs/lab-notebook.md](docs/lab-notebook.md)
- **Architecture Decision Records (`ADR-001`–`003`):** [docs/adr/](docs/adr/)
- **Interview Defense Guide:** [docs/INTERVIEW_DEFENSE.md](docs/INTERVIEW_DEFENSE.md)
- **Companion Training Log App:** [varia-chi.vercel.app/training-log](https://varia-chi.vercel.app/training-log)
