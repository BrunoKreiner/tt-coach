# TT-Coach User & Engineering Guide

This standalone guide separates practical **courtside coaching usage & filming** (Part 1) from **engineering deployment & reproducibility** (Part 2). For full experimental tables and academic literature, see [paper/main.tex](file:///z:/tischtennis/paper/main.tex) and [docs/monograph-tactical-epv-and-stroke-recognition.md](file:///z:/tischtennis/docs/monograph-tactical-epv-and-stroke-recognition.md).

---

## Part 1 — Coach Field Guide (Filming & Using the Workbench)

### 1.1 Filming Setup for `99%` Forehand/Backhand & `3×3` Placement
Our forensic audit of `Extended OpenTTGames` proved that camera angle governs real-world accuracy more than model size:
* **Recommended Tripod Angle (`35°–45°` Elevated Rear-Corner):** Place a smartphone `2.5–3.0 m` behind one back corner at `1.8–2.2 m` height.
  * Keeps `2 m` behind *both* endlines in-frame (prevents the `18.5%` off-camera crop misses seen in fixed broadcast side views).
  * Turns Forehand vs. Backhand from hidden optical depth into clear horizontal left-to-right motion.
  * Exposes all 4 white table corners + net posts for exact **4-Corner ITTF Homography** (`2.74 m × 1.525 m` → `3×3` bounce zones).
* **Video Settings:** `1080p` @ `60 fps` (or `120 fps` *only if* audio remains enabled — never disable `48 kHz` audio, which anchors impact clicks and separates brush-spin loops from flat blocks). Lock exposure/focus and keep the tripod static.
* **Optional Multi-Angle Validation Protocol (for Club Benchmarking & LinkedIn Demos):** Mount Phone A at `90°` side and Phone B at `40°` rear-corner simultaneously, clap loudly once before Set 1 to sync both streams to `< 2 ms`, and record `3–4` sets (`~240–300` strokes).

### 1.2 Using the 3-Tab Coaching Workbench (`http://127.0.0.1:5173`)
1. **Tab 1 — Live 1-Tap Sheet (`1-Tap Strichliste`):**
   * Designed for real-time match logging with zero dropdown clutter: tap `+` (Point Won) or `−` (Unforced Error) directly on any of the 10 compact `FH | BH` stroke tiles.
   * Click any stroke title to reveal its Win% and current-set tally on demand.
   * Expand **Between-Set Notes** during the 60-second set break to log subjective feel ratings (`1–5`).
2. **Tab 2 — AI Video Auto-Labeler (`KI Video-Auto-Labeler`):**
   * Calm **1-clip-at-a-time** review flow powered by our Step 3h Dual-Crop SOTA model (`99.7%` Serve, `99.2%` on confident Wing strokes, `79.9%` Tech-6).
   * **Clear shots (`|C| = 1`):** Tap **`Looks Right — Confirm & Next`** to log and auto-advance.
   * **Borderline shots (`|C| >= 2`, e.g., `{BH Block, BH Loop}`):** Tap the better match of the two Conformal buttons.
   * **Club Adaptation Export:** Once you confirm `~50` club strokes, click **`Export JSON`** to download an `LP-LoRA` adaptation dataset.
   * **4-Corner Calibration:** Expand **4-Corner ITTF Table Calibration** to map your `40°` tripod corners into exact ITTF meters and unlock `3×3` bounce zones.
3. **Tab 3 — Match Summary (`Match-Zusammenfassung`):**
   * Shows **3 plain-language cards** (*Biggest Leak*, *Best Weapon*, *Next Practice Focus* mapped directly to [varia-chi.vercel.app/training-log](https://varia-chi.vercel.app/training-log)).
   * **Click any card** to inspect its fact-check proof (`0` ungrounded numbers, verified counts).
   * Categories with `< 5` strokes or uncalibrated sensors are **automatically withheld** (click the quiet `ⓘ` line to inspect abstentions).
   * Expand **Technical / ML Details** to run the live **Grounding & Refusal Judge Sandbox** or copy/download the `varia-chi` JSON plan.

---

## Part 2 — Engineering & Cloud Deployment Runbook

### 2.1 Local Development (Windows PowerShell, Caches on `Z:\`)
```powershell
$env:TEMP="Z:\tischtennis\.tmp"; $env:TMP="Z:\tischtennis\.tmp"
$env:HF_HOME="Z:\tischtennis\.hf_cache"; $env:TORCH_HOME="Z:\tischtennis\.torch_cache"
$env:PYTHONPATH="Z:\tischtennis\ml\src;Z:\tischtennis"

# Run all 22 unit, XAI Judge, FastAPI, and Stage 5 infrastructure tests
& Z:\tischtennis\.venv\Scripts\python.exe -m unittest discover -s Z:\tischtennis\ml\tests -v

# Reproduce key ML benchmarks
& Z:\tischtennis\.venv\Scripts\python.exe Z:\tischtennis\ml\src\tt_epv\models\step2b_tt4d_tournament.py
& Z:\tischtennis\.venv\Scripts\python.exe Z:\tischtennis\ml\src\tt_epv\vision\step3h_dual_crop_sota.py
& Z:\tischtennis\.venv\Scripts\python.exe Z:\tischtennis\ml\src\tt_epv\eval\wing_calibration_fix.py
& Z:\tischtennis\.venv\Scripts\python.exe Z:\tischtennis\ml\src\tt_epv\vision\gap_bridged_hit_detector.py
& Z:\tischtennis\.venv\Scripts\python.exe Z:\tischtennis\ml\src\tt_epv\xai\grounding_refusal_judge.py
```

### 2.2 Zero-Cost Production Deployment (`CHF 0/month`)
1. **Frontend (Vercel Free Tier):** Point Vercel Root Directory to `apps/web`, build command `npm run build`, output `dist`, and set `VITE_API_BASE` to your Azure Container App HTTPS URL.
2. **Database (Neon / Supabase Free Tier):** Execute [infra/sql/001_schema.sql](file:///z:/tischtennis/infra/sql/001_schema.sql) once to create all 5 relational tables (`matches`, `homography_calibrations`, `stroke_events`, `active_learning_labels`, `coaching_brief_audits`).
3. **Serverless API (Azure Container Apps `switzerlandnorth`):**
   ```bash
   cd infra/terraform
   terraform init
   terraform apply -var="container_image=ghcr.io/<your-gh-user>/tischtennis-sota-api:latest" \
                   -var="database_url=postgresql://..."
   ```
   `min_replicas = 0` ensures **CHF 0/month** idle cost within Azure's free consumption grant.
4. **Kubernetes CI Proof:** Every push/PR runs [.github/workflows/ci-cd.yml](file:///z:/tischtennis/.github/workflows/ci-cd.yml), which builds the Docker image, spins up a real ephemeral `k3d` cluster, deploys [infra/helm/tt-sota-api](file:///z:/tischtennis/infra/helm/tt-sota-api/Chart.yaml), and verifies `/health` and `/api/v1/xai/judge` live inside Kubernetes.
5. **Databricks Free Edition Lakehouse:**
   ```bash
   cd databricks
   databricks bundle validate
   databricks bundle deploy -t dev
   databricks bundle run tt_medallion_pipeline -t dev
   ```
