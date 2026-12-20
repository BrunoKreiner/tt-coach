# Zurich ML & Data Engineering Interview Defense Guide

**Your Core Story (90-Second Pitch):**
> *"I took a 2026 sports-science paper on table tennis tactics, replicated it under strict match-disjoint cross-validation, and proved its in-sample regression actually scores **$-6.46\%$ Brier skill** out-of-sample. I then built a full end-to-end multimodal ML & Data Engineering system: calibrated Expected Point Value (`EPV`) on 3D `TT4D` trajectories (`ECE 3.13%`, cluster-bootstrap $p=0.012$), the first ML benchmark on `Extended OpenTTGames` using a 4-stream Dual-Crop `VideoMAE` + `ViTPose` `TemPose-TT` + `2D Ball Triad` pipeline (`99.7%` Serve, `92.6%` / `99.2%` confident Wing, `79.9%` Tech-6 in `<55s` per set), and—connecting directly to my ZHAW MSc thesis on RAG Grounding & Refusal Judges—a **Deterministic Biomechanical Concept Bottleneck (`C1–C8`) + Split Conformal + Grounding/Refusal Coaching Judge** (`100%` F1 on a 100-case hallucination stress suite). Everything runs clean-room MIT/Apache-2.0 on a CHF 0/month stack: React/Vite, Dockerized FastAPI on Azure Container Apps (`switzerlandnorth`, scale-to-zero), Neon Postgres, ephemeral `k3d` Kubernetes/Helm CI, and a Databricks Medallion Delta Lakehouse."*

---

## Top 10 Tough Interviewer Questions & Razor-Sharp Answers

1. **"Why did you NOT just use GPT-4o / Gemini 2.5 Pro to classify the table tennis videos?"**
   * *Answer:* On `FineBadminton / FBBench` (2025), frontier Video-VLMs peak at only `38.6%–45%` on fast racket strokes because low-FPS visual tokenization misses `1–5 ms` impacts and hallucinates stroke types from generic stance. Our specialized 4-stream stack hits `79.9%` Tech-6 / `92.6%` (`99.2%` selective) Wing in `<55s`/set, and we restrict LLMs strictly to narrating verified `C1–C8` numeric evidence checked by our deterministic Grounding Judge.

2. **"Why did raw 3D ball coordinates in `TT4D` hurt your EPV model (`AUC 0.544 → 0.525`)?"**
   * *Answer:* Monocular 3D ball uplifting has a `~10–25 cm` depth error floor (`TT3D`, CVPRW 2025). On `1,518` shots across 11 broadcasts, tree splits on noisy millimeter coordinates overfit broadcast-specific calibration error; discretizing into coarse `3×3` tactical table zones acts as a physical denoiser, and adding 3D player court displacement (`F2 + 3D Pose`) lifted AUC to `0.569` ($p=0.012$ vs base rate).

3. **"How did you prevent data leakage across both Stage 2 and Stage 3?"**
   * *Answer:* Every split is strictly **match/broadcast-disjoint** (never random frame or rally splits, which leak arena lighting, shirt colors, and player pairings). In Stage 2b, Platt/temperature calibration runs inside **nested inner `GroupKFold`**. In Stage 3, we used a strict 3-way split (`train: game_1,2,3,5` → `val: game_4` for checkpointing, temperature scaling, and conformal quantiles → `test: test_1..7` evaluated once) plus automated unit tests asserting zero future-shot or rally-length features.

4. **"Why did your `3.67 MB` edge CNN get `69%` Wing while `VideoMAE` got `90.4%`, and why did `MobileViT-XS` lose to `TSM-MobileNetV3`?"**
   * *Answer:* First, `TSM` shifts channels across time *early* inside every 2D conv stage (`60.7%`, `26–69 ms`), whereas `MobileViT-XS` (`43.7%`, `430 ms`) only fused time *after* spatial pooling—losing `40 fps` arm acceleration. Second, even with `DKD` and `TinyMIM` `7×7` relation distillation, local CNNs hit a `~69%` side-view Wing ceiling because distinguishing arm-in-front vs. arm-behind torso under mixed handedness requires space-time tubelet attention or explicit 2D skeletal keypoints.

5. **"You got `92.6%` Wing — why not `99%`?"**
   * *Answer:* Instead of guessing, I rendered 3-frame skeleton contact sheets for all 27 errors and found three concrete causes: `18.5%` were literally off-camera border crops in `OpenTTGames`, `55.6%` were uncalibrated `TemPose-TT` overconfidence (which I fixed leak-free on `game_4`, jumping confident `p >= 0.80` strokes to **`99.2%`** across `74%` of the match), and the rest were compact close-table blocks along the fixed `90°` side camera's optical depth axis. Moving to a `40°` rear-corner coaching tripod turns depth into horizontal pixels.

6. **"Why did your Step 3i Two-Player Rally Transformer NOT beat Step 3h?"**
   * *Answer:* Classic small-data bias-variance tradeoff. Pure masked opponent context alone scored `64.7%` (proving cross-player signal exists), but with only `222` training rallies across 4 matches, a sequence transformer memorized those 4 players' personal block-vs-counter habits. Meanwhile, our 14-feature `2D Ball Triad` already captured the opponent's shot mechanically with near-zero variance. Reporting negative ablations honestly is core to real ML engineering.

7. **"How does your Grounding & Refusal Judge connect to your MSc thesis?"**
   * *Answer:* In my ZHAW thesis on RAG evaluation, I built Refusal Alignment and Grounding Judges to catch hallucinations when evidence is missing or ambiguous. Here I ported that exact principle into physical sports AI with zero LLM-as-a-Judge circularity: 4 deterministic gates enforce `±0.6 pp` numeric traceability, `n < 5` sample-size refusal, `>30%` Conformal ambiguity hedging, and sensor-visibility refusal (no `3×3` claims without homography, no RPM claims without spin sensors)—achieving `100%` F1 on a 100-case stress benchmark.

8. **"Did you hit any open-source licensing traps?"**
   * *Answer:* Yes—two major ones. First, `T-DEED` and `UpliftingTableTennis` are `GPL-3.0` (excluded). Second, 3D pose lifters like `MotionBERT`, `PoseFormerV2`, and `WHAM` ship permissive MIT/Apache-2.0 *code* but non-commercial `Human3.6M` / `SMPL` *weights*. We stayed 100% clean-room MIT/Apache-2.0/BSD-3 using `ViTPose-Base` (Apache-2.0), `OpenCV` 4-corner homography (Apache-2.0), and `MediaPipe pose_world_landmarks` (Apache-2.0) for future 3D club views.

9. **"How do you prove Kubernetes & cloud skills without paying CHF 200/month for an AKS cluster?"**
   * *Answer:* Production runs on **Azure Container Apps (`switzerlandnorth`)** with `min_replicas = 0` via Terraform (`CHF 0/mo` idle) + Neon Postgres free tier + Vercel. For real Kubernetes proof, our GitHub Actions CI spins up an **ephemeral `k3d` cluster on every PR**, imports the Docker image, deploys our Helm chart (`Chart.yaml`, non-root `securityContext`, `/health` probes), and runs live in-cluster HTTP smoke tests against `/health` and `/api/v1/xai/judge`.

10. **"How does the Databricks Lakehouse fit in?"**
    * *Answer:* It's packaged as a **Databricks Asset Bundle (`databricks.yml`)** targeting Unity Catalog Medallion tables: `Bronze` ingests raw stroke/telemetry JSONs with strict schema enforcement, `Silver` cleans `xright` anomalies, computes Conformal/visibility flags, and logs verified SOTA + EPV governance metrics to **MLflow**, and `Gold` materializes Empirical-Bayes `Beta(3,3)` coaching KPIs (`n < 5` refusal flags) plus the prioritized Conformal Active-Learning queue for 50-stroke `LP-LoRA` club adaptation.
