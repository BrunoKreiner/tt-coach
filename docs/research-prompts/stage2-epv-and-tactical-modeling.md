# Stage 2 External Deep-Research Prompt: Tactical Sequence Modeling & Expected Point Value (EPV) in Table Tennis

> **How to use:** Copy-paste the prompt block below into **Gemini Deep Research**, **Perplexity Deep Research**, **Claude Research**, or a separate research session to cross-check Stage 2 modeling assumptions before we finalize `ADR-002` and write the Stage 2 benchmark code.

```text
Conduct a rigorous mathematical and methodological review of "Stroke-Level Win Probability, Expected Point Value (EPV), and Tactical Sequence Modeling in Table Tennis and Racket Sports (1989–2026)". Cite specific papers, authors, equations, sample sizes, and reported metrics (Brier Score, Log-Loss, ECE, ROC-AUC, McFadden R²).

Answer these 5 questions strictly from published literature without guessing:

1. CLASSICAL TABLE TENNIS TACTICAL FRAMEWORKS & THEIR MATHEMATICAL FLAWS:
   - Compare Wu Huanqun's Three-Phase Assessment Theory (1989), Yang & Zhang's Four-Phase Evaluation Theory (2014), Kołodziej et al.'s (2022) modified observation reliability study, and German/European Markov-chain table tennis models (Martin Lames, Mark Pfeiffer — absorbing Markov chains and ΔPP performance relevance).
   - What exact mathematical distortions occur when using (a) raw phase scoring/usage rates, (b) main-effects-only binary logistic regression on first-three-ball categories (e.g., Wu Fei et al. 2016; Xu & Zhu 2026), or (c) stationary 1st-order Markov chains?

2. EXPECTED POINT VALUE (EPV) & SHOT QUALITY IN RACKET SPORTS:
   - How is stroke-by-stroke EPV / Win Probability / Shot Quality formally defined in modern tennis (e.g., Stephanie Kovalchik, Hawk-Eye spatiotemporal EPV) and badminton (NYCU CoachAI / ShuttleSet: ShuttleNet, RallyTemPose, stroke influence)?
   - How do these papers decompose a shot's value into "incoming difficulty / context" vs. "shot execution quality (ΔEPV)" vs. "unforced error risk"?

3. TABULAR GBDTs & HIERARCHICAL BAYES VS. DEEP SEQUENCE MODELS ON <10,000 RALLIES:
   - On small-to-medium sports event sequences (N = 250 to N = 5,000 rallies), when do Hierarchical Mixed-Effects / Empirical Bayes models or Gradient Boosted Decision Trees (CatBoost / LightGBM with lag features) outperform LSTMs/Transformers on out-of-sample Brier Score and calibration?
   - What inductive biases or regularization strategies are required if training a lightweight Sequence Transformer on ~3,000 rallies?

4. SPATIOTEMPORAL & BIOMECHANICAL FEATURE ENGINEERING FROM 3D TRAJECTORIES + POSE:
   - Given 3D ball trajectories (bounce coordinates x,y, net clearance z_net, 3D speed, noisy relative spin proxy) and 3D player joint skeletons (21 joints per player), which low-dimensional domain features carry the highest predictive signal for rally outcome while remaining robust to monocular reconstruction noise?

5. STRICT EVALUATION & ANTI-LEAKAGE PROTOCOL FOR KDD / ECML-PKDD MLSA:
   - Why does rally-level random train/test splitting leak player/match/camera distributions, and how should GroupKFold (grouped by match / YouTube video ID) and calibration diagnostics (reliability diagrams, Expected Calibration Error, Brier Skill Score) be structured?
```
