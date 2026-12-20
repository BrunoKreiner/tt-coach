# ADR-002: Mathematical Formulation, Noise-Aware Feature Tiers, and Model Tournament for Tactical EPV

* **Status:** Proposed — Cross-Verified with Independent Opus 5.5 Literature Audit (Ready for Gate 2 Lock)
* **Date:** 2026-12-11
* **Author:** Bruno Baptista Kreiner
* **Cross-Check Sources:**
  * Primary PDF & Byte Audit (`scripts/stage1_data_audit.py`, Xu & Zhu 2026 PDF)
  * External Independent Literature Review (`review_stroke_level_wp_epv.md`)

---

## 1. Cross-Checked Literature Synthesis & Bibliographic Corrections

Combining our primary-source inspection with the independent external review established exact provenance and resolved gaps on both sides:

1. **Chinese Three-Phase & Four-Phase Lineage:**
   * **Wu Huanqun (1988)** (*China Sport Science and Technology*, (03), 34–49, DOI `10.16470/j.csst.1988.03.004`) and **Wu & Li (1989)** introduced the Three-Phase method (serve-attack: strokes 1, 3; receive-attack: strokes 2, 4; stalemate/rally: $\ge 5$).
   * **Yang & Zhang (2014)** (*J. Tianjin Univ. Sport* 29(5):439–442) and **Yang, Li, Zhou & Zhang (2023)** (*BMC Sports Sci. Med. Rehabil.* 15:127, 258 matches) split the rally phase by initial server into Four Phases.
   * **Grycan, Kołodziej & Bańkosz (2022)** (*Applied Sciences* 12(16):8235, 1 match / 88 rallies / 7 raters) showed inter-rater agreement is high at coarse Levels 1–2 ($\text{Kendall's } W > 0.77$) **but drops sharply at fine-grained Level 3 ($W = 0.46\text{--}0.60$)**—directly motivating why live courtside human tagging must stay coarse (`2-tap` Level 1–2) while finer spatial/temporal signals come from video/CV.
   * *Mathematical flaws:* Confounded by opponent & selection into late phases (Simpson's paradox), assigns 100% of credit to the terminal phase (ignoring setup strokes), and reports unshrunk small-sample binomial ratios ($SE \approx \sqrt{p(1-p)/n} \approx 0.11$ at $n=20$).

2. **First-Three-Ball Binary Logistic Regression:**
   * **Wu Fei, Liu Tianli & Zheng Xiaoying (2016)** (*J. Beijing Sport Univ.* 39(5):96–102, CNKI) and **Xu Yiyan & Zhu Qizhi (2026)** (8 matches / 755 valid rallies of Wang Chuqin vs. Hugo Calderano; reports $\text{McFadden } R^2 = 0.028$ on Wang's serve and $0.017$ on Hugo's serve in Table 4 notes).
   * *Mathematical flaws:* Main-effects-only specification omits `serve x receive x 3rd_ball` tactical interactions; excludes service errors and direct 2nd-ball points (selection bias); ignores match-level clustering; and lacks spatial, temporal, or posture covariates.

3. **Absorbing & Higher-Order Markov Chains in Table Tennis:**
   * **Pfeiffer, Zhang & Hohmann (2010)** (*IJSSC* 5(2):205–222), **Wenninger & Lames (2016)** (*IJCSS* 15(1):22–36, 259 matches — exact $\Delta PP$ perturbation with difficulty function $h(x) = 0.01 + 0.05 \cdot 4x(1-x)$, max $6\%$), **Wang et al. (2020) `Tac-Simur`** (*IEEE TVCG* 26(1):407–417, hybrid 2nd-order Markov chain), and **Rothe, Liu & Lames (2025)** (*IJCSS* 24(1):1–16, 105 Tokyo 2020 matches — **First-Offensive-Shot (`FOS`) Markov chain**, concurrent validity $r = 0.91$).
   * *Limitation:* Stationary transition matrices cannot condition smoothly on continuous shot timing, bounce geometry, player court displacement, and score pressure without combinatorial state explosion.

4. **Racket-Sport EPV, Shot Quality & Confirmed Novelty Gaps:**
   * **Tennis:** **Kovalchik et al. (2020) `VON CRAMM`** (`arXiv:2005.12853` — decomposes `VAST` execution value, `Shot IQ` selection, and `VACC` court coverage), **Chan, Fearing, Fernandes & Kovalchik (2022)** (*JQAS*, `arXiv:2110.01527` — MDP value $V^\pi_\epsilon(s)$ separating target policy $f_s(a)$ from execution noise $\epsilon$), and **Mlakar & Kovalchik (2020)** (**time-to-net** temporal feature `200–800 ms` adding `+8 pp` outcome accuracy).
   * **Badminton:** **Wang et al. (ICDM 2021; KDD 2023 `ShuttleSet`)** (`1,409–3,685` rallies; deep `ShuttleScorer` achieves `AUC = 0.8371–0.8966`, `Brier = 0.1329–0.1574`), and **Ibh, Graßhof & Hansen (CVPRW 2024 `RallyTemPose`, ITU/AAU Denmark)**.
   * **Three Verified Open Gaps in Published Literature:**
     1. **No published table tennis paper** formalizes a **VAEP / VAST-style decomposition** separating *incoming ball difficulty* from *stroke execution value added* ($\Delta\text{EPV}^{\text{exec}}_i$).
     2. **No published table tennis or badminton study** benchmarks **Empirical Bayes / Mixed-Effects** and **post-hoc calibrated lagged GBDTs (`CatBoost`/`LightGBM`)** head-to-head against **Sequence Transformers** on match-grouped out-of-sample **Brier Score** and **ECE** in the $N < 10{,}000$ rally regime (where Grinsztajn et al., NeurIPS 2022 & McElfresh et al., 2023 show GBDTs dominate tabular benchmarks).
     3. **No published table tennis study** evaluates **view-invariant 3D player posture summaries** + **monocular noise-aware ball features** for rally win probability.

---

## 2. Formal EPV & Execution-Quality (`VAST` / `VAEP`) Decomposition

Let $Y \in \{0, 1\}$ indicate whether the **Server** wins the rally, and let $s_i$ denote the observed game state immediately after shot $i$ (or pre- rally state $s_0$ encoding score state & server identity). Define:
$$\text{EPV}(s_i) = P(Y = 1 \mid s_{0:i})$$
From the striking player $p(i) \in \{\text{Server}, \text{Receiver}\}$'s perspective (with sign $\sigma_i = +1$ if $p(i)=\text{Server}$ else $-1$), total stroke value change decomposes into:
$$\sigma_i\big(\text{EPV}(s_i) - \text{EPV}(s_{i-1})\big) = \underbrace{\sigma_i\Big(\text{EPV}(s_i) - \mathbb{E}[\text{EPV}(s_i) \mid s_{0:i-1}]\Big)}_{\text{Execution Value Added (VAST Residual)}} + \underbrace{\sigma_i\Big(\mathbb{E}[\text{EPV}(s_i) \mid s_{0:i-1}] - \text{EPV}(s_{i-1})\Big)}_{\text{Baseline Drift (0 under Martingale Law of Iterated Expectations!)}}$$

> **Key Mathematical Insight (Law of Iterated Expectations):** Under a well-calibrated sequential probability model where $\text{EPV}(s_{i-1}) = \mathbb{E}[Y \mid s_{0:i-1}] = \mathbb{E}[\mathbb{E}[Y \mid s_{0:i}] \mid s_{0:i-1}] = \mathbb{E}[\text{EPV}(s_i) \mid s_{0:i-1}]$, **the second term vanishes to zero iff $\text{EPV}$ is properly calibrated!** However, if we condition on the *chosen stroke/target intention* $a_i$ (analogous to Chan et al. 2022 & VON CRAMM), then:
> $$\sigma_i\big(\text{EPV}(s_i) - \text{EPV}(s_{i-1})\big) = \underbrace{\sigma_i\Big(\mathbb{E}[\text{EPV}(s_i) \mid s_{0:i-1}, a_i] - \text{EPV}(s_{i-1})\Big)}_{\text{Tactical Selection / Shot IQ}} + \underbrace{\sigma_i\Big(\text{EPV}(s_i) - \mathbb{E}[\text{EPV}(s_i) \mid s_{0:i-1}, a_i]\Big)}_{\text{Physical Execution Quality (VAST)}}$$
> This directly explains **why probability calibration (Brier Score & ECE) is mathematically mandatory** for valid $\Delta\text{EPV}$ attribution!

---

## 3. Monocular Noise-Aware Feature Ablation Tiers

Motivated by **Gossard, Ziegler & Zell (`TT3D`, CVsports 2025 — monocular 3D MAE `12.4–29.8 cm`)**, **Kienzle et al. (WACV 2026 — binary spin accuracy `89.5%–97.1%`, unvalidated continuous RPM)**, and **Mlakar & Kovalchik (2020 — temporal `time-to-net`)**:

* **Tier F1 — Discrete Sequence & Score Context:** Shot index $k$, server/receiver turn, score state (`early`, `late`, `clutch >= 9-9`, point differential), and stroke/FOS category (where available).
* **Tier F2 — Noise-Robust Temporal & Coarse Spatial/Spin Features *(Shared Schema with Human Courtside Logger!)*:**
  * Frame-timed **inter-hit duration $\Delta t_{\text{hit}}$** and **hit-to-bounce time $\Delta t_{\text{bounce}}$** (immune to monocular depth error!).
  * **Coarse `3x3` bounce zone** (`short / half-long / long` $\times$ `left / middle / right` — cell dimensions `~45 x 50 cm` comfortably above the `12–30 cm` monocular MAE floor) + signed table-edge safety margin.
  * **Binary/ordinal spin sign** (`topspin / neutral / backspin` + sidespin sign).
* **Tier F3 — Raw Continuous 3D Trajectory & Continuous Local Spin (`Hz`):** Raw $(x_{\text{bounce}}, y_{\text{bounce}}, z_{\text{net}})$, 3D speed $\|\mathbf{v}\|$, and raw continuous local spin vector $(s_x, s_y, s_z)$ in `Hz` — explicitly testing whether raw continuous monocular reconstructions *help* or *overfit noise* compared to Tier F2!
* **Tier F4 — View-Invariant 3D Player Posture Summaries:** Striker distance behind endline ($\Delta x_{\text{table}}$), lateral reach offset between hip and ball at contact ($\Delta y_{\text{reach}}$), and opponent lateral/depth court displacement.

---

## 4. Strict Anti-Leakage & Nested Calibration Tournament (`M0`–`M4`)

Following **Kapoor & Narayanan (2023, `L1/L2/L3` leakage taxonomy)**, **Niculescu-Mizil & Caruana (ICML 2005)**, **Guo et al. (ICML 2017)**, and **Walsh & Joshi (2024)**:

1. **Grouping:** Outer 5-fold **`GroupKFold` grouped strictly by `match_id` (`<youtube_id>`)**. Zero preprocessing, scaling, Empirical-Bayes priors, or lag statistics are ever computed across split boundaries.
2. **Nested Post-Hoc Calibration:** Inside each training split, 20% of *training matches* form a disjoint **group-held-out calibration fold** used solely to fit:
   * Platt / Isotonic calibration for **`M3` (`LightGBM` / `CatBoost` with lag-1/lag-2 features)** (correcting boosted-tree sigmoid under-confidence), and
   * Temperature Scaling ($T > 0$) for **`M4` (Causal Sequence `EPV` Transformer, $d=64, L=2$)** (correcting neural over-confidence).
3. **Baselines Included:**
   * **`M0`:** Empirical-Bayes Beta-Binomial Phase & Stroke Shrinkage (vs. unshrunk Wu 1988 Three-Phase).
   * **`M1`:** Main-Effects First-Three-Ball Logistic Regression (Xu & Zhu 2026 specification).
   * **`M2`:** Sequence-Interaction Logistic & **First-Offensive-Shot (`FOS`) Absorbing Markov Chain** (Wenninger & Lames 2016; Rothe, Liu & Lames 2025).
   * **`M3`:** Group-Calibrated Lagged GBDT (`LightGBM` / `CatBoost`).
   * **`M4`:** Group-Temperature-Scaled Causal Sequence `EPV` Transformer.
4. **Metrics Reported (with bootstrap 95% CIs over held-out matches):**
   * **Brier Score (BS)** & **Brier Skill Score ($\text{BSS} = 1 - \text{BS}/\text{BS}_{\text{ref}}$)** against serve/receive base rate,
   * **Log-Loss** & **McFadden Pseudo-$R^2$**,
   * **Expected Calibration Error (ECE, $M=10$ quantile bins)** + Reliability Diagrams,
   * **ROC-AUC**.
