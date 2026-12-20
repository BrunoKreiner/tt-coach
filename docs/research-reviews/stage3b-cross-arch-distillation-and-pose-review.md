# Stage 3.5 Literature Review: ViT→Mobile Cross-Architecture KD & Forehand/Backhand Disambiguation

> **Scope:** primary sources 2020–2026, plus a few pre-2020 papers that later work builds on (marked *foundational*). Applied to the Stage 3 result in [lab-notebook.md](file:///z:/tischtennis/docs/lab-notebook.md#L145-L164): the teacher reaches 88.2% FH/BH and the 0.94M student with KD reaches 68.7%.
>
> **How sure each claim is:** **[V]** = checked this session against the paper's abstract or an indexed summary of it. **[K]** = standard bibliographic knowledge that I did not re-check here (check before citing in the paper). **[H]** = my own inference or hypothesis. No primary source says it; treat it as something to test.

---

## 0. TL;DR

1. **Check against chance first.** In the 323 test strokes, 179 are backhand, so always guessing BH scores **55.4%**. The 95% binomial CI on 68.7% is about **±5 pp**, and it is wider once you allow for clustering by video. So the KD gain on wing (+4.3 pp) is **inside the noise**. The teacher-student gap (+19.5 pp) is real.
2. **Logit KD barely helps a 2-class head. This follows from the math.** Decoupled KD (Zhao et al., CVPR 2022) shows that most of KD's benefit comes from the distribution over *non-target* classes (NCKD). With K = 2 there is only one non-target class, so NCKD is exactly zero. Only "difficulty" (TCKD) gets transferred. That fits the pattern of Technique +13.3 pp and Wing +4.3 pp. **[V for DKD; H for this application]**
3. **The 768-d feature loss is a pooled target fed by a pooled student.** The teacher's mean-pooled vector is computed *after* 12 layers of position-aware attention over 8×14×14 tubelet tokens. The student applies `mean(dim=(-2,-1))` to every frame *before* any temporal mixing. A cosine loss on two pooled vectors does not tell the student where the "arm vs. torso" relation should be computed, and it cannot pass that relation through a pooling step that has already thrown it away. TinyMIM (CVPR 2023) found that *token-relation* distillation beats CLS/feature distillation for small students. **[V]**
4. **FH/BH in side view is a depth problem.** FH vs. BH is about which side of the body, across the table's width, the ball is struck on. In a side-view camera, that axis is roughly the **optical axis**, so the projection collapses it. This is the same blind spot you found for ball placement in Entry 004. What is left are occlusion order, arm-crossing shape, torso rotation and racket colour. **[H, geometric]**
5. **Horizontal flip is geometrically correct here. It mainly makes the task harder for a GAP student.** Flipping keeps wing and technique labels and maps RH-at-left ↔ LH-at-right exactly, as ADR-003 says. But it removes the shortcut "arm is on the image's left/right, so FH". The model now has to find the *racket hand* and relate it to the torso, which is a spatial-relational computation. The teacher handles it and the GAP student cannot. **[H; needs the ablation in §3]**
6. **Cheapest fixes that fit the budget, in priority order:** (i) spatial/relational token-map KD from a teacher intermediate layer, plus a non-GAP wing head; (ii) distill the **joint 12-class** distribution instead of the binary wing logits; (iii) pose used **only at training time** (Video Pose Distillation, ICCV 2021) or a tiny keypoint side-stream; (iv) MobileViT-XXS/XS as a hybrid Pareto point; (v) RGB-difference input, which I expect to help Technique more than Wing.

---

## 1. Cross-architecture KD: VideoMAE/TimeSformer → <5M mobile student

### 1.1 Why distilling only the GAP embedding and logits loses spatial-relational accuracy

| # | Mechanism | Evidence | How it shows up in your setup |
|---|---|---|---|
| M1 | **Under-determined target / information bottleneck.** A pooled vector is a permutation-invariant summary. Matching 768 numbers per clip constrains far less than matching the 1568×768 token map, and many student spatial configurations produce the same pooled vector. | FitNets (Romero et al., ICLR 2015, *foundational*) and Attention Transfer (Zagoruyko & Komodakis, ICLR 2017, *foundational*) introduced intermediate and spatial hints for this reason **[K]**. TinyMIM (Ren et al., CVPR 2023): distilling **Q-K / V-V token relations** beats distilling CLS tokens or features for ViT-Tiny/Small **[V]**. | `feat_loss = 1 - cos(proj(pooled_s), mean(tokens_t))` is the only feature signal. |
| M2 | **Binary logit KD has almost no dark knowledge.** KD = TCKD + (1 − p_t)·NCKD, and NCKD (non-target structure) drives most of the gain. | DKD (Zhao et al., CVPR 2022) **[V]**. | The wing head is 2-way at T = 3, so it receives only a confidence/difficulty signal. |
| M3 | **Feature spaces differ between architecture families.** CKA shows CNN and ViT intermediate features diverge, so naive feature mimicking across families can underperform plain logit KD. | OFA-KD (Hao et al., NeurIPS 2023): uses CKA and projects intermediate features into **logit space** **[V]**. CAKD (Liu et al., ACCV 2022): partially-cross-attention + group-wise linear projectors and multi-view robust training **[V]**. ScaleKD (NeurIPS 2024): cross-attention projector, dual-view (DCT-filtered) feature mimicking, teacher-parameter perception **[V]**. | A CNN with a local receptive field must rebuild relations the ViT gets from global attention starting at layer 1. |
| M4 | **Capacity and depth gap.** With a much shallower student, matching the teacher's *final* layer is worse than matching an *intermediate* one. | TinyMIM: an intermediate teacher layer is the better target **[V]**. TAKD (Mirzadeh et al., AAAI 2020) and Cho & Hariharan (ICCV 2019) describe the capacity gap **[K]**. | 86M → 0.94M is about 92×. |
| M5 | **Small data limits fidelity.** KD needs many teacher-labelled views. Students often do not match the teacher even when they generalise. | Beyer et al. (CVPR 2022): consistent identical views, long "patient" schedules, mixup/function matching **[V]**. Stanton et al. (NeurIPS 2021): low student-teacher fidelity **[K]**. | 961 labelled clips over 16 epochs. Your teacher and student already see the **same augmented view** (good), but the schedule is short and no unlabelled clips are used. |
| M6 | **"Where" is pooled away before "when" is modelled.** VideoMAE tubelets (2×16×16) keep arm-position-at-contact-frame bound together in each token. The student per-frame GAP removes position *before* `temp_conv` and attention pooling run. | VideoMAE (Tong et al., NeurIPS 2022) and TimeSformer (Bertasius et al., ICML 2021) keep space-time tokens **[K]**. | [`forward_features`](file:///z:/tischtennis/ml/src/tt_epv/vision/distill_videomae_to_mobile.py#L216-L232): `x.mean(dim=(-2,-1))` comes before temporal mixing. |

**Net [H]:** the teacher's pooled vector *does* encode relational information, because it is pooled after attention. The supervision, however, never says *where* the student should compute that information, and the student's own GAP placement makes it impossible to pass it on. Technique can be recognised from global motion energy and appearance, so it survives pooling. Wing needs a relation between body parts, so it does not.

### 1.2 Remedies that fit <10 MB ONNX, WebGPU/WASM, no Conv3d

| Remedy | Inference cost | What the literature supports | Expected effect on **Wing** [H] | Risks |
|---|---|---|---|---|
| **(a) Spatial-grid / token-map alignment** (teacher `(B, 8, 14, 14, 768)` ↔ student stage map at 14×14 or 7×7) | **0** (projector used only in training). Optional head change: GAP → 2×2 pool or learned spatial attention pool, a few kB. | FitNets/AT *(foundational)*; MGD (Yang et al., ECCV 2022) and ViTKD (Yang et al., 2022) **[K]**; CAKD/ScaleKD cross-attention projectors **[V]**; TinyMIM relation targets from an intermediate layer **[V]**; MVD (Wang et al., CVPR 2023) masked *feature* distillation from video teachers with spatial-temporal co-teaching **[V]** | **Highest.** Targets M1, M4 and M6 directly. | OFA-KD warns naive L2 feature matching across families can hurt. Use **relation (Gram/attention-map) losses**, which do not depend on dimensions or projectors, or cross-attention projectors. |
| **(b) RGB-difference / temporal-gradient motion input** | About 0.1–3% FLOPs. `Sub` + `Concat` (+2D conv for a TDN-style S-TDM). All ops are standard. | TDN (Wang et al., CVPR 2021): short-term TDM (stacked RGB diffs feeding early 2D layers) and long-term TDM (segment-level difference excitation) **[V]**; TEA (CVPR 2020), PAN (ACM MM 2020), MSNet (ECCV 2020) **[K]**; Temporal Gradient for semi-supervised AR (Xiao et al., CVPR 2022) treats frame difference as a cheap modality and aligns RGB↔TG features **[V]**; MARS (CVPR 2019) / D3D (WACV 2020) distil flow into RGB *(foundational)* **[K]** | **Moderate on Technique, small on Wing.** Differencing marks the moving arm and racket against a static side-view background, which helps attention and timing, but **adds no depth information**. | Your clips are **JPEG strips**: differencing independently compressed frames amplifies 8×8 block noise. Check that the crop window is **fixed per clip** in [extract_stroke_clips.py](file:///z:/tischtennis/ml/src/tt_epv/vision/extract_stroke_clips.py), otherwise crop motion leaks into the differences. |
| **(c) Hybrid/ViT student** | MobileViT-XXS 1.3M params (69.0% IN-1k), XS 2.3M (74.8%), S 5.6M (78.4%) **[V]**. FP32 ONNX ≈ 5.2 / 9.2 / 22 MB; FP16 halves this. TinyViT-5M is about 5.4M params (80.7% with IN-21k pretraining distillation, logits stored offline) **[V]**, so it needs FP16/INT8 to fit 10 MB. DeiT-Ti 5.7M **[K]** | MobileViT (Mehta & Rastegari, ICLR 2022) **[V]**; DeiT shows inductive bias passes through distillation (ICML 2021) **[K]**; OFA-KD/ScaleKD show the cross-family gap shrinks as student and teacher families get closer **[V]**; TinyViT shows small ViTs need distillation-heavy pretraining **[V]** | **High but expensive.** Per-frame self-attention over a 7×7–14×14 grid represents arm↔torso relations natively, and the student's feature space is closer to the teacher's (M3). | Data-hungry, so mitigate with ImageNet init + KD. **Avoid joint 1568-token attention.** Use per-frame attention + TSM shift / temporal attention over frame tokens. Run an export smoke test on WebGPU EP: MobileViT's unfold/fold Reshape/Transpose chains are high-rank. |
| (d) *Bonus:* multi-stage **logit-space** projectors | 0 | OFA-KD **[V]** | Medium | Still pooled, so it fixes M3 but not M6. |
| (e) *Bonus:* **pose-feature distillation** (see §2.3) | 0 | VPD (Hong et al., ICCV 2021) **[V]** | High for Wing | Needs reliable 2D pose during training. |

#### Concrete recipe for (a) in your code [H]

* **Teacher target:** take block **8 of 12** rather than the final layer (TinyMIM's intermediate-target finding). Use `output_hidden_states=True` → `(B, 1568, 768)` → reshape to `(B, 8, 14, 14, 768)`.
* **Student source:** the MobileNetV3-Small 14×14 stage (stride 16) and/or the final 7×7 map, reshaped `(B, 16, C, h, w)` → average adjacent frame pairs → `(B, 8, C, h, w)` to match the tubelet stride of 2.
* **Loss without a projector (recommended first):** per time step, compute the spatial self-similarity matrix of L2-normalised tokens and match rows with KL:

$$
\mathcal{L}_{\text{rel}}=\frac{1}{T'}\sum_{t=1}^{T'}\mathrm{KL}\!\left(\mathrm{softmax}\!\big(\tilde F_T^{t}\tilde F_T^{t\top}/\tau\big)\,\Big\|\,\mathrm{softmax}\!\big(\tilde F_S^{t}\tilde F_S^{t\top}/\tau\big)\right)
$$

  Pool the teacher 14×14 → 7×7 if you use the student's final map. This removes the 576↔768 dimension mismatch, which addresses OFA's warning.
* **Head:** replace GAP on the wing branch with 2×2 adaptive pooling (4×576 → linear) or a single-query attention pool over the 7×7 tokens. Both export as standard ops.
* **Logits:** add KD on the **joint 12-class** distribution, built as the outer product of the teacher's wing and technique softmaxes or from a joint teacher head. This gives the wing decision non-target structure (BH-flick vs. FH-flick and so on), which fixes M2. You could also apply DKD with a larger NCKD weight on the technique head.
* **Data/schedule (Beyer):** train longer, and run **function matching on unlabelled clips**. You already stream rally video, so you can sample non-labelled 16-frame windows near ball-contact events from the 12 OpenTTGames videos and match the teacher on them. This needs no labels and directly addresses M5.

```mermaid
flowchart LR
  A["16 x RGB crop"] --> B["MobileNetV3-S + TSM"]
  A2["optional: RGB-diff"] -.-> B
  B --> C["14x14 / 7x7 feature map per frame"]
  C --> D["relation KD vs VideoMAE block-8 tokens (train only)"]
  C --> E["2x2 or attention spatial pool"]
  E --> F["temporal conv + attention pool"]
  F --> G["wing / technique / balance heads"]
  G --> H["KD on joint 12-class + DKD"]
  P["2D pose (train only)"] -.-> I["VPD-style pose-feature loss"]
  C -.-> I
```

---

## 2. Forehand vs. backhand in fine-grained table tennis

### 2.1 Datasets and what they actually label

* **TTStroke-21 / MediaEval Sport task (2019–2023):** Martin, Benois-Pineau, Péteri, Morlier (LaBRI / La Rochelle / IMS Bordeaux). Natural-condition recordings at STAPS Bordeaux, 120 fps, with 20 stroke classes (FH/BH × serve/offensive/defensive subtypes) plus a negative class **[V]**. Indexed summaries say handedness is annotated, but I could not confirm this from the primary text **[unverified]**.
* **OpenTTGames** (Voeikov et al., *TTNet*, CVPRW 2020): side view, 120 fps, full HD. Labels **events only** (bounce/net/empty) and segmentation masks, with no stroke types **[V/K]**. **Extended OpenTTGames** (arXiv:2512.19327) adds FH/BH + subtype, lean/feet and outcome **[V]**. This is your benchmark.
* **P2A / P2ANet** (Bian et al.; ACM TOMM 2024): broadcast footage, 14 classes including FH/BH variants, with TSM/TSN/Video-Swin/SlowFast baselines **[V/K]**.

**Gap [H]:** I found **no primary source that reports isolated FH/BH accuracy with ablations of pose fusion or flip augmentation** on TTStroke-21, P2A or OpenTTGames. Papers report fine-grained class accuracy. So your wing-specific analysis is a publishable contribution in its own right.

### 2.2 Why CNNs confuse FH and BH in monocular side/oblique video

1. **Projection collapse (dominant cause) [H].** FH vs. BH is defined by the side of the body *across the table's width*, relative to the racket arm. In side view this is the depth axis, so the discriminative displacement of the racket is projected out. This is the same mechanism behind your Entry 004 finding that pixel x cannot see table width.
2. **Handedness is a hidden variable [H].** At the same table end, a **RH backhand** and a **LH forehand** both put the racket on the *far* side of the body. They differ only in *which hand* holds it and whether the forearm crosses in front of the torso. Without explicitly identifying the racket hand, the label is ambiguous under mixed handedness. Your test set contains lefties (test_3/5/7).
3. **Self-occlusion depends on table end [H].** With a fixed side camera, a player's racket arm faces the camera at one end and is hidden behind the torso at the other. The cue a CNN needs, forearm crossing in front of vs. behind the torso, is visible only through **occlusion order**: a local, fine-grained texture relation at low resolution. GAP is weakest exactly here.
4. **Shortcut features that do not transfer across matches [H].** Racket rubber colour (red/black, plus approved coloured rubbers on one side since 2021 **[K]**), clothing and a player's style prior all correlate with wing *within* a match. Your match-disjoint split penalises them, which is correct, but it means the student has to learn true geometry from 4 training videos.
5. **Per-video class priors vary a lot.** In test_1, 69 of 84 strokes are BH, and test_2 is 100% FH (computed from your manifest). Pooled accuracy partly measures how well the model fits each player's style. Report **per-video balanced accuracy**.
6. **Pose-estimator failure modes.** *Inversion errors* (left/right confusion within the same person) are a major error class in 2D pose (Ronchi & Perona, ICCV 2017, *foundational*) **[V]**. They are most common in exactly the profile/self-occluded views described above. VPD (ICCV 2021) also notes that off-the-shelf pose fails under sports blur, odd viewpoints and occlusion **[V]**.
7. **Label noise at fine granularity.** Grycan et al. (2022), already in your notebook, report Kendall W = 0.46–0.60 at Level 3. FH/BH is usually more reliable than subtype, but check ambiguous mid-table "switch" strokes.

### 2.3 Lightweight pose-guided / two-stream methods

| Method | Evidence | Fit for WebGPU <10 MB | FH/BH relevance |
|---|---|---|---|
| **Three-stream RGB + flow + pose** (Martin et al., MMSports 2021) | Adding the pose stream gave **faster convergence and higher accuracy** on TTStroke-21 **[V]** | ✗ as published (3D conv + optical flow), but the principle carries over | Direct TT evidence that pose adds information on top of RGB |
| **MediaEval participants:** skeleton-rendered RGB ("PRGB") as a second stream; relative keypoint time series | Gains over single-stream baselines reported **[V, summary-level only; cite the specific CEUR paper]** | Rendering is cheap; the second stream costs a duplicated backbone | Moderate |
| **Pose-only** (Kulkarni & Shenoy, CVPRW 2021) | Normalised left-handers by **mirroring x** (x' = W − x) **[V]** | ✓ tiny classifier | Shows that handedness canonicalisation is standard practice |
| **RGBPose-Conv3D / PoseC3D** (Duan et al., CVPR 2022) | RGB and pose are complementary; flip augmentation **swaps L/R joints** **[K]** | ✗ Conv3d | Principle: late or lateral fusion |
| **Video Pose Distillation** (Hong et al., ICCV 2021) | RGB student is trained to match pose features **only where pose is reliable**; evaluated on tennis, figure skating, diving, gym, and strong in few-shot settings **[V]** | ✓✓ **zero inference cost** (pose used only in training) | **Best fit for your constraints.** Adds body-part-relational supervision to the RGB student and can be combined with §1.2(a) |
| **TemPose** (Ibh et al., CVPRW 2023) / **BST** (Chang, CVPRW 2025, arXiv:2502.21085) | Skeleton + shuttle trajectory + court position Transformers for badminton stroke types **[V]** | ✓ small Transformers on keypoints | Shows that **object trajectory relative to the player** helps. In TT side view, ball width is also hidden in depth, so expect less from it [H] |
| **Keypoint sources** | BlazePose (Bazarevsky et al., 2020, arXiv:2006.10204): 33 keypoints plus a relative **z** / world landmarks **[K]**; YOLO-Pose (Maji et al., CVPRW 2022) **[K]**; RTMPose (2023) **[K]**; MoveNet (Google 2021, blog/model card, no paper) | Second model adds about 3–10 MB. Better used offline for training-time distillation | BlazePose's z channel targets the missing depth axis. Its **sign** (racket wrist in front of / behind the shoulder plane) may be enough even if it is noisy [H] |

#### Canonicalisation features (if you add a keypoint side-stream, ≤50k params) [H]

* Estimate **handedness per player per rally**: the wrist with the larger peak speed around contact, or a racket detection. It is constant within a match, so smooth it by majority vote.
* Mirror coordinates so the racket arm is always "right" and the player always faces +x, choosing the facing direction from table end. Feature set: racket-wrist x relative to the shoulder midpoint along the facing direction, elbow angle, **apparent shoulder width** (a proxy for torso rotation), wrist-keypoint confidence (low = occluded behind torso, which is informative), and BlazePose z sign.
* Fuse late (concatenate with the pooled RGB embedding) or as a FiLM gate on the spatial pool.

### 2.4 Caveats of horizontal-flip augmentation

Geometry check [H]: camera at −y, player at the left end facing +x → right hand points toward −y, i.e. **toward the camera**. Mirroring x gives a player at the right end facing −x whose near hand looks like a left hand, which is exactly a real LH at the right end, whose left hand also points toward −y. **So ADR-003 Decision 2 is correct, and flip preserves near-arm/far-arm status.** Caveats:

1. **Flip removes absolute-direction shortcuts.** That is good for generalisation, but it turns the task into "find the racket hand, then relate it to the torso". This is the hypothesis for why the gap is specific to wing.
2. **Flipping keypoints means swapping L/R indices** (COCO flip pairs). If you instead re-run the estimator on flipped frames, inversion errors change, so do one or the other consistently.
3. **Every side-dependent label or input must flip too**: `player_side`, handedness metadata, ball direction, and any table-end embedding.
4. **Use flip as consistency regularisation as well as augmentation.** Add KL(p(x) ∥ p(flip x)) and use **flip-TTA** at inference. Both are valid because wing is flip-invariant. TTA doubles compute (about 2×69 ms CPU).
5. **The real scene is not perfectly symmetric** (camera not exactly perpendicular, lighting, scoreboard). Mirrored samples are slightly off-distribution. That is usually harmless, but it is a reason not to flip at 100%.

---

## 3. Ablations to run next (ordered by information per GPU-hour)

| # | Ablation | Answers |
|---|---|---|
| 0 | Report wing **balanced accuracy, per-video accuracy, a clustered-bootstrap 95% CI** and McNemar's test (KD vs. no-KD) | Is +4.3 pp real? (Chance = 55.4%) |
| 1 | Split wing accuracy by **handedness × table end** for teacher vs. student | Is the gap concentrated in LH or far-arm cells? (Tests §2.2-2/3) |
| 2 | Student **without flip**, evaluated on the same splits | Does flip make the task harder for a GAP student? (§2.4-1) |
| 3 | Wing head GAP → 2×2 / attention pool (no new KD) | Head bottleneck vs. backbone bottleneck |
| 4 | + relation KD from VideoMAE block 8 (§1.2a) | M1/M4/M6 |
| 5 | Binary wing KD → joint 12-class KD (+DKD) | M2 |
| 6 | + VPD-style pose-feature loss (training only) | §2.3 |
| 7 | MobileViT-XXS/XS student with the same recipe | (c) Pareto point |
| 8 | RGB-diff 6-channel input | (b), expected to help Technique more than Wing |

**Housekeeping found while checking the data:** the train manifest contains one `player_side = "xright"` record, an upstream typo similar to `back_heavyn` in Entry 001.

---

## 4. Bibliography

**Distillation (general / cross-architecture)**
- Zhao, Cui, Song, Qiu, Liang. *Decoupled Knowledge Distillation.* CVPR 2022. [V]
- Hao et al. *One-for-All: Bridge the Gap Between Heterogeneous Architectures in Knowledge Distillation.* NeurIPS 2023. [V]
- Liu, Cao, Li, Hu, Ding, Li. *Cross-Architecture Knowledge Distillation.* ACCV 2022. [V]
- *ScaleKD: Strong Vision Transformers Could Be Excellent Teachers.* NeurIPS 2024. [V]
- Ren, Wei, Zhang, Hu. *TinyMIM: An Empirical Study of Distilling MIM Pre-trained Models.* CVPR 2023. [V]
- Beyer, Zhai, Royer, Markeeva, Anil, Kolesnikov. *Knowledge Distillation: A Good Teacher is Patient and Consistent.* CVPR 2022. [V]
- Wu et al. *TinyViT: Fast Pretraining Distillation for Small Vision Transformers.* ECCV 2022. [V]
- Yang et al. *Masked Generative Distillation.* ECCV 2022; *ViTKD.* arXiv 2022. [K]
- Touvron et al. *DeiT.* ICML 2021. [K] · Mirzadeh et al. *TAKD.* AAAI 2020. [K] · Stanton et al. *Does KD Really Work?* NeurIPS 2021. [K]
- *Foundational:* Romero et al. *FitNets* (ICLR 2015); Zagoruyko & Komodakis *Attention Transfer* (ICLR 2017); Cho & Hariharan (ICCV 2019).

**Video backbones / motion**
- Tong et al. *VideoMAE.* NeurIPS 2022. [K] · Bertasius et al. *TimeSformer.* ICML 2021. [K] · Lin et al. *TSM.* ICCV 2019 *(foundational)*.
- Wang, Tong, Ji, Wu. *TDN: Temporal Difference Networks for Efficient Action Recognition.* CVPR 2021. [V]
- Wang et al. *Masked Video Distillation.* CVPR 2023. [V]
- Xiao et al. *Learning from Temporal Gradient for Semi-supervised Action Recognition.* CVPR 2022 (arXiv:2111.13241). [V]
- Li et al. *TEA* (CVPR 2020); Zhang et al. *PAN* (ACM MM 2020); Kwon et al. *MotionSqueeze* (ECCV 2020); Crasto et al. *MARS* (CVPR 2019); Stroud et al. *D3D* (WACV 2020). [K]
- Mehta & Rastegari. *MobileViT.* ICLR 2022. [V]

**Racket-sport stroke recognition / pose**
- Martin, Benois-Pineau, Péteri, Morlier. *Three-Stream 3D/1D CNN for Fine-Grained Action Classification and Segmentation in Table Tennis.* ACM MMSports 2021. [V]
- Martin et al. TTStroke-21 / MediaEval Sport-task overviews 2019–2023 (CEUR-WS). [V, summary-level]
- Kulkarni & Shenoy. *Table Tennis Stroke Recognition Using Two-Dimensional Human Pose Estimation.* CVPRW 2021. [V]
- Voeikov, Falaleev, Baikulov. *TTNet* (OpenTTGames). CVPRW 2020. [K] · *Extended OpenTT Games Dataset.* arXiv:2512.19327. [V]
- Bian et al. *P2ANet.* ACM TOMM 2024. [V/K]
- Hong, Fisher, Gharbi, Fatahalian. *Video Pose Distillation for Few-Shot, Fine-Grained Sports Action Recognition.* ICCV 2021. [V]
- Ibh, Graßhof, Hansen, Madeleine. *TemPose.* CVPRW 2023. [V] · Chang. *BST: Badminton Stroke-type Transformer.* CVPRW 2025, arXiv:2502.21085. [V]
- Duan et al. *Revisiting Skeleton-based Action Recognition (PoseC3D).* CVPR 2022. [K]
- Ronchi & Perona. *Benchmarking and Error Diagnosis in Multi-Instance Pose Estimation.* ICCV 2017 *(foundational)*. [V]
- Bazarevsky et al. *BlazePose.* arXiv:2006.10204, 2020. [K] · Maji et al. *YOLO-Pose.* CVPRW 2022. [K]

> [!WARNING]
> [V] means checked against abstracts or indexed summaries, **not full PDFs**. Before using any number or claim in the paper, check it against the PDF, as you did for Xu & Zhu in Entry 003. This applies especially to the MediaEval participant results and to whether TTStroke-21 annotates handedness.
