# ADR-003: VideoMAE-to-Mobile Knowledge Distillation & WebGPU-Safe ONNX Architecture

* **Status:** Active (Stage 3 Execution)
* **Date:** 2026-12-15
* **Author:** Bruno Baptista Kreiner
* **Implementation:** `ml/src/tt_epv/vision/extract_stroke_clips.py`, `ml/src/tt_epv/vision/distill_videomae_to_mobile.py`

---

## 1. Context & Real-World Smartphone Constraints

In Stage 2, we proved empirically that single-camera 3D ball-depth reconstruction (`15–30 cm` MAE) overfits noise when fed raw millimeter coordinates, whereas **coarse tactical categories + player body balance + `3x3` placement** carry clean, generalizable signal. Furthermore, a real coach or player filming with a smartphone does **not** have a 4-GPU offline 3D SMPL/spin reconstruction server—they have **RGB video of the player**.

At the same time, deploying raw **`VideoMAE-Base`** (`MCG-NJU/videomae-base-finetuned-ssv2`, `86.2M` parameters, `~330 MB` FP32) directly inside a mobile/web browser is infeasible due to download size, RAM footprint, and WebGPU latency.

---

## 2. Three Key Engineering & Scientific Decisions

### Decision 1: Rally-Coalesced HTTP `206 Range` MP4 Slicing (`33.7 GB -> ~48 MB`)
* **Problem:** The 12 raw `OpenTTGames` `120fps` `.mp4` files total **`33,742.6 MB` (`32.95 GB`)**, of which `>95%` is dead time walking to pick up the ball between rallies.
* **Solution:** Using FFmpeg/OpenCV HTTP Range seeking (`cap.set(cv2.CAP_PROP_POS_FRAMES, min_f)`), we coalesce consecutive strokes within `<= 220` frames into a single forward HTTP stream and save each `16 x 224 x 224` (`375 ms`) player crop as a horizontal JPEG sprite strip (`224 x 3584`, `~32 KB`), shrinking the dataset footprint on `Z:\` by **`~700x` (`~48 MB` total)**.

### Decision 2: Horizontal-Flip Left-Hander Symmetry Augmentation
* **Problem:** `Extended OpenTTGames` notes that `test_3` and `test_7` include one left-handed player and `test_5` includes two left-handed players.
* **Geometric Invariance:** In a side-view camera facing the table, horizontally mirroring a right-handed player standing on the right end of the table produces the exact visual projection of a **left-handed player standing on the left end of the table**, while preserving `wing` (`forehand` vs. `backhand`) and `technique` (`serve, push, flick, loop, block, lob/smash`) identically. Random `50%` horizontal flipping during training provides free left-hander generalization without extra labels.

### Decision 3: `TSM-MobileNetV3-Small` Student (`~53x` Compression, Zero `Conv3d` Ops for WebGPU)
* **Problem:** Many compact video networks (`X3D`, `I3D`, `R(2+1)D`) rely on `Conv3d`, which suffers from incomplete shader coverage in **`onnxruntime-web` WebGPU** (forcing slow CPU-GPU fallback copies), while `MoViNet` stream buffers complicate static ONNX graph export.
* **Solution:** We inject **Temporal Shift Modules (`TSM`, Lin et al., ICCV 2019)** (`1/8` channels shifted $t-1$, `1/8` shifted $t+1$ via standard `Slice + Concat`) across a `MobileNetV3-Small` 2D backbone (`~1.6M` inference parameters, `~6.2 MB` FP32 ONNX), topped with **learned Temporal Attention Pooling** over the 16 frames.
* **Multi-Task Knowledge Distillation Objective:**
  $$\mathcal{L} = 0.45\,\mathcal{L}_{\text{CE}}^{\text{hard}} + 0.40\,T^2\,\text{KL}\!\left(\sigma(z_s / T) \,\|\, \sigma(z_t / T)\right) + 0.35\left(1 - \cos(\text{proj}(h_s), h_t)\right)$$
  where $T = 3.0$ transfers inter-stroke visual similarity (e.g. a fast topspin `flick` sharing wrist brushing kinematics with a `loop`) and `768-d` cosine feature alignment transfers `VideoMAE`'s self-supervised motion representation.

---

## 3. Honest Evaluation Protocol

All three models (**`VideoMAE-Base` Teacher**, **`TSM-MobileNetV3` Student without KD**, and **`TSM-MobileNetV3` Student with KD**) are evaluated strictly on the **7 unseen test match videos (`323` strokes)**—zero frames or players shared with the 5 training videos (`1,134` strokes)—reporting:
1. `6-Class Technique Accuracy & Macro-F1` (`serve`, `push/chop`, `flick`, `loop`, `block`, `lob/smash`),
2. `Wing Accuracy` (`Forehand` vs. `Backhand`),
3. `12-Class Joint Coaching Scorecard Accuracy` (`Wing x Technique`),
4. `Biomechanical Balance Accuracy` (`Balanced` vs. `Off-Balance Lean`),
5. `Model Size (MB)`, `ONNX Runtime Latency (ms)`, and `PyTorch-to-ONNX Max Absolute Error`.

---

## 4. Step 3c Ablation Update (2026-12-15)

* Tested `TSMMobileNetV3SpatialV2` (`3.95 MB` FP32 ONNX, `26.0 ms` CPU, `avg_pool2d(k=4, s=3)` for ONNX-safe `7x7 -> 2x2` spatial pooling + `TinyMIM` `49x49` Block-8 relation KD + Joint-12 `DKD` + ColorJitter/Grayscale).
* **Teacher V2** jumped to **`72.5%` Tech-6 / `60.1%` Macro-F1 / `63.2%` Joint-12 / `86.7%` Wing Bal-Acc** with near-identical RH (`86.1%`) vs. LH (`85.0%`) Wing accuracy.
* **Student V2** improved Joint-12 slightly (`41.5% -> 42.7%`) and cut CPU latency to **`26.0 ms`**, while Wing stayed at **`69.0%` (`67.9%` balanced)**—confirming that local `3x3` CNNs hit a structural side-view depth ceiling on 4 training videos (`test_2`: `44.8%` vs. VideoMAE `100.0%`). Both `tt_stroke_student_fp32.onnx` (`3.67 MB`, best Tech-6 `60.7%`) and `tt_stroke_student_v2_fp32.onnx` (`3.95 MB`, best Joint-12 `42.7%`, `26 ms`) are verified ONNX-ready for Stage 4 browser deployment.
