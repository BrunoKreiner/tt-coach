# Stage 2.5 & Stage 3 External Research Prompt: Spatiotemporal Pose+Trajectory Transformers & ONNX WebGPU

> **How to use:** Optional independent cross-check prompt for Opus / Gemini Deep Research before we train a PyTorch Spatiotemporal Transformer (21-joint 3D pose + 3D ball/spin) and export to `onnxruntime-web` (WebGPU/WASM).

```text
Conduct an evidence-based technical review (2020–2026) on two connected questions for racket-sport tactical modeling and browser edge deployment:

1. FINE-TUNING & PRETRAINING TRANSFORMERS FOR RACKET-SPORT RALLY OUTCOME / EPV:
   - Compare (a) Vision-Language / Video Transformers on raw RGB (CLIP, X-CLIP, VideoMAE) vs. (b) Spatiotemporal Skeleton + Ball-Trajectory Transformers (e.g., MotionBERT, PoseFormerV2, RallyTemPose CVPRW 2024, ShuttleScorer KDD 2023) for predicting stroke quality and rally outcome (Brier Score / AUC).
   - Why does ShuttleScorer achieve Brier ~0.13–0.16 on ShuttleSet (full-rally sequence vs. causal prefix evaluation), and how much predictive signal comes from full-body kinematics (wrist velocity, torso lean, opponent recovery posture at contact) vs. hip-only court coordinates?
   - For ~2,000–5,000 labeled 3D rallies (plus >50,000 unlabeled 3D pose+ball clips in TT4D), how effective is self-supervised Masked Trajectory/Pose Pretraining (MAE/BERT-style) followed by supervised EPV fine-tuning?

2. ONNX RUNTIME WEB (WebGPU vs. WASM) DEPLOYMENT CONSTRAINTS (2025–2026):
   - For deploying a 0.5M–3M parameter PyTorch Spatiotemporal Transformer (and/or GBDT baseline) in the browser via `onnxruntime-web`:
     * Which ONNX opsets, attention formulations, and precision formats (FP32 vs. FP16 vs. dynamic INT8) work reliably on WebGPU across Chrome/Safari/mobile without CPU-GPU fallback thrashing?
     * What static shape / padding strategies avoid WebGPU shader recompilation latency?
```
