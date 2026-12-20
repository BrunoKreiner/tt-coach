# Stage 3.5 External Research Prompt: ViT-to-Mobile Cross-Architecture Distillation & Forehand/Backhand Disambiguation

> **Context:** Our `86.2M` `VideoMAE-Base` Teacher achieved `88.2%` Forehand/Backhand and `67.2%` 6-class Technique on 7 unseen match videos, while our `0.94M` (`3.67 MB` ONNX) `TSM-MobileNetV3` Student jumped `+13.3 pp` on Technique via KD (`47.4% -> 60.7%`) yet remained at `68.7%` on Forehand/Backhand. Use this prompt in Opus / Gemini Deep Research to cross-check why and which lightweight mechanism best closes the gap.

```text
Conduct a focused, primary-source literature review (2020–2026) on two specific vision ML problems for mobile racket-sport stroke recognition:

1. CROSS-ARCHITECTURE KNOWLEDGE DISTILLATION (VIDEO TRANSFORMER -> MOBILE CNN / HYBRID):
   - When distilling a spatiotemporal Vision Transformer teacher (VideoMAE / TimeSformer, operating on 3D patch tokens) into a <5M-parameter mobile student (e.g., TSM-MobileNetV3, MobileViT, TinyViT, ShuffleNet), why does distilling ONLY the final global-average-pooled embedding + logits lose spatial-relational accuracy?
   - Compare published remedies that stay <10 MB in ONNX (WebGPU/WASM safe, no Conv3d):
     (a) Spatial-grid / token-map feature alignment (preserving H'xW' spatial feature maps before temporal attention),
     (b) Frame-difference / RGB-difference motion input channels (e.g., Temporal Difference Networks - TDN, Wang et al. CVPR 2021),
     (c) Distilling into a tiny Hybrid/ViT student (MobileViT-XXS/XS or ViT-Tiny) instead of a pure depthwise-CNN.

2. FOREHAND VS. BACKHAND DISAMBIGUATION IN FINE-GRAINED TABLE TENNIS (TTStroke-21 / MediaEval / OpenTTGames):
   - In monocular side-view or oblique table tennis video (including mixed right-handed and left-handed players), what causes Forehand vs. Backhand confusion in CNNs?
   - How do lightweight two-stream or pose-guided methods (e.g., fusing lightweight 2D wrist/elbow/shoulder keypoints from MediaPipe/MoveNet/YOLO-pose with the visual crop, vs. horizontal-flip augmentation caveats when left- and right-handed players appear on both sides of the table) affect Forehand/Backhand accuracy?
```
