"""Unit tests verifying TSM-MobileNetV3 WebGPU operator safety (zero Conv3d) and tensor shapes."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
import torch

ML_SRC = Path(__file__).resolve().parents[1] / "src"
if str(ML_SRC) not in sys.path:
    sys.path.insert(0, str(ML_SRC))

from tt_epv.vision.distill_videomae_to_mobile import TSMMobileNetV3Student, temporal_shift_2d
from tt_epv.vision.step3c_spatial_dkd_ablation import (
    TSMMobileNetV3SpatialV2,
    decoupled_kd_loss,
    spatial_token_relation_loss,
)
from tt_epv.vision.step3d_mobilevit_distill import MobileViTStrokeStudent
from tt_epv.vision.step3g_three_stream_sota import (
    COCO_LR_SWAP,
    TemPoseTTTransformer,
    build_pose_sequence_features,
    compute_unsupervised_match_handedness,
)
from tt_epv.vision.step3h_dual_crop_sota import (
    build_pose_v2_features,
    compute_clip_square_roi,
)


class TestStep3VisionONNX(unittest.TestCase):
    def test_temporal_shift_preserves_shape_and_shifts_channels(self) -> None:
        # B=1, T=4, C=8, H=2, W=2 -> fold = 1 channel shifted left, 1 shifted right
        x = torch.arange(1 * 4 * 8 * 2 * 2, dtype=torch.float32).reshape(4, 8, 2, 2)
        y = temporal_shift_2d(x, n_segment=4, fold_div=8)
        self.assertEqual(y.shape, x.shape)
        # At t=0, left-shifted channel 0 should equal original t=1 channel 0
        self.assertTrue(torch.allclose(y[0, 0], x[1, 0]))
        # At t=1, right-shifted channel 1 should equal original t=0 channel 1
        self.assertTrue(torch.allclose(y[1, 1], x[0, 1]))

    def test_student_exports_clean_onnx_without_conv3d(self) -> None:
        model = TSMMobileNetV3Student(n_segment=16, pretrained=False).eval()
        dummy = torch.randn(1, 16, 3, 224, 224)
        with torch.no_grad():
            lt, lw, lb = model(dummy)
        self.assertEqual(lt.shape, (1, 6))
        self.assertEqual(lw.shape, (1, 2))
        self.assertEqual(lb.shape, (1, 2))

        with tempfile.TemporaryDirectory() as tmpdir:
            onnx_path = Path(tmpdir) / "test_student.onnx"
            torch.onnx.export(
                model,
                dummy,
                str(onnx_path),
                opset_version=17,
                input_names=["pixel_values"],
                output_names=["logits_technique", "logits_wing", "logits_balance"],
                dynamo=False,
            )
            graph = onnx.load(str(onnx_path)).graph
            op_types = {node.op_type for node in graph.node}
            for node in graph.node:
                if node.op_type == "Conv":
                    # Verify every Conv kernel is strictly 2D or 1D (never 3D, which stalls WebGPU!)
                    for attr in node.attribute:
                        if attr.name == "kernel_shape":
                            self.assertLessEqual(len(attr.ints), 2, "Found 3D Conv incompatible with WebGPU!")
            self.assertIn("Conv", op_types)

    def test_spatial_v2_exports_clean_onnx_without_conv3d(self) -> None:
        model = TSMMobileNetV3SpatialV2(n_segment=16, pretrained=False).eval()
        dummy = torch.randn(1, 16, 3, 224, 224)
        with torch.no_grad():
            lj, lb = model(dummy)
            lj_tr, lb_tr, proj_g, f_7x7 = model.forward_train_kd(dummy)
        self.assertEqual(lj.shape, (1, 12))
        self.assertEqual(lb.shape, (1, 2))
        self.assertEqual(lj_tr.shape, (1, 12))
        self.assertEqual(lb_tr.shape, (1, 2))
        self.assertEqual(proj_g.shape, (1, 768))
        self.assertEqual(f_7x7.shape, (1, 49, 576))

        with tempfile.TemporaryDirectory() as tmpdir:
            onnx_path = Path(tmpdir) / "test_spatial_v2.onnx"
            torch.onnx.export(
                model,
                dummy,
                str(onnx_path),
                opset_version=17,
                input_names=["pixel_values"],
                output_names=["logits_joint12", "logits_balance"],
                dynamo=False,
            )
            graph = onnx.load(str(onnx_path)).graph
            op_types = {node.op_type for node in graph.node}
            for node in graph.node:
                if node.op_type == "Conv":
                    for attr in node.attribute:
                        if attr.name == "kernel_shape":
                            self.assertLessEqual(len(attr.ints), 2, "Found 3D Conv incompatible with WebGPU!")
            self.assertIn("Conv", op_types)

    def test_dkd_and_spatial_relation_losses_are_finite_and_differentiable(self) -> None:
        s_logits = torch.randn(4, 12, requires_grad=True)
        t_logits = torch.randn(4, 12)
        targets = torch.tensor([0, 3, 7, 11], dtype=torch.long)
        loss_dkd = decoupled_kd_loss(s_logits, t_logits, targets)
        self.assertTrue(torch.isfinite(loss_dkd))
        self.assertGreaterEqual(float(loss_dkd.detach()), 0.0)
        loss_dkd.backward()
        self.assertIsNotNone(s_logits.grad)

        s_tok = torch.randn(4, 49, 576, requires_grad=True)
        t_tok = torch.randn(4, 49, 768)
        loss_rel = spatial_token_relation_loss(s_tok, t_tok)
        self.assertTrue(torch.isfinite(loss_rel))
        self.assertGreaterEqual(float(loss_rel.detach()), 0.0)
        loss_rel.backward()
        self.assertIsNotNone(s_tok.grad)

    def test_mobilevit_exports_clean_onnx_without_conv3d(self) -> None:
        model = MobileViTStrokeStudent(pretrained=False).eval()
        dummy = torch.randn(1, 16, 3, 224, 224)
        with torch.no_grad():
            lj, lb = model(dummy)
            lj_tr, lb_tr, proj_g, f_7x7 = model.forward_train_kd(dummy)
        self.assertEqual(lj.shape, (1, 12))
        self.assertEqual(lb.shape, (1, 2))
        self.assertEqual(lj_tr.shape, (1, 12))
        self.assertEqual(lb_tr.shape, (1, 2))
        self.assertEqual(proj_g.shape, (1, 768))
        self.assertEqual(f_7x7.shape, (1, 49, 384))

        with tempfile.TemporaryDirectory() as tmpdir:
            onnx_path = Path(tmpdir) / "test_mobilevit.onnx"
            torch.onnx.export(
                model,
                dummy,
                str(onnx_path),
                opset_version=17,
                input_names=["pixel_values_01"],
                output_names=["logits_joint12", "logits_balance"],
                dynamo=False,
            )
            graph = onnx.load(str(onnx_path)).graph
            op_types = {node.op_type for node in graph.node}
            for node in graph.node:
                if node.op_type == "Conv":
                    for attr in node.attribute:
                        if attr.name == "kernel_shape":
                            self.assertLessEqual(len(attr.ints), 2, "Found 3D Conv incompatible with WebGPU!")
            self.assertIn("Conv", op_types)

    def test_tempose_pose_features_mirror_invariance_and_model_shapes(self) -> None:
        rng = np.random.default_rng(7)
        kp = np.zeros((16, 17, 3), dtype=np.float32)
        kp[:, :, 0] = rng.uniform(60.0, 160.0, size=(16, 17))
        kp[:, :, 1] = rng.uniform(40.0, 190.0, size=(16, 17))
        kp[:, :, 2] = 0.9
        ball = np.zeros(14, dtype=np.float32)
        ball[0] = 1.0
        ball[8] = -0.3

        f_orig = build_pose_sequence_features(kp, "left", +0.5, ball, mirror_lr=False)
        f_mirr = build_pose_sequence_features(kp, "left", +0.5, ball, mirror_lr=True)
        self.assertEqual(f_orig.shape, (16, 92))
        self.assertEqual(f_mirr.shape, (16, 92))
        self.assertTrue(np.isfinite(f_orig).all() and np.isfinite(f_mirr).all())

        # Exact COCO L/R mirror check: mirrored x_fwd for joint j equals original x_fwd for COCO_LR_SWAP[j]
        orig_coords = f_orig[:, :51].reshape(16, 17, 3)
        mirr_coords = f_mirr[:, :51].reshape(16, 17, 3)
        np.testing.assert_allclose(mirr_coords, orig_coords[:, COCO_LR_SWAP, :], atol=1e-5)
        # Mirroring negates dominant-hand context scalar (index 87) while keeping ball scalars identical
        self.assertAlmostEqual(float(f_mirr[0, 87]), -float(f_orig[0, 87]), places=5)
        np.testing.assert_allclose(f_mirr[:, 88:], f_orig[:, 88:], atol=1e-5)

        model = TemPoseTTTransformer(in_dim=92, d_model=128).eval()
        with torch.no_grad():
            lj, lw, lb = model(torch.from_numpy(f_orig).unsqueeze(0))
        self.assertEqual(lj.shape, (1, 12))
        self.assertEqual(lw.shape, (1, 2))
        self.assertEqual(lb.shape, (1, 2))

    def test_unsupervised_match_handedness_sign(self) -> None:
        # Synthetic match: player 0 swings right wrist (joint 10), player 1 swings left wrist (joint 9)
        kpts = np.zeros((2, 16, 17, 3), dtype=np.float32)
        kpts[:, :, :, 2] = 0.9
        kpts[0, 4:13, 10, 0] = np.linspace(0.0, 80.0, 9)
        kpts[1, 4:13, 9, 0] = np.linspace(0.0, 80.0, 9)
        manifest = [
            {"video_id": "v_rh", "player_side": "left"},
            {"video_id": "v_lh", "player_side": "right"},
        ]
        dom = compute_unsupervised_match_handedness(manifest, kpts)
        self.assertGreater(dom[("v_rh", "left")], 0.5)
        self.assertLess(dom[("v_lh", "right")], -0.5)

    def test_step3h_player_zoom_roi_and_pose_v2_canonical_features(self) -> None:
        # COCO xywh boxes around player near right edge: ensure clamped valid square ROI
        boxes = np.tile(np.array([150.0, 40.0, 50.0, 120.0], dtype=np.float32), (16, 1))
        x1, y1, x2, y2 = compute_clip_square_roi(boxes, img_size=224, margin=0.12)
        self.assertGreaterEqual(x1, 0)
        self.assertGreaterEqual(y1, 0)
        self.assertLessEqual(x2, 224)
        self.assertLessEqual(y2, 224)
        self.assertGreaterEqual(x2 - x1, 64)
        self.assertGreaterEqual(y2 - y1, 64)

        rng = np.random.default_rng(11)
        kp = np.zeros((16, 17, 3), dtype=np.float32)
        kp[:, :, 0] = rng.uniform(60.0, 160.0, size=(16, 17))
        kp[:, :, 1] = rng.uniform(40.0, 190.0, size=(16, 17))
        kp[:, :, 2] = 0.9
        ball = np.zeros(14, dtype=np.float32)
        f_orig = build_pose_v2_features(kp, "left", +0.5, ball, mirror_lr=False)
        f_mirr = build_pose_v2_features(kp, "left", +0.5, ball, mirror_lr=True)
        self.assertEqual(f_orig.shape, (16, 100))
        self.assertEqual(f_mirr.shape, (16, 100))
        # Soft canonical dominant-hand channels (92..100) are exact mirror-invariant!
        np.testing.assert_allclose(f_orig[:, 92:], f_mirr[:, 92:], atol=1e-5)


if __name__ == "__main__":
    unittest.main()
