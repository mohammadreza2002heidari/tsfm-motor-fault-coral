"""Unit-checkable tensor shape, determinism, frozen-backbone, and CORAL tests."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from src.models.backbones import FrozenTSFMBackbone
from src.models.classifier import LinearFaultClassifier
from src.models.coral import CoralAligner, coral_align, coral_covariance_distance
from src.preprocessing.datasets import align_target_labels, sample_few_shot_indices
from src.preprocessing.transforms import (
    DualDomainFusionScaler,
    compute_interpolated_rfft,
    to_canonical_ncl,
)
from src.utils import load_data_schema, load_yaml_config, set_deterministic_seed


class _DeterministicMockFrozenBackbone(FrozenTSFMBackbone):
    """Lightweight offline stand-in verifying FrozenTSFMBackbone shape contracts."""

    def __init__(self, out_dim: int = 32) -> None:
        super().__init__(device="cpu")
        rng = np.random.default_rng(123)
        self.proj = rng.standard_normal((512, out_dim)).astype(np.float32) / np.sqrt(512.0)

    def encode_single_channel(self, X_1ch: np.ndarray) -> np.ndarray:
        return (X_1ch[:, 0, :] @ self.proj).astype(np.float32)


class TestMotorFDPipelineShapes(unittest.TestCase):
    def test_config_and_schema_alignment(self) -> None:
        cfg = load_yaml_config(Path("configs/base.yaml"))
        schema = load_data_schema(cfg["schema_path"])
        self.assertTrue(cfg["backbone"]["frozen"])
        self.assertEqual(cfg["preprocessing"]["window_length"], 512)
        self.assertEqual(cfg["alignment"]["method"], "coral")
        self.assertEqual(cfg["alignment"]["reg"], 1.0)
        self.assertEqual(schema["datasets"]["cwru"]["num_classes"], 14)
        self.assertEqual(schema["datasets"]["pmsm"]["num_channels"], 3)

    def test_canonical_and_rfft_shapes_cwru_and_pmsm(self) -> None:
        set_deterministic_seed(42)
        raw_cwru = np.random.randn(20, 512, 1).astype(np.float32)
        x_cwru = to_canonical_ncl(raw_cwru, expected_channels=1, window_length=512)
        self.assertEqual(x_cwru.shape, (20, 1, 512))

        f_cwru = compute_interpolated_rfft(x_cwru, target_length=512)
        self.assertEqual(f_cwru.shape, (20, 1, 512))
        self.assertTrue(np.all(f_cwru >= 0.0))

        raw_pmsm = np.random.randn(12, 3, 512).astype(np.float32)
        x_pmsm = to_canonical_ncl(raw_pmsm, expected_channels=3, window_length=512)
        f_pmsm = compute_interpolated_rfft(x_pmsm, target_length=512)
        self.assertEqual(f_pmsm.shape, (12, 3, 512))

    def test_frozen_backbone_dual_domain_and_coral_alignment(self) -> None:
        set_deterministic_seed(42)
        backbone = _DeterministicMockFrozenBackbone(out_dim=16)
        self.assertTrue(backbone.is_frozen)

        # Synthetic 3-channel source and shifted target domains
        X_src = np.random.randn(42, 3, 512).astype(np.float32)
        X_tgt = (np.random.randn(60, 3, 512) * 3.0 + 1.5).astype(np.float32)
        y_src = np.repeat(np.arange(3), 14)
        y_tgt = np.repeat(np.arange(3), 20)

        zt_s, zf_s = backbone.extract_dual_domain(X_src, use_time=True, use_fft=True, fft_target_length=512)
        zt_t, zf_t = backbone.extract_dual_domain(X_tgt, use_time=True, use_fft=True, fft_target_length=512)
        self.assertIsNotNone(zt_s)
        self.assertIsNotNone(zf_s)
        self.assertEqual(zt_s.shape, (42, 48))
        self.assertEqual(zf_s.shape, (42, 48))

        fusion = DualDomainFusionScaler(use_time=True, use_fft=True, per_domain_standard_scaler=True)
        Xs_sc, Xt_sc, _, _ = fusion.fit_transform_domains(zt_s, zf_s, zt_t, zf_t)
        self.assertEqual(Xs_sc.shape, (42, 96))
        self.assertEqual(Xt_sc.shape, (60, 96))

        # Verify explicit CORAL reduces covariance discrepancy
        rng = np.random.default_rng(42)
        A = rng.standard_normal((16, 16)) * 2.5
        B = rng.standard_normal((16, 16)) * 0.4
        S = rng.standard_normal((200, 16)) @ A
        T = rng.standard_normal((200, 16)) @ B
        d_before = coral_covariance_distance(S, T)
        S_al = coral_align(S, T, reg=1e-3)
        d_after = coral_covariance_distance(S_al, T)
        self.assertLess(d_after, d_before * 0.05)

        coral = CoralAligner(enabled=True, reg=1.0)
        Xs_al = coral.fit_transform(Xs_sc, Xt_sc)
        self.assertEqual(Xs_al.shape, (42, 96))

        clf = LinearFaultClassifier(max_iter=1000, random_state=42).fit(Xs_al, y_src)
        res = clf.evaluate(Xt_sc, y_tgt, target_names=["Healthy", "ITSC", "Inter-coil"])
        self.assertIn("accuracy_pct", res)
        self.assertGreaterEqual(res["accuracy_pct"], 0.0)
        self.assertLessEqual(res["accuracy_pct"], 100.0)

    def test_few_shot_sampling_and_label_alignment(self) -> None:
        y = np.repeat(np.arange(14), 20)
        idx1 = sample_few_shot_indices(y, fraction=0.05, seed=42)
        idx2 = sample_few_shot_indices(y, fraction=0.05, seed=42)
        self.assertTrue(np.array_equal(idx1, idx2))
        self.assertEqual(len(idx1), 14)

        mapped, mask = align_target_labels(
            np.array([0, 1, 2]),
            source_labels=["A", "B"],
            target_labels=["B", "A", "C"],
        )
        self.assertTrue(np.array_equal(mask, np.array([True, True, False])))
        self.assertTrue(np.array_equal(mapped, np.array([1, 0])))


if __name__ == "__main__":
    unittest.main()
