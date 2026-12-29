"""Explicit Unsupervised Correlation Alignment (CORAL) between source and target loads.

Implements second-order covariance whitening and re-coloring:
    C_s = cov(X_source) + reg * I
    C_t = cov(X_target) + reg * I
    X_source_aligned = X_source @ C_s^{-1/2} @ C_t^{1/2}

Tensor shape contract:
  - ``X_source``: ``(N_src, D)`` standardized source-load features
  - ``X_target``: ``(N_tgt, D)`` standardized unlabeled target-load features
  - Output ``X_source_aligned``: ``(N_src, D)`` aligned in target covariance space
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.utils import assert_shape, check_finite


def _symmetric_matrix_power(
    matrix: np.ndarray,
    power: float,
    min_eigval: float = 1e-6,
) -> np.ndarray:
    """Compute a real symmetric matrix power via eigendecomposition."""
    sym = 0.5 * (matrix + matrix.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    clamped = np.maximum(eigvals, min_eigval)
    return (eigvecs * np.power(clamped, power)) @ eigvecs.T


def coral_covariance_distance(X_source: np.ndarray, X_target: np.ndarray) -> float:
    """Compute normalized squared Frobenius distance between domain covariances.

    Metric: ``||C_s - C_t||_F^2 / (4 * D^2)`` (classic CORAL discrepancy metric).
    """
    assert_shape(X_source, expected_ndim=2, name="X_source")
    assert_shape(X_target, expected_ndim=2, axis_sizes={1: X_source.shape[1]}, name="X_target")
    dim = X_source.shape[1]
    cov_s = np.cov(X_source, rowvar=False)
    cov_t = np.cov(X_target, rowvar=False)
    diff = cov_s - cov_t
    return float(np.sum(diff * diff) / (4.0 * dim * dim))


def coral_align(
    X_source: np.ndarray,
    X_target: np.ndarray,
    reg: float = 1.0,
    min_eigval: float = 1e-6,
) -> np.ndarray:
    """Align source-load representations to unlabeled target-load covariance.

    Parameters
    ----------
    X_source : np.ndarray, shape (N_src, D)
        Standardized source-load feature matrix.
    X_target : np.ndarray, shape (N_tgt, D)
        Standardized unlabeled target-load feature matrix.
    reg : float, default=1.0
        Isotropic ridge regularization added to source and target covariances.
    min_eigval : float, default=1e-6
        Eigenvalue floor preventing instability under low-shot source counts.

    Returns
    -------
    np.ndarray, shape (N_src, D)
        CORAL-aligned source features.
    """
    if reg < 0.0:
        raise ValueError(f"CORAL reg must be >= 0, got {reg}")

    Xs = np.asarray(X_source, dtype=np.float64)
    Xt = np.asarray(X_target, dtype=np.float64)

    assert_shape(Xs, expected_ndim=2, name="Xs_coral_in")
    assert_shape(Xt, expected_ndim=2, axis_sizes={1: Xs.shape[1]}, name="Xt_coral_in")
    if Xs.shape[0] < 2 or Xt.shape[0] < 2:
        raise ValueError("CORAL requires at least 2 samples in both source and target domains.")

    dim = Xs.shape[1]
    eye = np.eye(dim, dtype=np.float64)

    cov_s = np.cov(Xs, rowvar=False) + reg * eye
    cov_t = np.cov(Xt, rowvar=False) + reg * eye

    cov_s_inv_sqrt = _symmetric_matrix_power(cov_s, -0.5, min_eigval=min_eigval)
    cov_t_sqrt = _symmetric_matrix_power(cov_t, 0.5, min_eigval=min_eigval)

    aligned = Xs @ cov_s_inv_sqrt @ cov_t_sqrt
    assert_shape(aligned, expected_ndim=2, axis_sizes={0: Xs.shape[0], 1: dim}, name="Xs_coral_out")
    check_finite(aligned, name="Xs_coral_out")
    return aligned


@dataclass
class CoralAligner:
    """Stateful wrapper applying explicit CORAL alignment and tracking covariance shift."""

    enabled: bool = True
    reg: float = 1.0
    min_eigval: float = 1e-6
    distance_before_: float | None = None
    distance_after_: float | None = None

    def fit_transform(self, X_source: np.ndarray, X_target: np.ndarray) -> np.ndarray:
        """Align source-load features to target-load covariance and log discrepancy."""
        self.distance_before_ = coral_covariance_distance(X_source, X_target)
        if not self.enabled:
            self.distance_after_ = self.distance_before_
            return np.asarray(X_source, dtype=np.float64)

        aligned = coral_align(X_source, X_target, reg=self.reg, min_eigval=self.min_eigval)
        self.distance_after_ = coral_covariance_distance(aligned, X_target)
        return aligned
