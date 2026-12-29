"""Signal canonicalization, |rFFT| interpolation, and per-domain StandardScaler fusion.

Tensor shape contract:
  - Raw signal windows -> canonical ``(N, C, L)`` with ``L = 512``
  - Spectral magnitude ``|rFFT(X)|`` -> linearly interpolated to ``(N, C, 512)``
  - Frozen backbone embeddings ``Z_time: (N, D_t)`` and ``Z_fft: (N, D_f)``
  - Dual-domain fused embeddings -> ``(N, D_t + D_f)`` standardized per domain
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import StandardScaler

from src.utils import assert_shape, check_finite


def to_canonical_ncl(
    X: np.ndarray,
    expected_channels: int,
    window_length: int = 512,
) -> np.ndarray:
    """Convert raw windows into canonical float32 ``(N, C, L)`` layout.

    Handles ``(N, L)`` (single-channel), ``(N, L, C)`` (CWRU package default),
    and ``(N, C, L)`` (PMSM TDMS default), enforcing exact schema shapes.
    """
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim == 2:
        if expected_channels != 1:
            raise ValueError(
                f"2D input {arr.shape} cannot satisfy expected_channels={expected_channels}"
            )
        arr = arr[:, np.newaxis, :]
    elif arr.ndim == 3:
        if arr.shape[1] == window_length and arr.shape[2] == expected_channels:
            arr = np.transpose(arr, (0, 2, 1))
    else:
        raise ValueError(f"Expected 2D or 3D window tensor, got shape {arr.shape}")

    assert_shape(arr, expected_ndim=3, axis_sizes={1: expected_channels, 2: window_length}, name="X_canonical")
    check_finite(arr, name="X_canonical")
    return np.ascontiguousarray(arr, dtype=np.float32)


def compute_interpolated_rfft(
    X_ncl: np.ndarray,
    target_length: int = 512,
) -> np.ndarray:
    """Compute single-sided |rFFT(X)| and linearly interpolate bins to target_length.

    For ``L = 512``, ``np.fft.rfft`` yields 257 magnitude bins per channel,
    which are linearly interpolated onto a uniform 512-point grid so frozen
    time-series foundation models can process frequency spectra directly.

    Parameters
    ----------
    X_ncl : np.ndarray, shape (N, C, L)
        Canonical time-domain windows.
    target_length : int, default=512
        Interpolated frequency-axis length.

    Returns
    -------
    np.ndarray, shape (N, C, target_length)
        Non-negative float32 interpolated magnitude spectra.
    """
    assert_shape(X_ncl, expected_ndim=3, name="X_ncl")
    n_samples, n_channels, _ = X_ncl.shape

    fft_mag = np.abs(np.fft.rfft(X_ncl, axis=-1))  # (N, C, L // 2 + 1)
    n_bins = fft_mag.shape[-1]
    x_old = np.linspace(0.0, 1.0, n_bins, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, target_length, dtype=np.float64)

    out = np.empty((n_samples, n_channels, target_length), dtype=np.float32)
    for i in range(n_samples):
        for c in range(n_channels):
            out[i, c] = np.interp(x_new, x_old, fft_mag[i, c]).astype(np.float32)

    assert_shape(out, expected_ndim=3, axis_sizes={0: n_samples, 1: n_channels, 2: target_length}, name="X_rfft")
    check_finite(out, name="X_rfft")
    return out


@dataclass
class DualDomainFusionScaler:
    """Concatenate Time + FFT embeddings and apply per-domain StandardScaler.

    Only fits lightweight domain scalers (zero backbone gradient updates).
    """

    use_time: bool = True
    use_fft: bool = True
    per_domain_standard_scaler: bool = True

    def fuse_embeddings(
        self,
        z_time: np.ndarray | None,
        z_fft: np.ndarray | None,
    ) -> np.ndarray:
        """Fuse enabled branches into a single 2D matrix ``(N, D_fused)``."""
        blocks: list[np.ndarray] = []
        if self.use_time:
            if z_time is None:
                raise ValueError("use_time=True but z_time is None.")
            assert_shape(z_time, expected_ndim=2, name="z_time")
            blocks.append(np.asarray(z_time, dtype=np.float64))
        if self.use_fft:
            if z_fft is None:
                raise ValueError("use_fft=True but z_fft is None.")
            assert_shape(z_fft, expected_ndim=2, name="z_fft")
            blocks.append(np.asarray(z_fft, dtype=np.float64))
        if not blocks:
            raise ValueError("At least one of use_time or use_fft must be True.")

        if len(blocks) == 2 and blocks[0].shape[0] != blocks[1].shape[0]:
            raise ValueError(
                f"Sample count mismatch: z_time={blocks[0].shape[0]}, z_fft={blocks[1].shape[0]}"
            )
        fused = np.hstack(blocks) if len(blocks) > 1 else blocks[0]
        check_finite(fused, name="Z_fused")
        return fused

    def fit_transform_domains(
        self,
        z_src_time: np.ndarray | None,
        z_src_fft: np.ndarray | None,
        z_tgt_time: np.ndarray | None,
        z_tgt_fft: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, StandardScaler, StandardScaler]:
        """Fuse and standardize source-load and target-load embeddings.

        Returns
        -------
        tuple
            ``(Xs_scaled, Xt_scaled, src_scaler, tgt_scaler)`` with identical
            feature dimension ``D_fused``.
        """
        Xs = self.fuse_embeddings(z_src_time, z_src_fft)
        Xt = self.fuse_embeddings(z_tgt_time, z_tgt_fft)

        if Xs.shape[1] != Xt.shape[1]:
            raise ValueError(
                f"Source/target feature dim mismatch: Xs={Xs.shape}, Xt={Xt.shape}"
            )

        src_scaler = StandardScaler()
        Xs_scaled = src_scaler.fit_transform(Xs)

        if self.per_domain_standard_scaler:
            tgt_scaler = StandardScaler()
            Xt_scaled = tgt_scaler.fit_transform(Xt)
        else:
            tgt_scaler = src_scaler
            Xt_scaled = src_scaler.transform(Xt)

        assert_shape(Xs_scaled, expected_ndim=2, axis_sizes={1: Xs.shape[1]}, name="Xs_scaled")
        assert_shape(Xt_scaled, expected_ndim=2, axis_sizes={1: Xt.shape[1]}, name="Xt_scaled")
        return Xs_scaled, Xt_scaled, src_scaler, tgt_scaler
