"""Strictly frozen Time-Series Foundation Model (TSFM) feature extractors.

Supported backbones (configured in configs/base.yaml):
  - ``paris-noah/MantisV2`` (return_transf_layer=2, output_token="combined")
  - ``AutonLab/MOMENT-1-small`` (task_name="embedding")

Tensor shape contract:
  - Input: canonical ``X_ncl`` of shape ``(N, C, L)`` with ``L = 512``
  - Per-channel frozen encoding: ``(N, 1, L) -> (N, D_ch)``
  - Dual-domain output: ``Z_time: (N, C * D_ch)`` and ``Z_fft: (N, C * D_ch)``
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from src.preprocessing.transforms import compute_interpolated_rfft
from src.utils import assert_shape, check_finite, resolve_device


def _freeze_torch_module(module: Any) -> int:
    """Freeze all parameters of a PyTorch module and switch to eval mode.

    Returns
    -------
    int
        Number of trainable parameters remaining (guaranteed 0).
    """
    if hasattr(module, "eval"):
        module.eval()
    if hasattr(module, "parameters"):
        for param in module.parameters():
            param.requires_grad = False
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        if trainable != 0:
            raise RuntimeError(f"Backbone must remain frozen; found {trainable} trainable parameters.")
        return trainable
    return 0


class FrozenTSFMBackbone(ABC):
    """Abstract base class for strictly frozen TSFM feature extractors."""

    def __init__(self, device: str | None = None) -> None:
        self.device = resolve_device(device)
        self._is_frozen = True

    @property
    def is_frozen(self) -> bool:
        """Return True iff the underlying foundation model has zero trainable weights."""
        return self._is_frozen

    @abstractmethod
    def encode_single_channel(self, X_1ch: np.ndarray) -> np.ndarray:
        """Encode ``(N, 1, L)`` windows into ``(N, D)`` float32 embeddings."""

    def extract_dual_domain(
        self,
        X_ncl: np.ndarray,
        use_time: bool = True,
        use_fft: bool = True,
        fft_target_length: int = 512,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Extract frozen channel-concatenated Time and/or |rFFT| embeddings.

        Parameters
        ----------
        X_ncl : np.ndarray, shape (N, C, L)
            Canonical signal windows.
        use_time : bool, default=True
            Extract embeddings from raw time-domain windows.
        use_fft : bool, default=True
            Extract embeddings from linearly interpolated ``|rFFT(X)|`` spectra.
        fft_target_length : int, default=512
            Target spectral grid length matching the foundation model input.

        Returns
        -------
        tuple[np.ndarray | None, np.ndarray | None]
            ``(Z_time, Z_fft)``, each of shape ``(N, C * D_ch)`` when enabled.
        """
        if not self._is_frozen:
            raise RuntimeError("Refusing extraction: TSFM backbone is not frozen.")

        assert_shape(X_ncl, expected_ndim=3, name="X_ncl_backbone_in")
        n_samples, n_channels, _ = X_ncl.shape

        z_time_blocks: list[np.ndarray] = []
        z_fft_blocks: list[np.ndarray] = []

        X_fft_all = (
            compute_interpolated_rfft(X_ncl, target_length=fft_target_length)
            if use_fft
            else None
        )

        for ch in range(n_channels):
            if use_time:
                x_ch = X_ncl[:, ch : ch + 1, :]
                assert_shape(x_ch, expected_ndim=3, axis_sizes={0: n_samples, 1: 1}, name=f"X_time_ch{ch}")
                z_ch = self.encode_single_channel(x_ch)
                assert_shape(z_ch, expected_ndim=2, axis_sizes={0: n_samples}, name=f"Z_time_ch{ch}")
                check_finite(z_ch, name=f"Z_time_ch{ch}")
                z_time_blocks.append(z_ch)

            if use_fft and X_fft_all is not None:
                xf_ch = X_fft_all[:, ch : ch + 1, :]
                assert_shape(
                    xf_ch,
                    expected_ndim=3,
                    axis_sizes={0: n_samples, 1: 1, 2: fft_target_length},
                    name=f"X_fft_ch{ch}",
                )
                zf_ch = self.encode_single_channel(xf_ch)
                assert_shape(zf_ch, expected_ndim=2, axis_sizes={0: n_samples}, name=f"Z_fft_ch{ch}")
                check_finite(zf_ch, name=f"Z_fft_ch{ch}")
                z_fft_blocks.append(zf_ch)

        z_time = np.hstack(z_time_blocks).astype(np.float32) if z_time_blocks else None
        z_fft = np.hstack(z_fft_blocks).astype(np.float32) if z_fft_blocks else None
        return z_time, z_fft


class MantisV2Backbone(FrozenTSFMBackbone):
    """Frozen paris-noah/MantisV2 backbone (layer 2, output_token='combined')."""

    def __init__(
        self,
        hf_id: str = "paris-noah/MantisV2",
        return_transf_layer: int = 2,
        output_token: str = "combined",
        device: str | None = None,
    ) -> None:
        super().__init__(device=device)
        from mantis.architecture import MantisV2
        from mantis.trainer import MantisV2Trainer

        self.network = MantisV2(
            device=self.device,
            return_transf_layer=return_transf_layer,
            output_token=output_token,
        ).from_pretrained(hf_id)
        _freeze_torch_module(self.network)
        self.trainer = MantisV2Trainer(device=self.device, network=self.network)

    def encode_single_channel(self, X_1ch: np.ndarray) -> np.ndarray:
        assert_shape(X_1ch, expected_ndim=3, axis_sizes={1: 1}, name="MantisV2_in")
        return np.asarray(self.trainer.transform(X_1ch), dtype=np.float32)


class MomentSmallBackbone(FrozenTSFMBackbone):
    """Frozen AutonLab/MOMENT-1-small backbone in embedding mode."""

    def __init__(
        self,
        hf_id: str = "AutonLab/MOMENT-1-small",
        task_name: str = "embedding",
        batch_size: int = 128,
        device: str | None = None,
    ) -> None:
        super().__init__(device=device)
        from momentfm import MOMENTPipeline

        self.batch_size = int(batch_size)
        self.model = MOMENTPipeline.from_pretrained(
            hf_id,
            model_kwargs={"task_name": task_name},
        )
        self.model.init()
        self.model.to(self.device)
        _freeze_torch_module(self.model)

    def encode_single_channel(self, X_1ch: np.ndarray) -> np.ndarray:
        import torch

        assert_shape(X_1ch, expected_ndim=3, axis_sizes={1: 1}, name="MOMENT_in")
        tensor_x = torch.tensor(X_1ch, dtype=torch.float32)
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for idx in range(0, len(tensor_x), self.batch_size):
                batch = tensor_x[idx : idx + self.batch_size].to(self.device)
                mask = torch.ones((batch.shape[0], batch.shape[2]), device=self.device)
                out = self.model(x_enc=batch, input_mask=mask)
                chunks.append(out.embeddings.detach().cpu().numpy())
        return np.vstack(chunks).astype(np.float32)


def build_frozen_backbone(
    backbone_cfg: dict[str, Any],
    device: str | None = None,
) -> FrozenTSFMBackbone:
    """Instantiate a strictly frozen TSFM backbone from configs/base.yaml."""
    if not bool(backbone_cfg.get("frozen", True)):
        raise ValueError("configs/base.yaml violates frozen-backbone rule (backbone.frozen must be true).")

    name = str(backbone_cfg["name"]).lower().strip()
    if name == "mantisv2":
        sub = backbone_cfg["mantisv2"]
        return MantisV2Backbone(
            hf_id=str(sub["hf_id"]),
            return_transf_layer=int(sub["return_transf_layer"]),
            output_token=str(sub["output_token"]),
            device=device,
        )
    if name in ("moment", "moment-1-small"):
        sub = backbone_cfg["moment"]
        return MomentSmallBackbone(
            hf_id=str(sub["hf_id"]),
            task_name=str(sub["task_name"]),
            batch_size=int(sub["batch_size"]),
            device=device,
        )
    raise ValueError(f"Unsupported backbone '{name}'. Expected 'mantisv2' or 'moment'.")
