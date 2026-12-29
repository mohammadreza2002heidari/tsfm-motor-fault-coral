"""Deterministic seeding, YAML/JSON schema loading, and tensor shape assertions."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


def set_deterministic_seed(seed: int, deterministic_torch: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch (if installed) for reproducible runs.

    Parameters
    ----------
    seed : int
        Master random seed.
    deterministic_torch : bool, default=True
        Enables cuDNN deterministic algorithms when CUDA is available.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML experiment configuration."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_data_schema(schema_path: str | Path) -> dict[str, Any]:
    """Load authoritative dataset schema JSON."""
    path = Path(schema_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset schema file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def assert_shape(
    array: np.ndarray,
    expected_ndim: int,
    axis_sizes: dict[int, int] | None = None,
    name: str = "tensor",
) -> None:
    """Validate array rank and specific axis lengths at module boundaries.

    Parameters
    ----------
    array : np.ndarray
        Array to validate.
    expected_ndim : int
        Expected number of dimensions.
    axis_sizes : dict[int, int] | None
        Mapping of axis index -> required size (e.g., ``{1: 1, 2: 512}``).
    name : str
        Human-readable tensor name for error messages.
    """
    if array.ndim != expected_ndim:
        raise ValueError(
            f"{name}: expected {expected_ndim}D array, got {array.ndim}D with shape {array.shape}"
        )
    if axis_sizes:
        for axis, expected in axis_sizes.items():
            actual = array.shape[axis]
            if actual != expected:
                raise ValueError(
                    f"{name}: axis {axis} expected size {expected}, got {actual} (shape {array.shape})"
                )


def resolve_device(requested: str | None = None) -> str:
    """Resolve compute device string ('cuda' or 'cpu')."""
    if requested:
        return requested
    if torch is not None and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def check_finite(array: np.ndarray, name: str = "tensor") -> None:
    """Raise ValueError if an array contains NaN or Inf values."""
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values (NaN or Inf).")


def validate_seeds(seeds: Sequence[int]) -> list[int]:
    """Ensure seeds is a non-empty list of integers."""
    result = [int(s) for s in seeds]
    if not result:
        raise ValueError("At least one random seed must be provided.")
    return result
