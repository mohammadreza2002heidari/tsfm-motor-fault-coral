"""Schema-driven CWRU bearing vibration and 3-phase PMSM current dataset loaders."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split

from src.preprocessing.transforms import to_canonical_ncl
from src.utils import assert_shape


@dataclass(frozen=True)
class DomainSplit:
    """Validated canonical dataset split for a single operating condition/motor."""

    X_train: np.ndarray  # (N_train, C, 512)
    y_train: np.ndarray  # (N_train,)
    X_test: np.ndarray   # (N_test, C, 512)
    y_test: np.ndarray   # (N_test,)
    labels: list[str]


def load_cwru_domain(domain_key: str, cwru_schema: dict[str, Any]) -> DomainSplit:
    """Load one CWRU load condition strictly matching data/schema.json."""
    loads = cwru_schema["loads"]
    if domain_key not in loads:
        raise ValueError(f"Unknown CWRU load '{domain_key}'. Valid loads: {list(loads.keys())}")

    import cwru

    rpm = str(loads[domain_key])
    win_len = int(cwru_schema["window_length"])
    n_ch = int(cwru_schema["num_channels"])

    ds = cwru.CWRU(
        str(cwru_schema["subset"]),
        rpm,
        win_len,
        float(cwru_schema["train_split"]),
        seed=int(cwru_schema["split_seed"]),
        normal_condition=bool(cwru_schema["normal_condition"]),
    )

    X_tr = to_canonical_ncl(np.asarray(ds.X_train, dtype=np.float32), expected_channels=n_ch, window_length=win_len)
    X_te = to_canonical_ncl(np.asarray(ds.X_test, dtype=np.float32), expected_channels=n_ch, window_length=win_len)
    y_tr = np.asarray(ds.y_train, dtype=np.int64)
    y_te = np.asarray(ds.y_test, dtype=np.int64)

    assert_shape(y_tr, expected_ndim=1, axis_sizes={0: X_tr.shape[0]}, name="y_train_cwru")
    assert_shape(y_te, expected_ndim=1, axis_sizes={0: X_te.shape[0]}, name="y_test_cwru")

    return DomainSplit(X_train=X_tr, y_train=y_tr, X_test=X_te, y_test=y_te, labels=list(ds.labels))


def load_pmsm_domain(
    motor_key: str,
    pmsm_schema: dict[str, Any],
    test_size: float = 0.2,
    split_seed: int = 42,
) -> DomainSplit:
    """Load 3-phase PMSM TDMS stator current windows strictly matching data/schema.json."""
    motors = pmsm_schema["motors"]
    if motor_key not in motors:
        raise ValueError(f"Unknown PMSM motor '{motor_key}'. Valid motors: {list(motors.keys())}")

    from nptdms import TdmsFile

    motor_dir = Path(motors[motor_key])  # TODO(verify-against-paper): verify local TDMS directory path
    win_len = int(pmsm_schema["window_length"])
    n_ch = int(pmsm_schema["num_channels"])
    downsample = int(pmsm_schema["downsample_factor"])
    max_per_file = int(pmsm_schema["max_windows_per_file"])

    windows: list[np.ndarray] = []
    targets: list[int] = []

    for root, _, files in os.walk(motor_dir):
        for fname in sorted(files):
            if not fname.endswith(".tdms"):
                continue
            low = fname.lower()
            if "healthy" in low or "normal" in low:
                label = 0
            elif "turn" in low:
                label = 1
            elif "coil" in low:
                label = 2
            else:
                continue

            tdms = TdmsFile.read(os.path.join(root, fname))
            phases: list[np.ndarray] = []
            for group in tdms.groups():
                for ch in group.channels():
                    cname = ch.name.lower()
                    if "current" in cname or cname in {"iu", "iv", "iw", "u", "v", "w"}:
                        phases.append(np.asarray(ch[:][::downsample], dtype=np.float32))
            if len(phases) < n_ch:
                continue

            min_len = min(len(p) for p in phases[:n_ch])
            stacked = np.stack([p[:min_len] for p in phases[:n_ch]], axis=0)
            n_win = min(min_len // win_len, max_per_file)
            for w in range(n_win):
                windows.append(stacked[:, w * win_len : (w + 1) * win_len])
                targets.append(label)

    if not windows:
        raise FileNotFoundError(
            f"No valid 3-phase TDMS files found under '{motor_dir}'. "
            f"Download '{pmsm_schema['source_hf_repo']}' from Hugging Face."
        )

    X_all = to_canonical_ncl(np.asarray(windows, dtype=np.float32), expected_channels=n_ch, window_length=win_len)
    y_all = np.asarray(targets, dtype=np.int64)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_all, y_all, test_size=test_size, stratify=y_all, random_state=split_seed
    )
    return DomainSplit(
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        labels=list(pmsm_schema["classes"]),
    )


def load_dataset_domain(
    dataset_name: str,
    domain_key: str,
    schema: dict[str, Any],
    pmsm_test_size: float = 0.2,
    split_seed: int = 42,
) -> DomainSplit:
    """Dispatch domain loading strictly according to data/schema.json."""
    datasets_cfg = schema["datasets"]
    if dataset_name not in datasets_cfg:
        raise ValueError(f"Unknown dataset '{dataset_name}'. Valid: {list(datasets_cfg.keys())}")
    if dataset_name == "cwru":
        return load_cwru_domain(domain_key, datasets_cfg["cwru"])
    if dataset_name == "pmsm":
        return load_pmsm_domain(domain_key, datasets_cfg["pmsm"], test_size=pmsm_test_size, split_seed=split_seed)
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def align_target_labels(
    y_target: np.ndarray,
    source_labels: Sequence[str],
    target_labels: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Map target integer class labels into source class index order."""
    src_map = {lbl: idx for idx, lbl in enumerate(source_labels)}
    mapped = np.array([src_map.get(target_labels[int(y)], -1) for y in y_target], dtype=np.int64)
    valid_mask = mapped >= 0
    return mapped[valid_mask], valid_mask


def sample_few_shot_indices(
    y: np.ndarray,
    fraction: float,
    seed: int,
) -> np.ndarray:
    """Deterministically sample a stratified few-shot index subset."""
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"label_fraction must be in (0, 1], got {fraction}")
    if fraction == 1.0:
        return np.arange(len(y), dtype=np.int64)
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=fraction, random_state=seed)
    idx, _ = next(splitter.split(np.zeros((len(y), 1)), y))
    return idx.astype(np.int64)
