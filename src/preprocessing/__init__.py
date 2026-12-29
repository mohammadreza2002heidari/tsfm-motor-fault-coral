"""Preprocessing modules: schema-driven dataset loading and dual-domain transforms."""

from src.preprocessing.datasets import (
    align_target_labels,
    load_dataset_domain,
    sample_few_shot_indices,
)
from src.preprocessing.transforms import (
    DualDomainFusionScaler,
    compute_interpolated_rfft,
    to_canonical_ncl,
)

__all__ = [
    "align_target_labels",
    "load_dataset_domain",
    "sample_few_shot_indices",
    "DualDomainFusionScaler",
    "compute_interpolated_rfft",
    "to_canonical_ncl",
]
