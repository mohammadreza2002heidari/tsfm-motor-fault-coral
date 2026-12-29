"""Model modules: frozen TSFM backbones, explicit CORAL alignment, and linear head."""

from src.models.backbones import (
    FrozenTSFMBackbone,
    MantisV2Backbone,
    MomentSmallBackbone,
    build_frozen_backbone,
)
from src.models.classifier import LinearFaultClassifier
from src.models.coral import CoralAligner, coral_align, coral_covariance_distance

__all__ = [
    "FrozenTSFMBackbone",
    "MantisV2Backbone",
    "MomentSmallBackbone",
    "build_frozen_backbone",
    "CoralAligner",
    "coral_align",
    "coral_covariance_distance",
    "LinearFaultClassifier",
]
