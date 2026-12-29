"""Lightweight Logistic Regression diagnostic classifier head."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score

from src.utils import assert_shape


@dataclass
class LinearFaultClassifier:
    """Thin wrapper around sklearn LogisticRegression with strict shape validation."""

    max_iter: int = 1000
    C: float = 1.0  # TODO(verify-against-paper): verify L2 inverse regularization C if tuned
    class_weight: str | None = None
    random_state: int = 42

    def __post_init__(self) -> None:
        self.model = LogisticRegression(
            max_iter=int(self.max_iter),
            C=float(self.C),
            class_weight=self.class_weight,
            random_state=int(self.random_state),
        )
        self._input_dim: int | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearFaultClassifier":
        """Fit linear head on aligned source-domain representations."""
        assert_shape(X, expected_ndim=2, name="X_clf_fit")
        assert_shape(y, expected_ndim=1, axis_sizes={0: X.shape[0]}, name="y_clf_fit")
        self._input_dim = X.shape[1]
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict fault class indices for target-domain representations."""
        if self._input_dim is None:
            raise RuntimeError("Classifier must be fitted before calling predict().")
        assert_shape(X, expected_ndim=2, axis_sizes={1: self._input_dim}, name="X_clf_pred")
        return np.asarray(self.model.predict(X), dtype=np.int64)

    def evaluate(
        self,
        X: np.ndarray,
        y_true: np.ndarray,
        target_names: list[str] | None = None,
    ) -> dict[str, Any]:
        """Compute accuracy (%), macro F1, weighted F1, and per-class report."""
        preds = self.predict(X)
        assert_shape(y_true, expected_ndim=1, axis_sizes={0: X.shape[0]}, name="y_clf_eval")
        acc = float(accuracy_score(y_true, preds) * 100.0)
        macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_true, preds, average="weighted", zero_division=0))
        report = classification_report(
            y_true,
            preds,
            target_names=target_names,
            output_dict=True,
            zero_division=0,
        )
        return {
            "accuracy_pct": round(acc, 2),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "classification_report": report,
        }
