"""Split-conformal classification helpers for the faithfulness model."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


CLASS_LABELS = ("UNFAITHFUL", "FAITHFUL")


def load_calibration(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None

    with path.open(encoding="utf-8") as calibration_file:
        calibration = json.load(calibration_file)

    alpha = float(calibration["alpha"])
    quantile = float(calibration["quantile"])
    calibration_size = int(calibration["calibration_size"])
    labels = tuple(calibration["class_labels"])
    if not 0 < alpha < 1:
        raise ValueError("Conformal alpha must be between 0 and 1.")
    if not 0 <= quantile <= 1:
        raise ValueError("Conformal quantile must be between 0 and 1.")
    if calibration_size < 1:
        raise ValueError("Conformal calibration_size must be positive.")
    if labels != CLASS_LABELS:
        raise ValueError(f"Conformal class_labels must be {CLASS_LABELS}.")
    if calibration.get("method") != "split_conformal_classification":
        raise ValueError("Unsupported conformal calibration method.")

    return calibration


def finite_sample_quantile(scores: Sequence[float], alpha: float) -> float:
    """Return the split-conformal order statistic for nonconformity scores."""
    if not 0 < alpha < 1:
        raise ValueError("Alpha must be between 0 and 1.")
    if len(scores) == 0:
        raise ValueError("At least one calibration score is required.")
    if any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores):
        raise ValueError("Calibration scores must be finite values between 0 and 1.")

    ordered_scores = sorted(float(score) for score in scores)
    rank = math.ceil((len(ordered_scores) + 1) * (1 - alpha))
    if rank > len(ordered_scores):
        return 1.0
    return ordered_scores[rank - 1]


def prediction_set(
    probabilities: Sequence[float],
    calibration: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if calibration is None:
        return {
            "status": "not_calibrated",
            "prediction_set": None,
            "alpha": None,
            "calibration_size": None,
        }
    if len(probabilities) != len(CLASS_LABELS):
        raise ValueError("Expected probabilities for UNFAITHFUL and FAITHFUL.")
    if any(
        not math.isfinite(probability) or not 0 <= probability <= 1
        for probability in probabilities
    ):
        raise ValueError("Class probabilities must be finite values between 0 and 1.")

    quantile = float(calibration["quantile"])
    included = [
        label
        for label, probability in zip(CLASS_LABELS, probabilities)
        if 1 - probability <= quantile
    ]
    return {
        "status": "calibrated",
        "prediction_set": included,
        "alpha": float(calibration["alpha"]),
        "calibration_size": int(calibration["calibration_size"]),
    }
