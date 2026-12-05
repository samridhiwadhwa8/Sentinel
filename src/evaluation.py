"""Load compact classifier evaluation data for the frontend dashboard."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


MODEL_EVALUATION_PATH = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "sentinel_faithfulness_roberta_lora"
    / "evaluation.json"
)


def load_evaluation_dashboard(path: Path = MODEL_EVALUATION_PATH) -> dict[str, Any]:
    with path.open(encoding="utf-8") as evaluation_file:
        report = json.load(evaluation_file)

    test_metrics = report["test"]
    matrix = test_metrics["confusion_matrix_labels_0_unfaithful_1_faithful"]
    if len(matrix) != 2 or any(len(row) != 2 for row in matrix):
        raise ValueError("Evaluation confusion matrix must be 2 by 2.")

    risk_coverage = test_metrics["risk_coverage"]
    coverage = risk_coverage["coverage"]
    risk = risk_coverage["unfaithful_risk"]
    if len(coverage) != len(risk) or not coverage:
        raise ValueError("Evaluation risk-coverage arrays must have matching data.")

    point_count = min(101, len(coverage))
    indices = sorted(
        {
            round(index * (len(coverage) - 1) / (point_count - 1))
            for index in range(point_count)
        }
    ) if point_count > 1 else [0]
    risk_coverage_points = []
    for index in indices:
        x = float(coverage[index])
        y = float(risk[index])
        if not math.isfinite(x) or not math.isfinite(y) or not 0 <= x <= 1 or not 0 <= y <= 1:
            raise ValueError("Risk-coverage values must be finite probabilities.")
        risk_coverage_points.append({"coverage": x, "unfaithful_risk": y})

    return {
        "model": report["model"],
        "dataset": report["dataset"],
        "sizes": report["sizes"],
        "threshold_selection": report["threshold_selection"],
        "unfaithful_probability_threshold": float(
            report["unfaithful_probability_threshold"]
        ),
        "faithfulness_accept_threshold": float(
            report["faithfulness_accept_threshold"]
        ),
        "test": {
            "accuracy": float(test_metrics["accuracy"]),
            "unfaithful_precision": float(test_metrics["unfaithful_precision"]),
            "unfaithful_recall": float(test_metrics["unfaithful_recall"]),
            "unfaithful_f1": float(test_metrics["unfaithful_f1"]),
            "macro_f1": float(test_metrics["macro_f1"]),
            "unfaithful_pr_auc": float(test_metrics["unfaithful_pr_auc"]),
            "unfaithful_roc_auc": float(test_metrics["unfaithful_roc_auc"]),
            "aurc": float(test_metrics["aurc"]),
            "confusion_matrix": matrix,
            "risk_coverage": risk_coverage_points,
        },
    }
