import json

import pytest

from src.evaluation import load_evaluation_dashboard


def test_load_evaluation_dashboard_returns_metrics_and_decimated_chart(tmp_path):
    report = {
        "model": "roberta-base",
        "dataset": "example",
        "sizes": {"train": 10, "validation": 2, "test": 4},
        "threshold_selection": "validation",
        "unfaithful_probability_threshold": 0.4,
        "faithfulness_accept_threshold": 0.6,
        "test": {
            "accuracy": 0.8,
            "unfaithful_precision": 0.7,
            "unfaithful_recall": 0.9,
            "unfaithful_f1": 0.8,
            "macro_f1": 0.75,
            "unfaithful_pr_auc": 0.85,
            "unfaithful_roc_auc": 0.88,
            "aurc": 0.2,
            "confusion_matrix_labels_0_unfaithful_1_faithful": [
                [2, 1],
                [0, 1],
            ],
            "risk_coverage": {
                "coverage": [0.25, 0.5, 0.75, 1.0],
                "unfaithful_risk": [0.0, 0.0, 1 / 3, 0.5],
            },
        },
    }
    report_path = tmp_path / "evaluation.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")

    dashboard = load_evaluation_dashboard(report_path)

    assert dashboard["test"]["accuracy"] == 0.8
    assert dashboard["test"]["confusion_matrix"] == [[2, 1], [0, 1]]
    assert dashboard["test"]["risk_coverage"][-1] == {
        "coverage": 1.0,
        "unfaithful_risk": 0.5,
    }


def test_load_evaluation_dashboard_rejects_mismatched_curve_data(tmp_path):
    report = {
        "model": "roberta-base",
        "dataset": "example",
        "sizes": {},
        "threshold_selection": "validation",
        "unfaithful_probability_threshold": 0.4,
        "faithfulness_accept_threshold": 0.6,
        "test": {
            "accuracy": 0.8,
            "unfaithful_precision": 0.7,
            "unfaithful_recall": 0.9,
            "unfaithful_f1": 0.8,
            "macro_f1": 0.75,
            "unfaithful_pr_auc": 0.85,
            "unfaithful_roc_auc": 0.88,
            "aurc": 0.2,
            "confusion_matrix_labels_0_unfaithful_1_faithful": [[2, 1], [0, 1]],
            "risk_coverage": {
                "coverage": [0.5, 1.0],
                "unfaithful_risk": [0.2],
            },
        },
    }
    report_path = tmp_path / "evaluation.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="matching data"):
        load_evaluation_dashboard(report_path)
