import pytest

from src.conformal import finite_sample_quantile, prediction_set


def test_finite_sample_quantile_uses_conservative_order_statistic():
    assert finite_sample_quantile([0.1, 0.2, 0.7], alpha=0.25) == 0.7


def test_finite_sample_quantile_returns_one_when_sample_is_too_small():
    assert finite_sample_quantile([0.1, 0.2], alpha=0.1) == 1.0


def test_prediction_set_includes_each_label_within_calibrated_quantile():
    result = prediction_set(
        [0.35, 0.8],
        {
            "alpha": 0.1,
            "quantile": 0.25,
            "calibration_size": 100,
        },
    )

    assert result == {
        "status": "calibrated",
        "prediction_set": ["FAITHFUL"],
        "alpha": 0.1,
        "calibration_size": 100,
    }


def test_prediction_set_is_explicitly_unavailable_without_calibration():
    assert prediction_set([0.2, 0.8], None)["status"] == "not_calibrated"
    assert prediction_set([0.2, 0.8], None)["prediction_set"] is None


@pytest.mark.parametrize("scores", [[], [-0.1], [float("nan")], [1.1]])
def test_finite_sample_quantile_rejects_invalid_scores(scores):
    with pytest.raises(ValueError):
        finite_sample_quantile(scores, alpha=0.1)
