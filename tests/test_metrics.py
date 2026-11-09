"""Metric functions on known toy inputs (AGENT_PLAN section 9)."""
import numpy as np

from solu.analysis.metrics import compute_metrics, is_valid


def test_perfect_predictions():
    m = compute_metrics([0.0, -1.0, -2.0], [0.0, -1.0, -2.0])
    assert m["mae"] == 0 and m["rmse"] == 0 and m["r2"] == 1 and m["within10x"] == 1 and m["bias"] == 0
    assert m["n"] == 3 and m["n_valid"] == 3 and m["n_invalid"] == 0


def test_known_errors():
    m = compute_metrics([0.0, 0.0, 0.0, 0.0], [1.0, -1.0, 2.0, 0.0])
    assert np.isclose(m["mae"], 1.0)
    assert np.isclose(m["rmse"], np.sqrt(6 / 4))
    assert np.isclose(m["bias"], 0.5)
    assert np.isclose(m["within10x"], 0.75)  # |error| <= 1 counts as within 10x


def test_within10x_is_abs_error_at_most_one():
    m = compute_metrics([0.0, 0.0], [1.0, 1.0000001])
    assert np.isclose(m["within10x"], 0.5)
    assert np.isclose(m["within2x"], 0.0)


def test_invalid_predictions_excluded_not_clipped():
    assert is_valid([-30.0, 3.0, -31.0, 3.1, np.nan, np.inf]).tolist() == [True, True, False, False, False, False]
    m = compute_metrics([0.0, 0.0, 0.0], [0.5, np.nan, 10.0])
    assert m["n_valid"] == 1 and m["n_invalid"] == 2
    assert np.isclose(m["mae"], 0.5)


def test_r2_definition_is_predictive():
    y = np.array([-1.0, 0.0, 1.0, 2.0])
    m = compute_metrics(y, np.full(4, y.mean()))
    assert np.isclose(m["r2"], 0.0)
    assert compute_metrics(y, y - 10)["r2"] < 0  # (y + 10 would be > 3 and therefore invalid, not scored)
