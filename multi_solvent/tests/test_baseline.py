import numpy as np
import torch

from baseline.model import FastSolvMLP
from baseline.prepare import create_split
from baseline.train import metric_dict, weighted_standardize


def test_solute_split_is_disjoint_and_complete():
    solutes = [f"molecule_{idx}" for idx in range(100)]
    split = create_split(solutes, seed=3511)
    assert set(split) == set(solutes)
    assert list(split.values()).count("train") == 80
    assert list(split.values()).count("validation") == 10
    assert list(split.values()).count("test") == 10


def test_model_output_shape():
    model = FastSolvMLP(descriptor_count=4, hidden_size=8, hidden_layers=2)
    output = model(torch.zeros(3, 4), torch.zeros(3, 4), torch.zeros(3, 1))
    assert output.shape == (3, 1)


def test_weighted_scaling_matches_expanded_rows():
    features = np.array([[1.0, np.nan], [3.0, 4.0]], dtype=float)
    indices = np.array([0, 0, 1])
    scaled, means, _ = weighted_standardize(features, indices)
    assert np.isclose(means[0], 5.0 / 3.0)
    assert np.isclose(means[1], 4.0)
    assert np.isfinite(scaled).all()


def test_constant_baseline_metrics_are_json_safe():
    metrics = metric_dict(np.array([0.0, 1.0, 2.0]), np.ones(3))
    assert metrics["pearson_r"] is None
    assert metrics["spearman_r"] is None

