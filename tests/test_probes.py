"""The SVD ridge used by the probes must match scikit-learn's closed form."""
import numpy as np
import torch
from sklearn.linear_model import Ridge

from solu.probes.run_probes import pca_apply, pca_fit, ridge_all_alphas, standardize


def test_ridge_all_alphas_matches_sklearn():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 30)).astype(np.float64)
    y = x @ rng.normal(size=30) + rng.normal(scale=0.1, size=200)
    x_eval = rng.normal(size=(50, 30))
    xt, xe = standardize(torch.tensor(x), torch.tensor(x_eval))
    preds = ridge_all_alphas(xt, torch.tensor(y), xe, [0.1, 1.0, 100.0]).numpy()
    for j, alpha in enumerate([0.1, 1.0, 100.0]):
        ref = Ridge(alpha=alpha).fit(xt.numpy(), y).predict(xe.numpy())
        assert np.allclose(preds[:, j], ref, atol=1e-6)


def test_pca_reduces_and_is_fit_on_train_only():
    rng = np.random.default_rng(1)
    x = torch.tensor(rng.normal(size=(100, 20)).astype(np.float32))
    mean, comps, scale = pca_fit(x[:80], 5)
    z = pca_apply(x[80:], mean, comps, scale)
    assert z.shape == (20, 5)
    assert torch.allclose(pca_apply(x[:80], mean, comps, scale).std(0), torch.ones(5), atol=1e-3)
