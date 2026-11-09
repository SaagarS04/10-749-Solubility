"""Statistics for Stage 7: fold-bootstrap CIs, paired Wilcoxon, fold std."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from solu.analysis.metrics import is_valid


def per_fold_abs_errors(preds: pd.DataFrame) -> list[np.ndarray]:
    """One array of |error| (valid predictions only) per (seed, fold)."""
    out = []
    for _, g in preds.groupby(["seed", "fold"]):
        valid = is_valid(g["y_pred"])
        out.append(np.abs(g["y_pred"].to_numpy()[valid] - g["y_true"].to_numpy()[valid]))
    return out


def bootstrap_mae(folds: list[np.ndarray], draws: int = 2000, seed: int = 0) -> np.ndarray:
    """Resample folds with replacement and molecules within each resampled fold; statistic = mean of fold MAEs."""
    rng = np.random.default_rng(seed)
    k = len(folds)
    out = np.empty(draws)
    for b in range(draws):
        chosen = rng.integers(0, k, k)
        maes = [folds[i][rng.integers(0, len(folds[i]), len(folds[i]))].mean() for i in chosen]
        out[b] = np.mean(maes)
    return out


def ci95(samples: np.ndarray) -> list[float]:
    return [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))]


def delta_bootstrap(folds_scaffold, folds_random, draws=2000, seed=0) -> dict:
    """Delta = MAE(scaffold) - MAE(random) with independent fold bootstraps of the two splits."""
    a = bootstrap_mae(folds_scaffold, draws, seed)
    b = bootstrap_mae(folds_random, draws, seed + 1)
    delta = a - b
    return dict(delta=float(np.mean([f.mean() for f in folds_scaffold]) - np.mean([f.mean() for f in folds_random])),
                ci95=ci95(delta), scaffold_ci95=ci95(a), random_ci95=ci95(b))


def paired_wilcoxon(err_a: pd.Series, err_b: pd.Series) -> dict:
    """err_* indexed by inchikey (per-molecule absolute errors). One-sided: a < b."""
    joined = pd.concat([err_a.rename("a"), err_b.rename("b")], axis=1, join="inner").dropna()
    if len(joined) < 10:
        return dict(n=int(len(joined)), p_two_sided=np.nan, p_a_less_than_b=np.nan, mean_a=np.nan, mean_b=np.nan)
    diff = joined["a"] - joined["b"]
    two = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue if np.any(diff != 0) else 1.0
    less = stats.wilcoxon(diff, alternative="less", zero_method="wilcox").pvalue if np.any(diff != 0) else 1.0
    return dict(n=int(len(joined)), p_two_sided=float(two), p_a_less_than_b=float(less), mean_a=float(joined["a"].mean()),
                mean_b=float(joined["b"].mean()), median_diff=float(diff.median()))


def per_molecule_abs_error(preds: pd.DataFrame, seed: int | None = 0) -> pd.Series:
    """Absolute error per molecule for one CV repeat (default seed 0); invalid predictions -> NaN."""
    g = preds if seed is None else preds[preds["seed"] == seed]
    err = np.where(is_valid(g["y_pred"]), np.abs(g["y_pred"] - g["y_true"]), np.nan)
    return pd.Series(err, index=g["inchikey"].to_numpy(), name="abs_err")


def fold_std(values) -> float:
    values = np.asarray(values, dtype=float)
    return float(values.std(ddof=0)) if len(values) > 1 else 0.0
