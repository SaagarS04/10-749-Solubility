"""Metrics recomputed from per-molecule prediction files (AGENT_PLAN section 7.1).

Every model writes ``results/preds/{model}_{split}_fold{k}_seed{s}.csv`` with columns
``inchikey, y_true, y_pred`` (plus an optional ``status`` column). Predictions that are nonfinite or
outside [-30, 3] are invalid: they are excluded from error metrics and counted (team convention;
never clipped).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
PREDS = ROOT / "results" / "preds"
VALID_RANGE = (-30.0, 3.0)
FILE_RE = re.compile(r"^(?P<model>.+)_(?P<split>random|scaffold|size)_fold(?P<fold>\d+)_seed(?P<seed>\d+)\.csv$")


def is_valid(y_pred) -> np.ndarray:
    y_pred = np.asarray(y_pred, dtype=float)
    return np.isfinite(y_pred) & (y_pred >= VALID_RANGE[0]) & (y_pred <= VALID_RANGE[1])


def compute_metrics(y_true, y_pred) -> dict:
    """MAE, RMSE, predictive R^2, within 10x / 2x, bias, on valid predictions only."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    valid = is_valid(y_pred)
    n, n_valid = len(y_true), int(valid.sum())
    if n_valid == 0:
        return dict(n=n, n_valid=0, n_invalid=n, mae=np.nan, rmse=np.nan, r2=np.nan, within10x=np.nan, within2x=np.nan, bias=np.nan)
    err = y_pred[valid] - y_true[valid]
    var = float(np.var(y_true[valid]))
    return dict(n=n, n_valid=n_valid, n_invalid=n - n_valid, mae=float(np.mean(np.abs(err))),
                rmse=float(np.sqrt(np.mean(err ** 2))), r2=float(1 - np.mean(err ** 2) / var) if var > 0 else np.nan,
                within10x=float(np.mean(np.abs(err) <= 1.0)), within2x=float(np.mean(np.abs(err) <= np.log10(2))),
                bias=float(np.mean(err)))


def preds_dir(version: str | None = None) -> Path:
    return PREDS if version in (None, "main") else ROOT / "results" / f"preds_{version}"


def pred_path(model: str, split: str, fold: int, seed: int, version: str | None = None) -> Path:
    return preds_dir(version) / f"{model}_{split}_fold{fold}_seed{seed}.csv"


def write_preds(model: str, split: str, fold: int, seed: int, inchikey, y_true, y_pred, status=None, version=None) -> Path:
    path = pred_path(model, split, fold, seed, version)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(dict(inchikey=np.asarray(inchikey), y_true=np.asarray(y_true, dtype=float), y_pred=np.asarray(y_pred, dtype=float)))
    if status is not None:
        frame["status"] = np.asarray(status)
    frame.to_csv(path, index=False)
    return path


def list_preds(model: str | None = None, split: str | None = None, version: str | None = None) -> pd.DataFrame:
    rows = []
    for path in sorted(preds_dir(version).glob("*.csv")):
        match = FILE_RE.match(path.name)
        if not match:
            continue
        info = match.groupdict()
        if (model and info["model"] != model) or (split and info["split"] != split):
            continue
        rows.append(dict(model=info["model"], split=info["split"], fold=int(info["fold"]), seed=int(info["seed"]), path=path))
    return pd.DataFrame(rows)


def load_preds(model: str, split: str, version: str | None = None) -> pd.DataFrame:
    files = list_preds(model, split, version)
    frames = []
    for row in files.itertuples():
        frame = pd.read_csv(row.path)
        frame["fold"], frame["seed"] = row.fold, row.seed
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["inchikey", "y_true", "y_pred", "fold", "seed"])


def per_fold_metrics(model: str, split: str, version: str | None = None) -> pd.DataFrame:
    preds = load_preds(model, split, version)
    rows = []
    for (seed, fold), group in preds.groupby(["seed", "fold"]):
        rows.append(dict(model=model, split=split, seed=seed, fold=fold, **compute_metrics(group["y_true"], group["y_pred"])))
    return pd.DataFrame(rows)


def summarize(model: str, split: str, version: str | None = None) -> dict:
    """Mean and std over folds (fold std = std of per-fold MAE across all seeds x folds)."""
    table = per_fold_metrics(model, split, version)
    if table.empty:
        return {}
    out = dict(model=model, split=split, n_folds=int(len(table)), n=int(table["n"].sum()), n_invalid=int(table["n_invalid"].sum()))
    for metric in ("mae", "rmse", "r2", "within10x", "within2x", "bias"):
        out[f"{metric}_mean"] = float(table[metric].mean())
        out[f"{metric}_std"] = float(table[metric].std(ddof=0)) if len(table) > 1 else 0.0
    return out
