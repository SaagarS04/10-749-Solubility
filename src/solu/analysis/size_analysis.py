"""MAE per heavy-atom bin (scaffold split) for the main models."""
from __future__ import annotations

import numpy as np
import pandas as pd

from solu.analysis.metrics import compute_metrics

BINS = [(0, 10, "<=10"), (11, 17, "11-17"), (18, 25, "18-25"), (26, 35, "26-35"), (36, 10**6, ">35")]


def size_table(preds_by_model: dict[str, pd.DataFrame], cohort: pd.DataFrame, seed: int | None = 0) -> pd.DataFrame:
    heavy = cohort.set_index("inchikey")["heavy_atoms"]
    rows = []
    for model, preds in preds_by_model.items():
        g = preds if seed is None else preds[preds["seed"] == seed]
        h = heavy.reindex(g["inchikey"]).to_numpy()
        for lo, hi, label in BINS:
            mask = (h >= lo) & (h <= hi)
            if mask.sum() == 0:
                continue
            m = compute_metrics(g["y_true"].to_numpy()[mask], g["y_pred"].to_numpy()[mask])
            rows.append(dict(model=model, bin=label, lo=lo, hi=hi if hi < 10**6 else np.nan, **m))
    return pd.DataFrame(rows)
