"""MAE on GC-covered vs GC-uncovered molecules (team coverage flags from gc_pfdsim.py)."""
from __future__ import annotations

import pandas as pd

from solu.analysis.metrics import compute_metrics


def coverage_table(preds_by_model: dict[str, pd.DataFrame], coverage: pd.DataFrame, seed: int | None = 0) -> pd.DataFrame:
    flags = coverage.set_index("inchikey")
    rows = []
    for model, preds in preds_by_model.items():
        g = preds if seed is None else preds[preds["seed"] == seed]
        for column in ("gc_expanded_covered", "gc_native_covered"):
            covered = flags[column].reindex(g["inchikey"]).to_numpy(dtype=bool)
            for label, mask in (("covered", covered), ("uncovered", ~covered)):
                if mask.sum() == 0:
                    continue
                rows.append(dict(model=model, coverage_definition=column, subset=label,
                                 **compute_metrics(g["y_true"].to_numpy()[mask], g["y_pred"].to_numpy()[mask])))
    return pd.DataFrame(rows)
