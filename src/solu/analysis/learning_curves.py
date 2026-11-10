"""Stage 7.5 - learning curves on the scaffold split (H4).

Each training fold is subsampled to {1, 5, 10, 25, 50, 100} % with 3 subsample seeds (the inner validation
set stays fixed; 100 % is run once). Models: expanded-Nannoolal GC, ECFP ridge, our PyG GNN and Chemprop
(graph models at >= 5 % only), and best-layer ridge probes for Qwen3-4B-SMILES and MolFormer.
Writes results/learning_curves.csv (model, fraction, subsample_seed, fold, n_train, mae, rmse, r2, within10x).

    python src/solu/analysis/learning_curves.py [--models gc_expanded ecfp_ridge probe_qwen3-4b_smiles probe_molformer_smiles gnn chemprop]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from solu import pfdsim_bridge as bridge  # noqa: E402

bridge.ensure_utf8_mode()
from solu.analysis.metrics import compute_metrics  # noqa: E402
from solu.baselines import common  # noqa: E402
from solu.baselines.common import iter_folds, load_cohort, load_split, record_cost  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results"
OUT = RESULTS / "learning_curves.csv"
FRACTIONS = [0.01, 0.05, 0.10, 0.25, 0.50, 1.00]
SUBSAMPLE_SEEDS = [0, 1, 2]
GRAPH_MIN_FRACTION = 0.05
ALL_MODELS = ["gc_expanded", "ecfp_ridge", "probe_qwen3-4b_smiles", "probe_molformer_smiles", "gnn", "chemprop"]


def subsample(train: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    if fraction >= 1.0:
        return train
    rng = np.random.default_rng(1000 + seed)
    n = max(10, int(round(fraction * len(train))))
    return np.sort(rng.choice(train, n, replace=False))


def metric_row(model, fraction, seed, fold, train_idx, y_test, pred):
    m = compute_metrics(y_test, pred)
    return dict(model=model, fraction=fraction, subsample_seed=seed, fold=fold, n_train=len(train_idx), **{k: m[k] for k in ("mae", "rmse", "r2", "within10x", "n_valid", "n_invalid")})


def run(models, version=None, fresh=False):
    cohort = load_cohort(version)
    y = cohort["logS"].to_numpy(dtype=np.float32)
    split = load_split("scaffold", version)
    folds = list(iter_folds(split, cohort, None))
    existing = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame()
    if fresh and not existing.empty:
        existing = existing[~existing["model"].isin(models)]
    rows = [] if existing.empty else existing.to_dict("records")
    done = set() if existing.empty else {(r["model"], float(r["fraction"]), int(r["subsample_seed"]), int(r["fold"])) for r in rows}
    fold_ids = [fold for _, fold, *_ in folds]

    def job_done(model, fraction, seed):
        return all((model, float(fraction), int(seed), int(fold)) in done for fold in fold_ids)

    jobs = [(f, s) for f in FRACTIONS for s in (SUBSAMPLE_SEEDS if f < 1.0 else [0])]
    for model in models:
        started = time.monotonic()
        if model == "gc_expanded":
            from solu.baselines.gc_pfdsim import expanded_fold, expanded_rows, team

            bq, be, ef, bn = team()
            rows_gc = expanded_rows(cohort, common.resolve_version(version), ef)
            from solu.data.build_cohort import element_counts

            elements = np.array([element_counts(s) for s in cohort["canonical_smiles"]], dtype=float)
            heavy = elements[:, 1:].sum(axis=1)
            yd = y.astype(float)
            for fraction, seed in jobs:
                for repeat, fold, train, val, test in folds:
                    fit = subsample(np.sort(np.concatenate([train, val])), fraction, seed)
                    try:
                        pred, _, _ = expanded_fold(be, rows_gc, yd, heavy, fit, test, split["seed"] + fold)
                    except ValueError:  # no represented inner-validation molecules at tiny fractions
                        pred = np.full(len(test), np.nan)
                    rows.append(metric_row(model, fraction, seed, fold, fit, y[test], pred))
                print(f"[lc] {model} f={fraction} seed={seed}: MAE {np.nanmean([r['mae'] for r in rows if r['model'] == model and r['fraction'] == fraction and r['subsample_seed'] == seed]):.3f}", flush=True)
        elif model == "ecfp_ridge":
            from solu.baselines.fingerprints import fingerprints, ridge_select_and_predict

            x = fingerprints(cohort["canonical_smiles"].tolist())
            for fraction, seed in jobs:
                for repeat, fold, train, val, test in folds:
                    sub = subsample(train, fraction, seed)
                    pred, _ = ridge_select_and_predict(x, y, sub, val, test)
                    rows.append(metric_row(model, fraction, seed, fold, sub, y[test], pred))
                print(f"[lc] {model} f={fraction} seed={seed} done", flush=True)
        elif model.startswith("probe_"):
            from solu.probes.run_probes import DEVICE, load_layer, ridge_fold

            latents_name = model[len("probe_"):]
            best = json.loads((RESULTS / "best_layers.json").read_text(encoding="utf-8"))[latents_name]["best_layer"]
            x = load_layer(ROOT / "latents" / latents_name, best)
            yt = torch.from_numpy(y).to(DEVICE)
            for fraction, seed in jobs:
                for repeat, fold, train, val, test in folds:
                    sub = subsample(train, fraction, seed)
                    pred, _, _ = ridge_fold(x, yt, sub, val, test)
                    rows.append(metric_row(model, fraction, seed, fold, sub, y[test], pred))
                print(f"[lc] {model} (layer {best}) f={fraction} seed={seed} done", flush=True)
        elif model == "gnn":
            from solu.baselines.gnn import CFG as GCFG, smiles_to_data, train_one

            chosen = json.loads((RESULTS / "gnn_config.json").read_text(encoding="utf-8"))["chosen"]
            graphs = [smiles_to_data(s, t) for s, t in zip(cohort["canonical_smiles"], y)]
            for fraction, seed in jobs:
                if fraction < GRAPH_MIN_FRACTION or job_done(model, fraction, seed):
                    continue
                for repeat, fold, train, val, test in folds:
                    sub = subsample(train, fraction, seed)
                    pred, _ = train_one(graphs, y, sub, val, test, chosen, GCFG["seed"], GCFG["max_epochs"], GCFG["patience"])
                    rows.append(metric_row(model, fraction, seed, fold, sub, y[test], pred))
                print(f"[lc] {model} f={fraction} seed={seed} done ({time.monotonic() - started:.0f}s)", flush=True)
                pd.DataFrame(rows).to_csv(OUT, index=False)
        elif model == "chemprop":
            from solu.baselines.chemprop_runner import CFG as CCFG, train_one

            smiles = cohort["canonical_smiles"].tolist()
            for fraction, seed in jobs:
                if fraction < GRAPH_MIN_FRACTION or job_done(model, fraction, seed):
                    continue
                for repeat, fold, train, val, test in folds:
                    sub = subsample(train, fraction, seed)
                    pred, _ = train_one(smiles, y, sub, val, test, CCFG["seed"], CCFG["max_epochs"], CCFG["patience"])
                    rows.append(metric_row(model, fraction, seed, fold, sub, y[test], pred))
                print(f"[lc] {model} f={fraction} seed={seed} done ({time.monotonic() - started:.0f}s)", flush=True)
                pd.DataFrame(rows).to_csv(OUT, index=False)
        else:
            raise SystemExit(f"unknown model {model}")
        pd.DataFrame(rows).to_csv(OUT, index=False)
        record_cost(f"learning_curve_{model}", "scaffold", time.monotonic() - started, "cuda" if torch.cuda.is_available() else "cpu")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=ALL_MODELS)
    parser.add_argument("--version", default=None)
    parser.add_argument("--fresh", action="store_true", help="discard existing rows for the requested models instead of resuming")
    args = parser.parse_args()
    run(args.models, args.version, args.fresh)
