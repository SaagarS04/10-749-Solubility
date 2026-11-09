"""Baseline 5: our PyG GNN from scratch (GINE), AGENT_PLAN Stage 3.5.

GINEConv layers with batch norm, ReLU and dropout; sum + mean pooling; 2-layer MLP head. Adam,
batch 64, <= 200 epochs, early stopping on inner-validation MAE (patience 20), best epoch restored.
Targets are standardised on the training fold. Hyperparameters (depth, width, dropout, lr) are chosen
from a <= 12-config grid by mean inner-validation MAE over the 5 folds of random repeat 0, then frozen
for every split (results/gnn_grid.csv, results/gnn_config.json).

    python src/solu/baselines/gnn.py [--version v22] [--splits random scaffold size] [--smoke]
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as tnn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, global_add_pool, global_mean_pool

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from solu.baselines import common  # noqa: E402
from solu.baselines.common import CONFIG, iter_folds, load_cohort, load_split, record_cost, version_tag, write_preds  # noqa: E402
from solu.baselines.graphs import N_ATOM_FEATURES, N_BOND_FEATURES, smiles_to_data  # noqa: E402

CFG = CONFIG["gnn"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class GINE(tnn.Module):
    def __init__(self, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.node_encoder = tnn.Linear(N_ATOM_FEATURES, hidden)
        self.edge_encoder = tnn.Linear(N_BOND_FEATURES, hidden)
        self.convs = tnn.ModuleList()
        self.norms = tnn.ModuleList()
        for _ in range(layers):
            mlp = tnn.Sequential(tnn.Linear(hidden, hidden), tnn.BatchNorm1d(hidden), tnn.ReLU(), tnn.Linear(hidden, hidden))
            self.convs.append(GINEConv(mlp, edge_dim=hidden))
            self.norms.append(tnn.BatchNorm1d(hidden))
        self.dropout = dropout
        self.head = tnn.Sequential(tnn.Linear(2 * hidden, 256), tnn.ReLU(), tnn.Dropout(dropout), tnn.Linear(256, 1))

    def forward(self, data):
        h = self.node_encoder(data.x)
        e = self.edge_encoder(data.edge_attr)
        for conv, norm in zip(self.convs, self.norms):
            h = F.relu(norm(conv(h, data.edge_index, e)))
            h = F.dropout(h, self.dropout, self.training)
        g = torch.cat([global_add_pool(h, data.batch), global_mean_pool(h, data.batch)], dim=1)
        return self.head(g).squeeze(-1)


def predict(model, loader, mean, std):
    model.eval()
    out = []
    with torch.no_grad():
        for batch in loader:
            out.append(model(batch.to(DEVICE)).cpu() * std + mean)
    return torch.cat(out).numpy()


def train_one(graphs, y, train, val, test, hp, seed, max_epochs, patience):
    torch.manual_seed(seed)
    np.random.seed(seed)
    mean, std = float(y[train].mean()), float(y[train].std())
    make = lambda idx, shuffle: DataLoader([graphs[i] for i in idx], batch_size=CFG["batch_size"], shuffle=shuffle)  # noqa: E731
    train_loader, val_loader, test_loader = make(train, True), make(val, False), make(test, False)
    model = GINE(hp["hidden"], hp["layers"], hp["dropout"]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"])
    best, best_state, bad, best_epoch = np.inf, None, 0, 0
    torch.cuda.reset_peak_memory_stats() if DEVICE.type == "cuda" else None
    for epoch in range(max_epochs):
        model.train()
        for batch in train_loader:
            batch = batch.to(DEVICE)
            opt.zero_grad()
            loss = F.mse_loss(model(batch), (batch.y - mean) / std)
            loss.backward()
            opt.step()
        val_mae = float(np.mean(np.abs(predict(model, val_loader, mean, std) - y[val])))
        if val_mae < best - 1e-6:
            best, bad, best_epoch = val_mae, 0, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    peak = torch.cuda.max_memory_allocated() / 1e9 if DEVICE.type == "cuda" else 0.0
    return predict(model, test_loader, mean, std), dict(val_mae=best, best_epoch=best_epoch, epochs_run=epoch + 1, peak_gpu_gb=round(peak, 2))


def grid():
    g = CFG["grid"]
    combos = list(itertools.product(g["layers"], g["hidden"], g["dropout"], g["lr"]))
    assert len(combos) <= 12
    return [dict(layers=a, hidden=b, dropout=c, lr=d) for a, b, c, d in combos]


def run(version=None, splits=None, smoke=False):
    version = common.resolve_version(version)
    tag = version_tag(version)
    cohort = load_cohort(version)
    y = cohort["logS"].to_numpy(dtype=np.float32)
    keys = cohort["inchikey"].to_numpy()
    graphs = [smiles_to_data(s, t) for s, t in zip(cohort["canonical_smiles"], y)]
    max_epochs, patience = (3, 2) if smoke else (CFG["max_epochs"], CFG["patience"])
    splits = splits or CONFIG["splits"]
    config_path = common.RESULTS / "gnn_config.json"
    # ---- hyperparameter selection on random repeat 0 (inner validation only) --------------------------------
    if config_path.exists() and not smoke:
        chosen = json.loads(config_path.read_text(encoding="utf-8"))["chosen"]
        print(f"[gnn] using frozen config {chosen}", flush=True)
    else:
        random_split = load_split("random", version)
        folds = list(iter_folds(random_split, cohort, [0]))
        if smoke:
            folds = folds[:1]
        rows, test_preds = [], {}
        started = time.monotonic()
        for hp in (grid()[:1] if smoke else grid()):
            for repeat, fold, train, val, test in folds:
                pred, info = train_one(graphs, y, train, val, test, hp, CFG["seed"], max_epochs, patience)
                rows.append(dict(**hp, repeat=repeat, fold=fold, **info))
                test_preds[json.dumps(hp, sort_keys=True), fold] = pred
                print(f"[gnn grid] {hp} fold {fold}: val MAE {info['val_mae']:.3f} (epoch {info['best_epoch']}, {info['epochs_run']} run, {info['peak_gpu_gb']} GB)", flush=True)
        table = pd.DataFrame(rows)
        table.to_csv(common.RESULTS / f"gnn_grid{'_smoke' if smoke else ''}.csv", index=False)
        means = table.groupby(["layers", "hidden", "dropout", "lr"])["val_mae"].mean().sort_values()
        chosen = dict(zip(["layers", "hidden", "dropout", "lr"], means.index[0]))
        chosen = {k: (int(v) if k in ("layers", "hidden") else float(v)) for k, v in chosen.items()}
        if not smoke:
            config_path.write_text(json.dumps(dict(chosen=chosen, grid_val_mae=means.reset_index().to_dict("records"),
                                                   selected_on="random split repeat 0, mean inner-validation MAE over 5 folds"), indent=2) + "\n", encoding="utf-8")
            record_cost("gnn_grid", "random", time.monotonic() - started, DEVICE.type, version=version, n_runs=len(rows))
        print(f"[gnn] chosen {chosen} (val MAE {means.iloc[0]:.3f})", flush=True)
        # the grid already produced test predictions for the chosen config on random repeat 0 -> reuse them
        if "random" in splits:
            for repeat, fold, train, val, test in folds:
                write_preds("gnn", "random", fold, repeat, keys[test], y[test], test_preds[json.dumps(chosen, sort_keys=True), fold], version=tag)
            splits = [s for s in splits if s != "random"]
    # ---- frozen config on the remaining splits ------------------------------------------------------------------
    for split_name in splits:
        split = load_split(split_name, version)
        folds = list(iter_folds(split, cohort, [0] if split_name == "random" else None))
        if smoke:
            folds = folds[:1]
        started = time.monotonic()
        infos = []
        for repeat, fold, train, val, test in folds:
            pred, info = train_one(graphs, y, train, val, test, chosen, CFG["seed"], max_epochs, patience)
            infos.append(info)
            write_preds("gnn", split_name, fold, repeat, keys[test], y[test], pred, version=tag)
            print(f"[gnn] {split_name} fold {fold}: val MAE {info['val_mae']:.3f}, test MAE {np.mean(np.abs(pred - y[test])):.3f} ({info['epochs_run']} epochs)", flush=True)
        record_cost("gnn", split_name, time.monotonic() - started, DEVICE.type, version=version, n_runs=len(folds),
                    peak_gpu_gb=max(i["peak_gpu_gb"] for i in infos))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default=None)
    parser.add_argument("--splits", nargs="+", default=None)
    parser.add_argument("--smoke", action="store_true", help="1 config, 1 fold, 3 epochs")
    args = parser.parse_args()
    run(args.version, args.splits, args.smoke)
