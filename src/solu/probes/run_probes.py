"""Stage 5 - probes from every layer of every extracted representation to logS.

For each latents directory (``latents/{name}_{input}[_last]``):
  * ridge at every layer, every split, every fold (random: all 5 repeats). Features standardised on the
    training fold; alpha from logspace(-1, 5, 13) chosen on inner-validation MAE; refit on train + val.
  * MLP probe (PCA-256 -> 256 ReLU -> 1, dropout 0.1, Adam 1e-3, wd 1e-4, early stopping) layer sweep on the
    scaffold split, then the best layer on every split.
  * control task: ridge at the best layer with labels permuted within the training fold.
  * best layer per representation = lowest mean inner-validation MAE on the scaffold split
    (results/best_layers.json); per-molecule predictions are written for the best and last layers as
    ``probe_{name}_{input}[_last]_{best|last}`` and for the MLP as ``mlp_{name}_{input}_best``.

Rows go to results/probes_layerwise.csv (model, input, pool, layer, layer_frac, split, fold, seed, probe,
mae, rmse, r2, within10x, val_mae, alpha).

    python src/solu/probes/run_probes.py --latents qwen3-4b_smiles [--probe ridge|mlp|all]
    python src/solu/probes/run_probes.py --all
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
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from solu.analysis.metrics import compute_metrics, write_preds  # noqa: E402
from solu.baselines import common  # noqa: E402
from solu.baselines.common import iter_folds, load_cohort, load_split, record_cost, version_tag  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
CFG = yaml.safe_load((ROOT / "configs" / "probes.yaml").read_text(encoding="utf-8"))
LATENTS = ROOT / "latents"
RESULTS = ROOT / "results"
LAYERWISE = RESULTS / "probes_layerwise.csv"
BEST_LAYERS = RESULTS / "best_layers.json"
ALPHAS = np.logspace(*CFG["ridge"]["alphas_log10"])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------- ridge (SVD, all alphas at once)
def standardize(x_fit: torch.Tensor, *others):
    mean = x_fit.mean(0, keepdim=True)
    std = x_fit.std(0, keepdim=True)
    std = torch.where(std > 1e-6, std, torch.ones_like(std))
    return [(x - mean) / std for x in (x_fit, *others)]


def ridge_all_alphas(x_train: torch.Tensor, y_train: torch.Tensor, x_eval: torch.Tensor, alphas) -> torch.Tensor:
    """Predictions [n_eval, n_alphas] for every alpha from one SVD; unpenalised intercept via centring."""
    y_mean = y_train.mean()
    u, s, vh = torch.linalg.svd(x_train, full_matrices=False)
    uty = u.T @ (y_train - y_mean)                     # [r]
    alphas_t = torch.as_tensor(np.asarray(alphas), dtype=x_train.dtype, device=x_train.device)
    factors = s[:, None] / (s[:, None] ** 2 + alphas_t[None, :])  # [r, A]
    coef = vh.T @ (factors * uty[:, None])             # [d, A]
    return x_eval @ coef + y_mean


def ridge_fold(x: torch.Tensor, y: torch.Tensor, train, val, test):
    xt, xv = standardize(x[train], x[val])
    val_pred = ridge_all_alphas(xt, y[train], xv, ALPHAS)
    val_mae = (val_pred - y[val, None]).abs().mean(0)
    best = int(torch.argmin(val_mae))
    fit = np.concatenate([train, val])
    xf, xte = standardize(x[fit], x[test])
    test_pred = ridge_all_alphas(xf, y[fit], xte, ALPHAS[best:best + 1])[:, 0]
    return test_pred.cpu().numpy(), float(val_mae[best]), float(ALPHAS[best])


# ----------------------------------------------------------------------------- MLP probe
class MLP(torch.nn.Module):
    def __init__(self, d_in, hidden, dropout):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(d_in, hidden), torch.nn.ReLU(), torch.nn.Dropout(dropout), torch.nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def pca_fit(x_train: torch.Tensor, k: int):
    mean = x_train.mean(0, keepdim=True)
    _, _, vh = torch.linalg.svd(x_train - mean, full_matrices=False)
    comps = vh[:k].T  # [d, k]
    proj = (x_train - mean) @ comps
    scale = proj.std(0, keepdim=True).clamp(min=1e-6)
    return mean, comps, scale


def pca_apply(x, mean, comps, scale):
    return ((x - mean) @ comps) / scale


def mlp_fold(x: torch.Tensor, y: torch.Tensor, train, val, test, seed):
    m = CFG["mlp"]
    torch.manual_seed(seed)
    mean, comps, scale = pca_fit(x[train], m["pca_dims"])
    zt, zv, zte = (pca_apply(x[idx], mean, comps, scale) for idx in (train, val, test))
    y_mean, y_std = y[train].mean(), y[train].std()
    yt = (y[train] - y_mean) / y_std
    model = MLP(zt.shape[1], m["hidden"], m["dropout"]).to(x.device)
    opt = torch.optim.Adam(model.parameters(), lr=m["lr"], weight_decay=m["weight_decay"])
    best, best_state, bad = np.inf, None, 0
    n = len(train)
    for epoch in range(m["max_epochs"]):
        model.train()
        perm = torch.randperm(n, device=x.device)
        for i in range(0, n, m["batch_size"]):
            idx = perm[i:i + m["batch_size"]]
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(model(zt[idx]), yt[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_mae = float((model(zv) * y_std + y_mean - y[val]).abs().mean())
        if val_mae < best - 1e-6:
            best, bad = val_mae, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= m["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = (model(zte) * y_std + y_mean).cpu().numpy()
    return pred, best, epoch + 1


# ----------------------------------------------------------------------------- driver
def parse_name(latents_name: str):
    parts = latents_name.split("_")
    pool = "last" if parts[-1] == "last" else "mean"
    model, inp = parts[0], parts[1]
    return model, inp, pool


def load_layer(directory: Path, k: int) -> torch.Tensor:
    return torch.from_numpy(np.load(directory / f"layer_{k:02d}.npy").astype(np.float32)).to(DEVICE)


def fold_sets(cohort, split_name, version):
    split = load_split(split_name, version)
    repeats = CFG["random_repeats"] if split_name == "random" else None
    return list(iter_folds(split, cohort, repeats))


def upsert_rows(rows: list[dict], model, inp, pool, probes):
    new = pd.DataFrame(rows)
    if LAYERWISE.exists():
        old = pd.read_csv(LAYERWISE)
        drop = (old["model"] == model) & (old["input"] == inp) & (old["pool"] == pool) & old["probe"].isin(probes)
        new = pd.concat([old[~drop], new], ignore_index=True)
    new.to_csv(LAYERWISE, index=False)


def run(latents_name: str, probe: str = "all", version=None):
    directory = LATENTS / latents_name
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    model, inp, pool = parse_name(latents_name)
    cohort = load_cohort(version)
    assert meta["n"] == len(cohort) and meta["first_inchikey"] == cohort["inchikey"].iloc[0], "latents/cohort mismatch"
    y_np = cohort["logS"].to_numpy(dtype=np.float32)
    y = torch.from_numpy(y_np).to(DEVICE)
    keys = cohort["inchikey"].to_numpy()
    n_layers = meta["n_layers"]
    tag = version_tag(version)
    folds = {s: fold_sets(cohort, s, version) for s in CFG["splits"]}
    base = dict(model=model, input=inp, pool=pool, n_layers=n_layers)
    rows = []
    started = time.monotonic()
    # ---- ridge sweep -------------------------------------------------------------------------------------------
    if probe in ("ridge", "all"):
        for k in range(n_layers):
            x = load_layer(directory, k)
            for split_name, sets in folds.items():
                for repeat, fold, train, val, test in sets:
                    pred, val_mae, alpha = ridge_fold(x, y, train, val, test)
                    rows.append(dict(**base, layer=k, layer_frac=k / (n_layers - 1), split=split_name, fold=fold, seed=repeat, probe="ridge",
                                     **{m: v for m, v in compute_metrics(y_np[test], pred).items() if m in ("mae", "rmse", "r2", "within10x")},
                                     val_mae=val_mae, alpha=alpha))
            scaf = [r for r in rows if r["layer"] == k and r["split"] == "scaffold"]
            print(f"[{latents_name}] ridge layer {k:02d}: scaffold val MAE {np.mean([r['val_mae'] for r in scaf]):.3f} "
                  f"test MAE {np.mean([r['mae'] for r in scaf]):.3f} ({time.monotonic() - started:.0f}s)", flush=True)
            del x
        upsert_rows(rows, model, inp, pool, ["ridge"])
        record_cost(f"probe_ridge_{latents_name}", "all", time.monotonic() - started, DEVICE.type, n_layers=n_layers)
    table = pd.read_csv(LAYERWISE)
    mine = table[(table["model"] == model) & (table["input"] == inp) & (table["pool"] == pool) & (table["probe"] == "ridge")]
    sel = mine[mine["split"] == CFG["selection_split"]].groupby("layer")["val_mae"].mean()
    best_layer, last_layer = int(sel.idxmin()), n_layers - 1
    best_entry = dict(best_layer=best_layer, last_layer=last_layer, n_layers=n_layers, layer_frac=best_layer / (n_layers - 1),
                      selection=f"mean inner-validation MAE, {CFG['selection_split']} split, ridge", val_mae=float(sel.min()),
                      val_mae_last=float(sel.loc[last_layer]))
    best = json.loads(BEST_LAYERS.read_text(encoding="utf-8")) if BEST_LAYERS.exists() else {}
    best[latents_name] = best_entry
    BEST_LAYERS.write_text(json.dumps(best, indent=2) + "\n", encoding="utf-8")
    print(f"[{latents_name}] best layer {best_layer} (val MAE {sel.min():.3f}); last layer {last_layer} (val MAE {sel.loc[last_layer]:.3f})", flush=True)
    # ---- per-molecule predictions for best & last layers + control task ----------------------------------------
    if probe in ("ridge", "all"):
        rng = np.random.default_rng(CFG["control"]["permutation_seed"])
        control_rows = []
        for which, k in (("best", best_layer), ("last", last_layer)):
            x = load_layer(directory, k)
            for split_name, sets in folds.items():
                for repeat, fold, train, val, test in sets:
                    pred, _, _ = ridge_fold(x, y, train, val, test)
                    write_preds(f"probe_{latents_name}_{which}", split_name, fold, repeat, keys[test], y_np[test], pred, version=tag)
                    if which == "best":
                        fit = np.concatenate([train, val])
                        y_perm = y.clone()
                        y_perm[fit] = y[fit][torch.from_numpy(rng.permutation(len(fit))).to(DEVICE)]
                        pred_c, val_mae_c, alpha_c = ridge_fold(x, y_perm, train, val, test)
                        write_preds(f"control_{latents_name}", split_name, fold, repeat, keys[test], y_np[test], pred_c, version=tag)
                        control_rows.append(dict(**base, layer=k, layer_frac=k / (n_layers - 1), split=split_name, fold=fold, seed=repeat, probe="ridge_permuted",
                                                 **{m: v for m, v in compute_metrics(y_np[test], pred_c).items() if m in ("mae", "rmse", "r2", "within10x")},
                                                 val_mae=val_mae_c, alpha=alpha_c))
            del x
        upsert_rows(control_rows, model, inp, pool, ["ridge_permuted"])
    # ---- MLP probe -----------------------------------------------------------------------------------------------
    if probe in ("mlp", "all"):
        t0 = time.monotonic()
        mlp_rows = []
        sweep_split = CFG["mlp"]["layer_sweep_split"]
        for k in range(n_layers):
            x = load_layer(directory, k)
            for repeat, fold, train, val, test in folds[sweep_split]:
                pred, val_mae, epochs = mlp_fold(x, y, train, val, test, CFG["mlp"]["seed"])
                mlp_rows.append(dict(**base, layer=k, layer_frac=k / (n_layers - 1), split=sweep_split, fold=fold, seed=repeat, probe="mlp",
                                     **{m: v for m, v in compute_metrics(y_np[test], pred).items() if m in ("mae", "rmse", "r2", "within10x")},
                                     val_mae=val_mae, alpha=np.nan, epochs=epochs))
            del x
            print(f"[{latents_name}] mlp layer {k:02d}: scaffold val MAE {np.mean([r['val_mae'] for r in mlp_rows if r['layer'] == k]):.3f}", flush=True)
        x = load_layer(directory, best_layer)
        for split_name, sets in folds.items():
            for repeat, fold, train, val, test in sets:
                pred, val_mae, epochs = mlp_fold(x, y, train, val, test, CFG["mlp"]["seed"])
                write_preds(f"mlp_{latents_name}_best", split_name, fold, repeat, keys[test], y_np[test], pred, version=tag)
                if split_name != sweep_split:
                    mlp_rows.append(dict(**base, layer=best_layer, layer_frac=best_layer / (n_layers - 1), split=split_name, fold=fold, seed=repeat, probe="mlp",
                                         **{m: v for m, v in compute_metrics(y_np[test], pred).items() if m in ("mae", "rmse", "r2", "within10x")},
                                         val_mae=val_mae, alpha=np.nan, epochs=epochs))
        upsert_rows(mlp_rows, model, inp, pool, ["mlp"])
        record_cost(f"probe_mlp_{latents_name}", "all", time.monotonic() - t0, DEVICE.type, n_layers=n_layers)
    common.update_manifest("probes", {latents_name: dict(best=best_entry, seconds=round(time.monotonic() - started, 1), device=DEVICE.type)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latents", default=None, help="e.g. qwen3-4b_smiles")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--probe", default="all", choices=["ridge", "mlp", "all"])
    parser.add_argument("--version", default=None)
    args = parser.parse_args()
    names = sorted(p.name for p in LATENTS.iterdir() if (p / "meta.json").exists()) if args.all else [args.latents]
    for name in names:
        run(name, args.probe, args.version)
