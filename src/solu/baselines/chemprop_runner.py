"""Baseline 6: Chemprop v2 D-MPNN regression, default architecture (bond message passing, d_h = 300,
depth 3, mean aggregation, 1-layer FFN of 300), max 100 epochs, early stopping on inner-validation loss
(patience 20), ensemble of 1, seed 0. Driven through the chemprop Python API.

    python src/solu/baselines/chemprop_runner.py [--version v22] [--splits ...] [--smoke]
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from solu.baselines import common  # noqa: E402
from solu.baselines.common import CONFIG, iter_folds, load_cohort, load_split, record_cost, version_tag, write_preds  # noqa: E402

CFG = CONFIG["chemprop"]
warnings.filterwarnings("ignore", category=UserWarning)
torch.set_float32_matmul_precision("high")


def train_one(smiles, y, train, val, test, seed, max_epochs, patience):
    from chemprop import data, featurizers, models, nn
    from lightning import pytorch as pl
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
    import tempfile

    pl.seed_everything(seed, workers=True, verbose=False)
    featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()
    make = lambda idx: data.MoleculeDataset([data.MoleculeDatapoint.from_smi(smiles[i], [float(y[i])]) for i in idx], featurizer)  # noqa: E731
    train_ds, val_ds, test_ds = make(train), make(val), make(test)
    scaler = train_ds.normalize_targets()
    val_ds.normalize_targets(scaler)
    train_loader = data.build_dataloader(train_ds, batch_size=CFG["batch_size"], num_workers=0, seed=seed)
    val_loader = data.build_dataloader(val_ds, batch_size=CFG["batch_size"], num_workers=0, shuffle=False)
    test_loader = data.build_dataloader(test_ds, batch_size=CFG["batch_size"], num_workers=0, shuffle=False)
    mp = nn.BondMessagePassing()
    agg = nn.MeanAggregation()
    ffn = nn.RegressionFFN(output_transform=nn.UnscaleTransform.from_standard_scaler(scaler))
    mpnn = models.MPNN(mp, agg, ffn, batch_norm=True, metrics=[nn.metrics.MAE()])
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = ModelCheckpoint(dirpath=tmp, monitor="val_loss", mode="min", save_top_k=1)
        trainer = pl.Trainer(max_epochs=max_epochs, accelerator="gpu" if torch.cuda.is_available() else "cpu", devices=1,
                             logger=False, enable_progress_bar=False, enable_model_summary=False, enable_checkpointing=True,
                             callbacks=[EarlyStopping(monitor="val_loss", patience=patience, mode="min"), checkpoint],
                             default_root_dir=tmp)
        trainer.fit(mpnn, train_loader, val_loader)
        best = models.MPNN.load_from_checkpoint(checkpoint.best_model_path)
        preds = trainer.predict(best, test_loader)
    pred = torch.cat([p.view(-1, 1) for p in preds]).view(-1).numpy()
    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    return pred, dict(epochs_run=trainer.current_epoch, peak_gpu_gb=round(peak, 2))


def run(version=None, splits=None, smoke=False):
    version = common.resolve_version(version)
    tag = version_tag(version)
    cohort = load_cohort(version)
    y = cohort["logS"].to_numpy(dtype=np.float32)
    keys = cohort["inchikey"].to_numpy()
    smiles = cohort["canonical_smiles"].tolist()
    max_epochs, patience = (3, 2) if smoke else (CFG["max_epochs"], CFG["patience"])
    for split_name in splits or CONFIG["splits"]:
        split = load_split(split_name, version)
        folds = list(iter_folds(split, cohort, [0] if split_name == "random" else None))
        if smoke:
            folds = folds[:1]
        started = time.monotonic()
        infos = []
        for repeat, fold, train, val, test in folds:
            pred, info = train_one(smiles, y, train, val, test, CFG["seed"], max_epochs, patience)
            infos.append(info)
            write_preds("chemprop", split_name, fold, repeat, keys[test], y[test], pred, version=tag)
            print(f"[chemprop] {split_name} fold {fold}: test MAE {np.mean(np.abs(pred - y[test])):.3f} ({info['epochs_run']} epochs, {info['peak_gpu_gb']} GB)", flush=True)
        record_cost("chemprop", split_name, time.monotonic() - started, "cuda" if torch.cuda.is_available() else "cpu",
                    version=version, n_runs=len(folds), peak_gpu_gb=max(i["peak_gpu_gb"] for i in infos))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default=None)
    parser.add_argument("--splits", nargs="+", default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.version, args.splits, args.smoke)
