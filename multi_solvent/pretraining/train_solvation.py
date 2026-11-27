"""Resumable CombiSolv-QM pretraining of EnSol's paired graph modules."""
import hashlib
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Batch

from ensol.features import smiles_to_graph
from ensol.hybrid import DescriptorEnSol
from ensol.train import set_seed
from ensol.run_hybrid_ensemble import write_json
from pretraining.solvation import SolvationPairRegressor, remaining_digest, PAIRED_MODULES
from pretraining.train_aqueous import atomic_save


class Pairs(Dataset):
    def __init__(self, solutes, solvents, target, cache, rows):
        self.solutes, self.solvents, self.target = solutes, solvents, target
        self.cache, self.rows = cache, rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return self.cache[self.solutes[row]], self.cache[self.solvents[row]], self.target[row]


def collate(rows):
    solute, solvent, target = zip(*rows)
    return Batch.from_data_list(list(solute)), Batch.from_data_list(list(solvent)), torch.tensor(target, dtype=torch.float32)


@torch.no_grad()
def evaluate(model, loader, mean, std):
    model.eval()
    count, square, absolute = 0, 0., 0.
    for solute, solvent, target in loader:
        error = (model(solute, solvent) - target).double() * std
        if not torch.isfinite(error).all():
            raise FloatingPointError("Nonfinite solvation predictions")
        count += len(target)
        square += float(error.square().sum())
        absolute += float(error.abs().sum())
    return {"count": count, "rmse_kcal_mol": (square/count)**.5, "mae_kcal_mol": absolute/count}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--dataset',type=Path)
    parser.add_argument('--downstream-dataset',type=Path)
    args=parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output_dir or root / "artifacts/ensol_solvation_transfer/pretraining"
    output.mkdir(parents=True, exist_ok=True)
    path = args.dataset or root / "data/pretraining/solvation_pilot/dataset.csv.gz"
    downstream_path = args.downstream_dataset or root / 'data/processed/dataset.csv.gz'
    downstream_digest = hashlib.sha256(downstream_path.read_bytes()).hexdigest()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    frame = pd.read_csv(path, usecols=["solute_smiles", "solvent_smiles", "dGsolv_kcal_mol", "auxiliary_split"])
    train_rows = np.flatnonzero(frame.auxiliary_split.eq("train"))
    validation_rows = np.flatnonzero(frame.auxiliary_split.eq("validation"))
    mean = float(frame.iloc[train_rows].dGsolv_kcal_mol.mean())
    std = float(frame.iloc[train_rows].dGsolv_kcal_mol.std(ddof=0))
    if not np.isfinite(std) or std <= 0:
        raise ValueError("Invalid solvation target scale")
    target = ((frame.dGsolv_kcal_mol.to_numpy()-mean)/std).astype(np.float32)
    smiles = sorted(set(frame.solute_smiles) | set(frame.solvent_smiles))
    lookup = {s: i for i, s in enumerate(smiles)}
    solutes = frame.solute_smiles.map(lookup).to_numpy(dtype=np.int32)
    solvents = frame.solvent_smiles.map(lookup).to_numpy(dtype=np.int32)
    torch.set_num_threads(6)
    set_seed(args.seed)
    cache = [smiles_to_graph(s) for s in smiles]
    base = pd.read_csv(downstream_path)
    downstream = DescriptorEnSol(base.loc[base.split.eq("train"), "temperature"].to_numpy(dtype=np.float32))
    original_digest = remaining_digest(downstream)
    model = SolvationPairRegressor(downstream)
    del downstream, frame
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    def loader(rows, epoch=0):
        generator = torch.Generator().manual_seed(args.seed*1000+epoch)
        return DataLoader(Pairs(solutes, solvents, target, cache, rows), batch_size=32,
                          collate_fn=collate, generator=generator, num_workers=0)
    validation_loader = loader(validation_rows)
    latest_path, best_path = output / "latest.pt", output / "best.pt"
    best_rmse, stale, history = float("inf"), 0, []
    start_epoch, cursor, loss_sum = 1, 0, 0.
    if latest_path.exists():
        checkpoint = torch.load(latest_path, weights_only=False, map_location="cpu")
        if checkpoint["dataset_sha256"] != digest:
            raise ValueError("Solvation dataset changed on resume")
        if checkpoint.get('seed',42)!=args.seed:
            raise ValueError('Solvation seed changed on resume')
        if checkpoint.get('downstream_dataset_sha256',downstream_digest if args.downstream_dataset is None else None)!=downstream_digest:
            raise ValueError('Downstream dataset changed on resume')
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        best_rmse, stale, history = checkpoint["best_rmse"], checkpoint["stale_epochs"], checkpoint["history"]
        start_epoch = checkpoint["epoch"] + int(checkpoint["epoch_complete"])
        cursor = 0 if checkpoint["epoch_complete"] else checkpoint["cursor"]
        loss_sum = 0. if checkpoint["epoch_complete"] else checkpoint["loss_sum"]
        torch.set_rng_state(checkpoint["rng_state"])
        print(f"Resuming solvation pretraining epoch {start_epoch} at row {cursor}", flush=True)
    write_json(output / "target_scaler.json", {"mean": mean, "std": std, "fitted_on": "auxiliary training rows only"})
    print(f"Solvation train={len(train_rows):,}, validation={len(validation_rows):,}, graphs={len(cache):,}; max_epochs=5 patience=2", flush=True)
    def checkpoint(epoch, complete):
        return {"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                "epoch": epoch, "epoch_complete": complete, "cursor": cursor, "loss_sum": loss_sum,
                "best_rmse": best_rmse, "stale_epochs": stale, "history": history,
                "rng_state": torch.get_rng_state(), "dataset_sha256": digest,'seed':args.seed,
                'downstream_dataset_sha256':downstream_digest}
    for epoch in range(start_epoch, 6):
        if stale >= 2:
            break
        began, initial_cursor = time.monotonic(), cursor
        order = np.random.default_rng(args.seed+epoch).permutation(train_rows)
        model.train()
        for batch_index, (solute, solvent, y) in enumerate(loader(order[cursor:], epoch), 1):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(solute, solvent), y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite solvation training loss")
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach())*len(y)
            cursor += len(y)
            if batch_index % 250 == 0:
                elapsed = time.monotonic()-began
                progress = {"epoch": epoch, "rows_completed": cursor, "rows_per_epoch": len(train_rows),
                            "fraction_of_epoch": cursor/len(train_rows), "train_normalized_mse": loss_sum/cursor,
                            "estimated_training_epoch_minutes": elapsed/max(1,cursor-initial_cursor)*len(train_rows)/60}
                write_json(output / "progress.json", progress)
                print(json.dumps(progress), flush=True)
            if batch_index % 1000 == 0:
                atomic_save(latest_path, checkpoint(epoch, False))
        scores = evaluate(model, validation_loader, mean, std)
        row = {"epoch": epoch, "train_normalized_mse": loss_sum/len(train_rows),
               "validation": scores, "elapsed_seconds_this_session": time.monotonic()-began}
        history.append(row)
        improved = scores["rmse_kcal_mol"] < best_rmse
        if improved:
            best_rmse, stale = scores["rmse_kcal_mol"], 0
        else:
            stale += 1
        if improved:
            atomic_save(best_path, checkpoint(epoch, True))
        atomic_save(latest_path, checkpoint(epoch, True))
        write_json(output / "history.json", history)
        print(json.dumps(row), flush=True)
        cursor, loss_sum = 0, 0.
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best["model_state"])
    scores = evaluate(model, validation_loader, mean, std)
    export = {"format": "solvation_pair_v1", "seed": args.seed, "best_epoch": best["epoch"],
              "validation": scores, "dataset_sha256": digest, "original_remaining_digest": original_digest,
              'downstream_dataset_sha256':downstream_digest,
              "paired_module_states": {name: getattr(model,name).state_dict() for name in PAIRED_MODULES}}
    atomic_save(output / "paired_encoder.pt", export)
    write_json(output / "metrics.json", {'seed':args.seed,"best_epoch": best["epoch"], "epochs_completed": history[-1]["epoch"],
               "validation": scores, "dataset_sha256": digest, "train_rows": len(train_rows), "validation_rows": len(validation_rows),
               'downstream_dataset_sha256':downstream_digest})
    print(json.dumps({"pretraining_complete": True, "best_epoch": best["epoch"], "validation": scores}), flush=True)


if __name__ == "__main__":
    main()
