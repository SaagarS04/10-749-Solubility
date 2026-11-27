"""Supervised aqueous pretraining with resumable checkpoints and early stopping."""
import hashlib
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Batch

from ensol.features import smiles_to_graph
from ensol.hybrid import DescriptorEnSol
from ensol.train import set_seed, metrics
from ensol.run_hybrid_ensemble import write_json
from pretraining.aqueous import AqueousSoluteRegressor, auxiliary_loss, non_solute_digest


class AqueousRows(Dataset):
    def __init__(self, frame, cache):
        self.smiles = frame.solute_smiles.tolist()
        self.targets = frame.aqueous_logS.to_numpy(dtype=np.float32)
        self.cache = cache

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, index):
        return self.cache[self.smiles[index]], self.targets[index]


def collate(rows):
    graphs, targets = zip(*rows)
    return Batch.from_data_list(list(graphs)), torch.tensor(targets, dtype=torch.float32)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    predictions, targets = [], []
    loss_sum = 0.
    count = 0
    for graph, target in loader:
        prediction = model(graph)
        loss_sum += float(auxiliary_loss(prediction, target)) * len(target)
        count += len(target)
        predictions.append(prediction.numpy())
        targets.append(target.numpy())
    scores = metrics(np.concatenate(targets), np.concatenate(predictions))
    scores["huber"] = loss_sum / count
    return scores


def atomic_save(path, payload):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--solvation-pretrained-pair", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output_dir or root / "artifacts/ensol_aqueous_transfer/pretraining"
    output.mkdir(parents=True, exist_ok=True)
    dataset_path = root / "data/pretraining/aqueous_pilot/dataset.csv.gz"
    digest = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    frame = pd.read_csv(dataset_path)
    if frame.protected_parent.any() or not frame.parent.is_unique:
        raise ValueError("Unsafe auxiliary split or duplicate parent representatives")
    train = frame.loc[frame.auxiliary_split.eq("train")]
    validation = frame.loc[frame.auxiliary_split.eq("validation")]
    assert set(train.parent).isdisjoint(validation.parent)
    torch.set_num_threads(6)
    set_seed(args.seed)
    cache = {s: smiles_to_graph(s) for s in sorted(frame.solute_smiles.unique())}
    training_loader = DataLoader(AqueousRows(train, cache), batch_size=32, shuffle=True, collate_fn=collate)
    training_eval_loader = DataLoader(AqueousRows(train, cache), batch_size=32, collate_fn=collate)
    validation_loader = DataLoader(AqueousRows(validation, cache), batch_size=32, collate_fn=collate)
    base = pd.read_csv(root / "data/processed/dataset.csv.gz")
    # Identical constructor and RNG sequence to the matching downstream seed.
    downstream = DescriptorEnSol(base.loc[base.split.eq("train"), "temperature"].to_numpy(dtype=np.float32))
    source = None
    source_hash = None
    if args.solvation_pretrained_pair:
        from pretraining.solvation import load_solvation_pair
        source_hash = hashlib.sha256(args.solvation_pretrained_pair.read_bytes()).hexdigest()
        source = torch.load(args.solvation_pretrained_pair, map_location='cpu', weights_only=False)
        if source.get('seed', 42) != args.seed:
            raise ValueError('Solvation source seed mismatch')
        audit = load_solvation_pair(downstream, args.solvation_pretrained_pair)
        write_json(output / 'source_initialization_audit.json', {**audit, 'source_sha256': source_hash})
    original_digest = non_solute_digest(downstream)
    model = AqueousSoluteRegressor(downstream)
    del downstream
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    latest_path, best_path = output / "latest.pt", output / "best.pt"
    best_rmse, stale, start, history = float("inf"), 0, 1, []
    if latest_path.exists():
        checkpoint = torch.load(latest_path, map_location="cpu", weights_only=False)
        if checkpoint["dataset_sha256"] != digest:
            raise ValueError("Auxiliary dataset changed on resume")
        if checkpoint.get("seed", 42) != args.seed:
            raise ValueError("Auxiliary seed changed on resume")
        if checkpoint.get('solvation_source_sha256') != source_hash:
            raise ValueError('Solvation initialization changed on resume')
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        best_rmse, stale = checkpoint["best_rmse"], checkpoint["stale_epochs"]
        history, start = checkpoint["history"], checkpoint["epoch"] + 1
        torch.set_rng_state(checkpoint["rng_state"])
        print(f"Resuming auxiliary pretraining after epoch {start-1}", flush=True)
    print(f"Auxiliary train={len(train)} validation={len(validation)}; max_epochs=20 patience=5", flush=True)
    import time
    for epoch in range(start, 21):
        if stale >= 5:
            break
        began = time.monotonic()
        model.train()
        total_loss, count = 0., 0
        for graph, target in training_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = auxiliary_loss(model(graph), target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite auxiliary loss")
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(target)
            count += len(target)
        scores = evaluate(model, validation_loader)
        train_scores = evaluate(model, training_eval_loader)
        row = {"epoch": epoch, "train_huber": total_loss/count, "validation": scores,
               "train_evaluation": train_scores, "elapsed_seconds": time.monotonic() - began}
        history.append(row)
        improved = scores["rmse"] < best_rmse
        stale = 0 if improved else stale + 1
        if improved:
            best_rmse = scores["rmse"]
        checkpoint = {"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                      "epoch": epoch, "best_rmse": best_rmse, "stale_epochs": stale,
                      "history": history, "rng_state": torch.get_rng_state(), "dataset_sha256": digest,
                      "seed": args.seed, 'solvation_source_sha256': source_hash}
        if improved:
            atomic_save(best_path, checkpoint)
        atomic_save(latest_path, checkpoint)
        write_json(output / "history.json", history)
        print(json.dumps(row), flush=True)
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best["model_state"])
    scores = evaluate(model, validation_loader)
    export = {"format": "aqueous_solute_v1", "seed": args.seed, "best_epoch": best["epoch"],
              "validation": scores, "dataset_sha256": digest, "original_non_solute_digest": original_digest,
              "solute_embedding_state": model.solute_embedding.state_dict(),
              "solute_encoder_state": model.solute_encoder.state_dict()}
    atomic_save(output / "solute_encoder.pt", export)
    if source is not None:
        from pretraining.aqueous import combined_pair_export
        paired = combined_pair_export(source, model, seed=args.seed, best_epoch=best['epoch'],
                                      validation=scores, dataset_sha256=digest)
        paired['sequential_aqueous']['source_sha256'] = source_hash
        atomic_save(output / 'paired_encoder.pt', paired)
    write_json(output / "metrics.json", {"seed": args.seed, "best_epoch": best["epoch"], "epochs_completed": history[-1]["epoch"],
               "validation": scores, "dataset_sha256": digest, 'solvation_source_sha256': source_hash,
               "early_stopped": history[-1]["epoch"] < 20, "split_counts": {"train": len(train), "validation": len(validation)}})
    print(json.dumps({"pretraining_complete": True, "best_epoch": best["epoch"], "validation": scores}), flush=True)


if __name__ == "__main__":
    main()
