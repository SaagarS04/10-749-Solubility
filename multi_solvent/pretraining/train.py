from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset
from torch_geometric.loader import DataLoader

from ensol.features import smiles_to_graph
from pretraining.model import MaskedAttentiveFP, mask_graph_batch


class SmilesGraphs(Dataset):
    def __init__(self, path: Path, split: str, limit: int | None = None):
        self.smiles: list[str] = []
        with gzip.open(path, "rt", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                if row["split"] == split:
                    self.smiles.append(row["smiles"])
                    if limit is not None and len(self.smiles) >= limit:
                        break

    def __len__(self) -> int:
        return len(self.smiles)

    def __getitem__(self, index: int):
        return smiles_to_graph(self.smiles[index])


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def atomic_save(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def run_epoch(model, loader, device, mask_rate, seed, optimizer=None) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    generator = torch.Generator().manual_seed(seed)
    total_loss = total_atom = total_bond = 0.0
    atom_correct = bond_correct = atom_count = bond_count = batches = 0

    for batch in loader:
        masked, atom_indices, atom_targets, bond_indices, bond_targets = mask_graph_batch(
            batch, mask_rate, generator
        )
        masked = masked.to(device)
        atom_indices = atom_indices.to(device)
        atom_targets = atom_targets.to(device)
        bond_indices = bond_indices.to(device)
        bond_targets = bond_targets.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            atom_logits, bond_logits = model(masked, atom_indices, bond_indices)
            atom_loss = F.cross_entropy(atom_logits, atom_targets)
            bond_loss = F.cross_entropy(bond_logits, bond_targets)
            loss = atom_loss + bond_loss
            if training:
                loss.backward()
                optimizer.step()
        total_loss += float(loss.detach().cpu())
        total_atom += float(atom_loss.detach().cpu())
        total_bond += float(bond_loss.detach().cpu())
        atom_correct += int((atom_logits.argmax(dim=-1) == atom_targets).sum().cpu())
        bond_correct += int((bond_logits.argmax(dim=-1) == bond_targets).sum().cpu())
        atom_count += len(atom_targets)
        bond_count += len(bond_targets)
        batches += 1

    return {
        "loss": total_loss / batches,
        "atom_loss": total_atom / batches,
        "bond_loss": total_bond / batches,
        "atom_accuracy": atom_correct / atom_count,
        "bond_accuracy": bond_correct / bond_count,
    }


def run(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_data = SmilesGraphs(args.dataset, "train", args.max_train_molecules)
    validation_data = SmilesGraphs(args.dataset, "validation", args.max_validation_molecules)
    print(f"train={len(train_data):,}; validation={len(validation_data):,}", flush=True)
    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "persistent_workers": args.num_workers > 0,
    }
    train_generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_data, shuffle=True, generator=train_generator, **loader_kwargs)
    validation_loader = DataLoader(validation_data, shuffle=False, **loader_kwargs)
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(args.cpu_threads, os.cpu_count() or 1))
    model = MaskedAttentiveFP(args.hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    print(f"device={device}; parameters={sum(p.numel() for p in model.parameters()):,}", flush=True)

    latest_path = args.output_dir / "gdb17_pretraining_latest.pt"
    best_path = args.output_dir / "gdb17_pretraining_best.pt"
    export_path = args.output_dir / "ensol_solute_pretrained.pt"
    history: list[dict] = []
    best_loss = float("inf")
    start_epoch = 1
    if latest_path.exists() and not args.overwrite:
        checkpoint = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        history = checkpoint["history"]
        best_loss = checkpoint["best_validation_loss"]
        start_epoch = checkpoint["epoch"] + 1
        print(f"resuming after epoch {checkpoint['epoch']}", flush=True)

    started = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_started = time.time()
        train_metrics = run_epoch(
            model, train_loader, device, args.mask_rate, args.seed + epoch, optimizer
        )
        validation_metrics = run_epoch(
            model, validation_loader, device, args.mask_rate, args.seed + 10_000
        )
        result = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": validation_metrics,
            "elapsed_seconds": time.time() - epoch_started,
        }
        history.append(result)
        print(json.dumps(result), flush=True)
        if validation_metrics["loss"] < best_loss:
            best_loss = validation_metrics["loss"]
            atomic_save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "validation": validation_metrics,
                    "config": vars(args),
                },
                best_path,
            )
        atomic_save(
            {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "epoch": epoch,
                "best_validation_loss": best_loss,
                "history": history,
                "config": vars(args),
            },
            latest_path,
        )
        (args.output_dir / "gdb17_pretraining_history.json").write_text(json.dumps(history, indent=2))

    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model_state"])
    export = model.transferable_state()
    export.update(
        {
            "source_checkpoint": str(best_path),
            "best_epoch": best["epoch"],
            "validation": best["validation"],
            "dataset": str(args.dataset),
            "training_molecules": len(train_data),
            "validation_molecules": len(validation_data),
        }
    )
    atomic_save(export, export_path)
    summary = {
        "best_epoch": best["epoch"],
        "best_validation": best["validation"],
        "elapsed_seconds_this_run": time.time() - started,
        "export": str(export_path),
        "history": history,
    }
    (args.output_dir / "gdb17_pretraining_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pretrain EnSol's solute encoder on masked GDB-17 graphs.")
    parser.add_argument("--dataset", type=Path, default=Path("data/pretraining/gdb17_leadlike_2m.tsv.gz"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/pretraining"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--mask-rate", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=6)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-train-molecules", type=int)
    parser.add_argument("--max-validation-molecules", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
