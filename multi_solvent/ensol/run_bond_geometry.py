"""Benchmark and run the single authorized bond-distance-only pilot."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    output = root / "artifacts/ensol_geometry/bond_only"
    output.mkdir(parents=True, exist_ok=True)
    status = output / "experiment_status.json"
    status.write_text(json.dumps({"stage": "benchmarking"}))
    import numpy as np
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader
    from ensol.geometry import GeometryEnSol, bonded_geometry_graph
    from ensol.model import mixture_nll
    from ensol.train import SolubilityPairs, collate, set_seed
    torch.set_num_threads(6)
    set_seed(42)
    cache = torch.load("data/processed/geometry/graphs.pt", weights_only=False)
    cache = {smiles: bonded_geometry_graph(smiles, graph) for smiles, graph in cache.items()}
    frame = pd.read_csv("data/processed/dataset.csv.gz")
    train = np.flatnonzero(frame.split.eq("train"))
    # Reproducible random batches rather than only the first chemistry in the file.
    indices = np.random.default_rng(42).choice(train, size=640, replace=False)
    loader = DataLoader(SolubilityPairs(frame, indices, cache), batch_size=32, collate_fn=collate)
    model = GeometryEnSol(frame.iloc[train].temperature.to_numpy(), order="early")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    started = time.monotonic()
    for solute, solvent, temperature, target, _ in loader:
        optimizer.zero_grad()
        loss = mixture_nll(target, *model(solute, solvent, temperature))
        loss.backward()
        optimizer.step()
    benchmark = {"seconds_20_batches": time.monotonic()-started,
                 "parameter_count": sum(p.numel() for p in model.parameters())}
    benchmark["estimated_training_epoch_minutes"] = benchmark["seconds_20_batches"] / 20 * (len(train)/32) / 60
    (output / "benchmark.json").write_text(json.dumps(benchmark, indent=2))
    print(json.dumps(benchmark), flush=True)
    del cache, model, optimizer, loader
    status.write_text(json.dumps({"stage": "training", "seed": 42}))
    result = subprocess.run([sys.executable, "-u", "-m", "ensol.train", "--geometry-order", "early",
        "--geometry-connectivity", "bonds", "--output-dir", str(output), "--seed", "42",
        "--device", "cpu", "--cpu-threads", "6"], cwd=root)
    if result.returncode:
        status.write_text(json.dumps({"stage": "failed", "returncode": result.returncode}))
        raise SystemExit(result.returncode)
    pilot = json.loads((output / "ensol_seed_42_metrics.json").read_text())
    baseline = json.loads(Path("artifacts/ensol/ensol_seed_42_metrics.json").read_text())
    status.write_text(json.dumps({"stage": "complete", "baseline_validation": baseline["validation"],
        "pilot_validation": pilot["validation"], "validation_spearman_improved":
        pilot["validation"]["spearman_r"] > baseline["validation"]["spearman_r"]}, indent=2))


if __name__ == "__main__":
    main()
