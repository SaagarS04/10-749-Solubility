"""Benchmark and train the independent-block model and equal-depth control."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    output = root / "artifacts/ensol_stacked"
    output.mkdir(parents=True, exist_ok=True)
    status = output / "experiment_status.json"
    status.write_text(json.dumps({"stage": "benchmarking"}))
    import numpy as np
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader
    from ensol.stacked import StackedEnSol
    from ensol.model import mixture_nll
    from ensol.train import build_graph_cache, SolubilityPairs, collate, set_seed
    torch.set_num_threads(6)
    frame = pd.read_csv("data/processed/dataset.csv.gz")
    cache = build_graph_cache(frame)
    indices = np.flatnonzero(frame.split.eq("train"))
    sample = np.random.default_rng(42).choice(indices, size=640, replace=False)
    loader = DataLoader(SolubilityPairs(frame, sample, cache), batch_size=32, collate_fn=collate)
    benchmarks = {}
    for order in ("sandwich", "early"):
        set_seed(42)
        model = StackedEnSol(frame.iloc[indices].temperature.to_numpy(), order=order)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        started = time.monotonic()
        for solute, solvent, temp, target, _ in loader:
            optimizer.zero_grad()
            loss = mixture_nll(target, *model(solute, solvent, temp))
            loss.backward()
            optimizer.step()
        elapsed = time.monotonic() - started
        benchmarks[order] = {"seconds_20_batches": elapsed,
            "estimated_training_epoch_minutes": elapsed / 20 * len(indices) / 32 / 60,
            "parameter_count": sum(p.numel() for p in model.parameters())}
    (output / "benchmark.json").write_text(json.dumps(benchmarks, indent=2))
    print(json.dumps(benchmarks, indent=2), flush=True)
    del model, optimizer, loader, cache
    results = {}
    for order in ("sandwich", "early"):
        status.write_text(json.dumps({"stage": "training", "order": order, "seed": 42}))
        command = [sys.executable, "-u", "-m", "ensol.train", "--stacked-order", order,
            "--output-dir", str(output / order), "--seed", "42", "--cpu-threads", "6", "--device", "cpu"]
        result = subprocess.run(command, cwd=root)
        if result.returncode:
            status.write_text(json.dumps({"stage": "failed", "order": order, "returncode": result.returncode}))
            raise SystemExit(result.returncode)
        results[order] = json.loads((output / order / "ensol_seed_42_metrics.json").read_text())
    results["original_baseline"] = json.loads(Path("artifacts/ensol/ensol_seed_42_metrics.json").read_text())
    (output / "comparison.json").write_text(json.dumps(results, indent=2))
    status.write_text(json.dumps({"stage": "complete", "validation_spearman":
        {name: value["validation"]["spearman_r"] for name, value in results.items()}}, indent=2))


if __name__ == "__main__":
    main()
