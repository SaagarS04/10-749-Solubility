"""Run the two geometry pilots, expanding promising variants to three seeds."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preparation-pid", type=int)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    output = root / "artifacts/ensol_geometry"
    output.mkdir(parents=True, exist_ok=True)
    status = output / "experiment_status.json"

    def update(stage, **kwargs):
        status.write_text(json.dumps({"stage": stage, **kwargs}, indent=2))
        print(stage, kwargs, flush=True)

    def execute(command):
        result = subprocess.run(command, cwd=root)
        if result.returncode:
            update("failed", command=command, returncode=result.returncode)
            raise SystemExit(result.returncode)

    cache = root / "data/processed/geometry/graphs.pt"
    if args.preparation_pid:
        update("waiting_for_conformer_preparation")
        while not (cache.exists() and cache.with_name("audit.json").exists()):
            try:
                os.kill(args.preparation_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(5)
    if not cache.exists():
        update("preparing_conformers")
        execute([sys.executable, "-u", "-m", "ensol.geometry"])

    update("benchmarking")
    import numpy as np
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader
    from ensol.geometry import GeometryEnSol, spatial_graph
    from ensol.train import SolubilityPairs, collate, set_seed
    from ensol.model import mixture_nll
    torch.set_num_threads(6)
    graphs = torch.load(cache, weights_only=False)
    # Normalize cached graphs with the current fragment-isolation rule.
    graphs = {smiles: spatial_graph(smiles, graph.pos if graph.geometry_valid.item() else None)
              for smiles, graph in graphs.items()}
    torch.save(graphs, cache)
    frame = pd.read_csv("data/processed/dataset.csv.gz")
    frame = frame[frame.split == "train"].reset_index(drop=True)
    loader = DataLoader(SolubilityPairs(frame, np.arange(640), graphs), batch_size=32, collate_fn=collate)
    benchmark = {}
    for order in ("early", "late"):
        set_seed(42)
        model = GeometryEnSol(frame.temperature.to_numpy(), order=order)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        started = time.monotonic()
        for solute, solvent, temperature, target, _ in loader:
            optimizer.zero_grad()
            loss = mixture_nll(target, *model(solute, solvent, temperature))
            loss.backward()
            optimizer.step()
        elapsed = time.monotonic() - started
        benchmark[order] = {"seconds_20_batches": elapsed,
            "estimated_training_epoch_minutes": elapsed / 20 * (len(frame) / 32) / 60,
            "parameter_count": sum(p.numel() for p in model.parameters())}
    benchmark["geometry_sha256"] = hashlib.sha256(cache.read_bytes()).hexdigest()
    (output / "benchmark.json").write_text(json.dumps(benchmark, indent=2))
    print(json.dumps(benchmark, indent=2), flush=True)
    del model, optimizer, graphs

    baseline = json.loads(Path("artifacts/ensol/ensol_seed_42_metrics.json").read_text())
    threshold = baseline["validation"]["spearman_r"]
    decisions = {}
    for order in ("early", "late"):
        destination = output / order
        for seed in (42, 43, 44):
            free = shutil.disk_usage(root).free
            if free < 150 * 1024 ** 2:
                update("stopped_low_disk_space", free_bytes=free, order=order, seed=seed)
                return
            update("training", order=order, seed=seed)
            execute([sys.executable, "-u", "-m", "ensol.train", "--geometry-order", order,
                     "--output-dir", str(destination), "--seed", str(seed), "--device", "cpu", "--cpu-threads", "6"])
            metrics = json.loads((destination / f"ensol_seed_{seed}_metrics.json").read_text())
            if seed == 42:
                decisions[order] = {"pilot_validation_spearman": metrics["validation"]["spearman_r"],
                                    "baseline_validation_spearman": threshold}
                if metrics["validation"]["spearman_r"] <= threshold:
                    decisions[order]["decision"] = "no validation improvement; stop after pilot"
                    break
                decisions[order]["decision"] = "validation improved; run three seeds"
        if (destination / "ensol_seed_44_metrics.json").exists():
            execute([sys.executable, "-m", "ensol.summarize", "--output-dir", str(destination)])
    update("complete", decisions=decisions)


if __name__ == "__main__":
    main()
