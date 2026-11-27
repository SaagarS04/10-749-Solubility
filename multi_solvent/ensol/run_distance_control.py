"""Matched continuation from original EnSol: zero versus actual bond distances."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    output = root / "artifacts/ensol_distance_control"
    output.mkdir(parents=True, exist_ok=True)
    status = output / "experiment_status.json"
    source = Path("artifacts/ensol/ensol_seed_42_best.pt")
    status.write_text(json.dumps({"stage": "verifying_initial_predictions"}))
    import numpy as np
    import pandas as pd
    import torch
    from torch_geometric.loader import DataLoader
    from ensol.features import smiles_to_graph
    from ensol.geometry import GeometryEnSol, bonded_geometry_graph, expand_baseline_weights
    from ensol.model import EnSolModel
    from ensol.train import SolubilityPairs, collate
    torch.set_num_threads(6)
    frame = pd.read_csv("data/processed/dataset.csv.gz")
    temperatures = frame.loc[frame.split.eq("train"), "temperature"].to_numpy()
    original = EnSolModel(temperatures).eval()
    initial = torch.load(source, weights_only=False)
    original.load_state_dict(initial["model_state"])
    expanded = GeometryEnSol(temperatures, order="early").eval()
    expand_baseline_weights(expanded, initial["model_state"])
    cache = torch.load("data/processed/geometry/graphs.pt", weights_only=False)
    real = {s: bonded_geometry_graph(s, graph) for s, graph in cache.items()}
    old = {s: smiles_to_graph(s) for s in cache}
    indices = np.flatnonzero(frame.split.eq("validation"))
    def loader(graphs):
        return DataLoader(SolubilityPairs(frame, indices, graphs), batch_size=32, collate_fn=collate)
    maximum = {"real_distance_max_output_difference": 0., "zero_distance_max_output_difference": 0.}
    with torch.no_grad():
        for old_batch, real_batch in zip(loader(old), loader(real)):
            a, b, t, _, rows = old_batch
            x, y, actual_t, _, actual_rows = real_batch
            assert torch.equal(rows, actual_rows) and torch.equal(t, actual_t)
            reference = original(a, b, t)
            actual = expanded(x, y, t)
            x.edge_attr[:, 6:] = 0
            y.edge_attr[:, 6:] = 0
            zero = expanded(x, y, t)
            for label, values in (("real_distance_max_output_difference", actual),
                                  ("zero_distance_max_output_difference", zero)):
                for expected, value in zip(reference, values):
                    if not torch.allclose(expected, value, atol=1e-5, rtol=1e-5):
                        status.write_text(json.dumps({"stage": "failed_initial_equivalence"}))
                        raise RuntimeError("Expanded model does not reproduce original predictions")
                    maximum[label] = max(maximum[label], float((expected-value).abs().max()))
    verification = {"validation_rows": len(indices), "source_epoch": initial["epoch"],
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), **maximum,
        "matched_batch_order": "torch/python/numpy seed reset to 42 + continuation epoch in both arms",
        "optimizer": "fresh Adam in both arms, lr=1e-4", "continuation_epochs": 10,
        "zeroed_features_in_control": "all 17 added geometry columns, including validity flag",
        "selection": "best validation Spearman including epoch 0"}
    (output / "initial_equivalence.json").write_text(json.dumps(verification, indent=2))
    print(json.dumps(verification, indent=2), flush=True)
    del original, expanded, cache, real, old
    results = {}
    for arm in ("zero", "real"):
        status.write_text(json.dumps({"stage": "training", "arm": arm}))
        command = [sys.executable, "-u", "-m", "ensol.train", "--geometry-order", "early",
            "--geometry-connectivity", "bonds", "--initialize-baseline", str(source),
            "--output-dir", str(output / arm), "--seed", "42", "--device", "cpu", "--cpu-threads", "6"]
        if arm == "zero": command.append("--zero-geometry")
        returncode = subprocess.run(command, cwd=root).returncode
        if returncode:
            status.write_text(json.dumps({"stage": "failed", "arm": arm, "returncode": returncode}))
            raise SystemExit(returncode)
        results[arm] = json.loads((output / arm / "ensol_seed_42_metrics.json").read_text())
    (output / "comparison.json").write_text(json.dumps(results, indent=2))
    status.write_text(json.dumps({"stage": "complete", "validation_spearman_difference_real_minus_zero":
        results["real"]["validation"]["spearman_r"] - results["zero"]["validation"]["spearman_r"]}, indent=2))


if __name__ == "__main__":
    main()
