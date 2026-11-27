"""Wait for the ensemble, then measure validation error versus unique solutes."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from ensol.run_hybrid_ensemble import write_json


def nested_solutes(frame, seed=42):
    solutes = np.array(sorted(frame.loc[frame.split.eq("train"), "solute_smiles"].unique()))
    order = np.random.default_rng(seed).permutation(solutes)
    return {fraction: set(order[:max(1, int(len(order) * fraction))]) for fraction in (.25, .5, 1.)}


def subset_frame(frame, selected):
    # All temperatures/solvents for a selected solute stay together. Validation
    # and test membership remain fixed; test rows are never evaluated here.
    return frame.loc[~frame.split.eq("train") | frame.solute_smiles.isin(selected)].copy()


def summarize(root, output, frame, subsets):
    records = []
    for fraction, selected in subsets.items():
        directory = root / "artifacts/ensol_hybrid" if fraction == 1. else output / f"fraction_{int(100*fraction)}"
        path = directory / "ensol_seed_42_metrics.json"
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        history = json.loads((directory / "ensol_seed_42_history.json").read_text())
        train_rows = frame.split.eq("train") & frame.solute_smiles.isin(selected)
        records.append({"fraction": fraction, "training_solutes": len(selected),
                        "training_measurements": int(train_rows.sum()), "best_epoch": result["best_epoch"],
                        "validation": result["validation"],
                        "minimum_validation_rmse_within_budget": min(r["validation"]["rmse"] for r in history)})
    write_json(output / "results.json", {"seed": 42, "epochs": 30, "arms": records,
               "checkpoint_selection": "Best validation Spearman",
               "new_test_evaluation": False,
               "limitations": "One seed and one nested subset draw. Equal epochs imply fewer optimization steps at smaller fractions; this is a diagnostic, not proof of a data ceiling."})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    records.sort(key=lambda r: r["fraction"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, metric in zip(axes, ("rmse", "spearman_r")):
        axis.plot([r["training_solutes"] for r in records], [r["validation"][metric] for r in records], "o-")
        axis.set(xlabel="Unique training solutes", ylabel=f"Validation {metric}")
        axis.grid(alpha=.2)
    fig.suptitle("Data scaling: fixed validation set, seed 42, 30 epochs")
    fig.tight_layout()
    fig.savefig(root / "outputs/ensol_data_scaling.png", dpi=180)
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    output = root / "artifacts/ensol_data_scaling"
    output.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (output / "runner.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = output / "experiment_status.json"
    status = {"stage": "waiting_for_ensemble", "runner_pid": os.getpid(),
              "fractions": [.25, .5, 1.], "seed": 42, "epochs": 30}
    write_json(status_path, status)
    dependency = root / "artifacts/ensol_hybrid_ensemble/experiment_status.json"
    while True:
        state = json.loads(dependency.read_text())
        if state["stage"] == "complete":
            break
        if state["stage"] == "failed":
            status.update(stage="waiting_for_ensemble_recovery")
            write_json(status_path, status)
        time.sleep(20)
    dataset = root / "data/processed/dataset.csv.gz"
    frame = pd.read_csv(dataset)
    subsets = nested_solutes(frame)
    protocol = {"seed": 42, "fractions": [.25, .5, 1.], "epochs": 30,
                "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
                "descriptor_sha256": hashlib.sha256((root / "data/processed/mordred_2d.csv").read_bytes()).hexdigest(),
                "selected_training_solutes": {str(f): sorted(s) for f, s in subsets.items()}}
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Data-scaling protocol changed on resume")
    write_json(protocol_path, protocol)
    for fraction in (.25, .5):
        directory = output / f"fraction_{int(fraction*100)}"
        directory.mkdir(exist_ok=True)
        completed = directory / "ensol_seed_42_metrics.json"
        if completed.exists():
            history = json.loads((directory / "ensol_seed_42_history.json").read_text())
            if history[-1]["epoch"] == 30:
                continue
        while shutil.disk_usage(root).free < 250 * 1024**2:
            status.update(stage="waiting_for_disk_space", fraction=fraction,
                          minimum_free_mib=250)
            write_json(status_path, status)
            time.sleep(20)
        subset = subset_frame(frame, subsets[fraction])
        path = directory / "dataset.csv.gz"
        subset.to_csv(path, index=False, compression="gzip")
        command = [sys.executable, "-u", "-m", "ensol.train", "--descriptor-hybrid", "--validation-only",
                   "--dataset", str(path), "--output-dir", str(directory), "--epochs", "30", "--seed", "42",
                   "--cpu-threads", "6", "--device", "cpu", "--log-training-evaluation"]
        write_json(directory / "command.json", command)
        print(f"Starting data fraction {fraction}: {len(subsets[fraction])} training solutes", flush=True)
        with (directory / "training.log").open("a") as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=root)
            status.update(stage="training", fraction=fraction, pid=child.pid, completed_epoch=0)
            write_json(status_path, status)
            while child.poll() is None:
                history_path = directory / "ensol_seed_42_history.json"
                if history_path.exists():
                    try:
                        history = json.loads(history_path.read_text())
                        status.update(completed_epoch=history[-1]["epoch"])
                        write_json(status_path, status)
                    except json.JSONDecodeError:
                        pass
                time.sleep(20)
        if child.returncode:
            status.update(stage="failed", returncode=child.returncode)
            write_json(status_path, status)
            raise SystemExit(child.returncode)
        summarize(root, output, frame, subsets)
    summarize(root, output, frame, subsets)
    status.update(stage="complete")
    status.pop("pid", None)
    write_json(status_path, status)


if __name__ == "__main__":
    main()
