"""Replicate aqueous transfer and condition test evaluation on fixed validation criteria."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from ensol.run_hybrid_ensemble import write_json, combine_predictions


SEEDS = (42, 43, 44)


def baseline_dir(root, seed):
    return root / "artifacts/ensol_hybrid" if seed == 42 else root / "artifacts/ensol_hybrid_ensemble" / f"seed_{seed}"


def transfer_dir(root, seed):
    return root / "artifacts/ensol_aqueous_transfer" if seed == 42 else root / "artifacts/ensol_aqueous_replication" / f"seed_{seed}"


def validation_gate(pairs):
    rmse = [p["delta_transfer_minus_baseline"]["rmse"] for p in pairs]
    mae = [p["delta_transfer_minus_baseline"]["mae"] for p in pairs]
    return len(pairs) == 3 and all(value < 0 for value in rmse) and float(np.mean(mae)) < 0


def validation_summary(root):
    pairs = []
    for seed in SEEDS:
        baseline = json.loads((baseline_dir(root, seed) / f"ensol_seed_{seed}_metrics.json").read_text())
        directory = transfer_dir(root, seed)
        transferred = json.loads((directory / "finetuning" / f"ensol_seed_{seed}_metrics.json").read_text())
        audit = json.loads((directory / "finetuning/initialization_audit.json").read_text())
        if not audit["non_solute_weights_unchanged"] or not audit["rng_unchanged_by_transfer"]:
            raise ValueError(f"Transfer initialization audit failed for seed {seed}")
        for result in (baseline, transferred):
            for key, expected in (("seed", seed), ("epochs", 30), ("parameter_count", 4058121),
                                  ("learning_rate", 1e-4), ("batch_size", 32)):
                if result["config"][key] != expected:
                    raise ValueError(f"Mismatched setting {key} for seed {seed}")
        pairs.append({"seed": seed, "baseline_best_epoch": baseline["best_epoch"],
                      "transfer_best_epoch": transferred["best_epoch"],
                      "baseline_validation": baseline["validation"], "transfer_validation": transferred["validation"],
                      "delta_transfer_minus_baseline": {k: transferred["validation"][k]-baseline["validation"][k]
                                                       for k in ("rmse", "mae", "spearman_r", "nll")}})
    stats = {}
    for metric in ("rmse", "mae", "spearman_r", "nll"):
        base = np.array([p["baseline_validation"][metric] for p in pairs])
        transfer = np.array([p["transfer_validation"][metric] for p in pairs])
        stats[metric] = {"baseline_mean": float(base.mean()), "baseline_sample_std": float(base.std(ddof=1)),
                         "transfer_mean": float(transfer.mean()), "transfer_sample_std": float(transfer.std(ddof=1)),
                         "paired_delta_mean": float((transfer-base).mean()),
                         "paired_delta_sample_std": float((transfer-base).std(ddof=1))}
    return {"seeds": list(SEEDS), "pairs": pairs, "statistics": stats,
            "validation_gate_passed": validation_gate(pairs),
            "test_gate_rule": "Every paired validation RMSE delta < 0 and mean paired MAE delta < 0; fixed before seeds 43/44.",
            "note": "Three initialization/training seeds on one fixed split; no significance claim or independent split replication."}


def plot_progress(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 2, figsize=(11, 10), sharex=True)
    for row, seed in enumerate(SEEDS):
        for directory, label, color in ((baseline_dir(root, seed), "No pretraining", "tab:orange"),
                                       (transfer_dir(root, seed) / "finetuning", "Aqueous pretraining", "tab:blue")):
            path = directory / f"ensol_seed_{seed}_history.json"
            if not path.exists():
                continue
            try:
                history = json.loads(path.read_text())
            except json.JSONDecodeError:
                continue
            for axis, metric in zip(axes[row], ("rmse", "spearman_r")):
                axis.plot([r["epoch"] for r in history], [r["validation"][metric] for r in history],
                          ".-", label=label, color=color, markersize=3)
        for axis, label in zip(axes[row], ("Validation RMSE", "Validation Spearman")):
            axis.set(title=f"Seed {seed}", ylabel=label, xlim=(1, 30))
            axis.grid(alpha=.2)
            axis.legend(frameon=False, fontsize=8)
    for axis in axes[-1]:
        axis.set_xlabel("Fine-tuning epoch")
    fig.suptitle("Paired aqueous-transfer replication")
    fig.tight_layout(rect=(0, 0, 1, .97))
    path = root / "outputs/ensol_aqueous_replication_learning_curves.png"
    temporary = path.with_suffix(".tmp.png")
    fig.savefig(temporary, dpi=160)
    os.replace(temporary, path)
    plt.close(fig)


def test_ensembles(root, output):
    from ensol.train import metrics
    frame = pd.read_csv(root / "data/processed/dataset.csv.gz")
    expected = frame.loc[frame.split.eq("test"), ["raw_row_id", "logS"]]
    result = {"seeds": list(SEEDS), "equal_weights": True, "members": {}}
    for kind in ("baseline", "aqueous_transfer"):
        predictions = []
        individual = []
        for seed in SEEDS:
            directory = baseline_dir(root, seed) if kind == "baseline" else transfer_dir(root, seed) / "finetuning"
            predictions.append(pd.read_csv(directory / f"ensol_seed_{seed}_test_predictions.csv"))
            individual.append({"seed": seed, "test": json.loads((directory / f"ensol_seed_{seed}_metrics.json").read_text())["test"]})
        combined = combine_predictions(predictions, expected, seeds=SEEDS)
        combined.to_csv(output / f"{kind}_ensemble_test_predictions.csv", index=False)
        result[kind] = metrics(combined.measured_logS.to_numpy(), combined.predicted_logS.to_numpy())
        result["members"][kind] = individual
    write_json(output / "test_ensemble_comparison.json", result)
    return result


def write_report(root, output, summary, test):
    lines = ["# Aqueous transfer replication results", "",
             "Three paired initialization seeds compare supervised aqueous pretraining with the same descriptor EnSol model trained without it. "
             "The BigSolDB split and 30-epoch fine-tuning budget remain fixed; each checkpoint is selected by validation Spearman.", "",
             "| Seed | Baseline validation RMSE | Transfer validation RMSE | Paired RMSE change | Baseline MAE | Transfer MAE |",
             "|---|---:|---:|---:|---:|---:|"]
    for p in summary["pairs"]:
        b, t = p["baseline_validation"], p["transfer_validation"]
        lines.append(f"| {p['seed']} | {b['rmse']:.4f} | {t['rmse']:.4f} | {t['rmse']-b['rmse']:+.4f} | {b['mae']:.4f} | {t['mae']:.4f} |")
    s = summary["statistics"]["rmse"]
    lines += ["", f"Mean paired validation RMSE change: {s['paired_delta_mean']:+.4f}; sample standard deviation of paired changes: {s['paired_delta_sample_std']:.4f}.", "",
              "The predeclared test-evaluation rule requires lower validation RMSE for every seed and lower MAE on average. "
              f"The rule {'passed' if summary['validation_gate_passed'] else 'did not pass'}. "
              "This is a small seed replication on one split, not a significance test or proof of general improvement.", ""]
    if test is not None:
        lines += ["## Test ensemble comparison", "",
                  "Both ensembles use the same three seeds with equal weights; no members or weights are chosen by test results.", "",
                  "| Ensemble | Test RMSE | Test MAE | Test Spearman |", "|---|---:|---:|---:|"]
        for kind in ("baseline", "aqueous_transfer"):
            t = test[kind]
            lines.append(f"| {kind} | {t['rmse']:.4f} | {t['mae']:.4f} | {t['spearman_r']:.4f} |")
    else:
        lines.append("No new test evaluation was performed because the predeclared validation rule did not pass.")
    lines += ["", f"![Paired learning curves]({root / 'outputs/ensol_aqueous_replication_learning_curves.png'})", "",
              f"[Full validation results]({output / 'validation_comparison.json'})", ""]
    (root / "report/aqueous_transfer_replication.md").write_text("\n".join(lines))


def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    output = root / "artifacts/ensol_aqueous_replication"
    output.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (output / "runner.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = {"seeds": list(SEEDS), "new_seeds": [43, 44], "reuse_seed_42": True,
                "auxiliary_split_fixed": True, "auxiliary_max_epochs": 20, "auxiliary_patience": 5,
                "fine_tuning_epochs": 30, "lr": 1e-4, "batch_size": 32,
                "test_gate": "All three paired validation RMSE deltas <0 AND mean paired MAE delta <0",
                "test_ensemble": "Same three seeds in each arm, equal weights, no test-based selection",
                "input_sha256": {path: hashlib.sha256((root/path).read_bytes()).hexdigest() for path in (
                    "data/pretraining/aqueous_pilot/dataset.csv.gz", "data/processed/dataset.csv.gz", "data/processed/mordred_2d.csv")}}
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Replication protocol changed on resume")
    original_protocol = json.loads((transfer_dir(root, 42) / "protocol.json").read_text())
    if original_protocol["input_sha256"] != protocol["input_sha256"]:
        raise ValueError("Inputs differ from the completed seed-42 pilot")
    write_json(protocol_path, protocol)
    status_path = output / "experiment_status.json"
    status = {"stage": "starting", "runner_pid": os.getpid(), "completed_seeds": [42], "test_evaluated": False}
    write_json(status_path, status)
    plot_progress(root)
    for seed in SEEDS[1:]:
        directory = transfer_dir(root, seed)
        directory.mkdir(parents=True, exist_ok=True)
        done = directory / "comparison.json"
        if done.exists():
            status["completed_seeds"].append(seed)
            continue
        command = [sys.executable, "-u", "-m", "ensol.run_aqueous_transfer", "--seed", str(seed), "--output-dir", str(directory)]
        print(f"Starting complete transfer replication for seed {seed}", flush=True)
        with (directory / "experiment.log").open("a") as log:
            child = subprocess.Popen(command, cwd=root, stdout=log, stderr=subprocess.STDOUT)
            status.update(stage="replicating", seed=seed, worker_pid=child.pid)
            write_json(status_path, status)
            previous = None
            while child.poll() is None:
                p = directory / "experiment_status.json"
                if p.exists():
                    try:
                        progress = json.loads(p.read_text())
                    except json.JSONDecodeError:
                        time.sleep(2)
                        continue
                    if progress != previous:
                        previous = progress
                        status.update(stage=progress["stage"], seed=seed, pid=progress.get("pid"),
                                      completed_epoch=progress.get("completed_epoch", 0))
                        write_json(status_path, status)
                        plot_progress(root)
                        print(json.dumps({"seed": seed, "progress": progress}), flush=True)
                time.sleep(15)
        if child.returncode:
            status.update(stage="failed", returncode=child.returncode)
            write_json(status_path, status)
            raise SystemExit(child.returncode)
        status["completed_seeds"].append(seed)
        write_json(status_path, status)
    summary = validation_summary(root)
    # Persist the validation decision before any new held-out test predictions.
    write_json(output / "validation_comparison.json", summary)
    test = None
    if summary["validation_gate_passed"]:
        for seed in SEEDS:
            directory = transfer_dir(root, seed)
            command = [sys.executable, "-u", "-m", "ensol.train", "--descriptor-hybrid",
                       "--aqueous-pretrained-solute", str(directory / "pretraining/solute_encoder.pt"),
                       "--epochs", "30", "--seed", str(seed), "--cpu-threads", "6", "--device", "cpu",
                       "--log-training-evaluation", "--output-dir", str(directory / "finetuning")]
            with (directory / "test_evaluation.log").open("a") as log:
                child = subprocess.Popen(command, cwd=root, stdout=log, stderr=subprocess.STDOUT)
                status.update(stage="test_evaluation", seed=seed, pid=child.pid)
                write_json(status_path, status)
                code = child.wait()
            if code:
                status.update(stage="failed", failed_stage="test_evaluation", returncode=code)
                write_json(status_path, status)
                raise SystemExit(code)
            member_status_path = directory / "experiment_status.json"
            member_status = json.loads(member_status_path.read_text())
            member_status["test_evaluated"] = True
            write_json(member_status_path, member_status)
        test = test_ensembles(root, output)
    plot_progress(root)
    write_report(root, output, summary, test)
    status.update(stage="complete", completed_seeds=list(SEEDS), test_evaluated=test is not None,
                  validation_gate_passed=summary["validation_gate_passed"])
    status.pop("pid", None)
    status.pop("worker_pid", None)
    write_json(status_path, status)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
