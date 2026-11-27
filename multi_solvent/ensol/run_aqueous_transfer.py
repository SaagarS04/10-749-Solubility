"""Supervised aqueous pretraining followed by a validation-only BigSolDB pilot."""
import hashlib
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from ensol.run_hybrid_ensemble import write_json


def plot_curves(root, seed=42, output=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output = output or root / "artifacts/ensol_aqueous_transfer"
    def read(path):
        try:
            return json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return []
    aux = read(output / "pretraining/history.json")
    fine = read(output / "finetuning" / f"ensol_seed_{seed}_history.json")
    baseline_dir = root / "artifacts/ensol_hybrid" if seed == 42 else root / "artifacts/ensol_hybrid_ensemble" / f"seed_{seed}"
    baseline = read(baseline_dir / f"ensol_seed_{seed}_history.json")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for key, label in (("train_evaluation", "Auxiliary training"), ("validation", "Auxiliary validation")):
        axes[0].plot([r["epoch"] for r in aux], [r[key]["rmse"] for r in aux], ".-", label=label)
    for rows, label, color in ((baseline, "No pretraining", "tab:orange"),
                                (fine, "Aqueous pretraining", "tab:blue")):
        for axis, metric in zip(axes[1:], ("rmse", "spearman_r")):
            axis.plot([r["epoch"] for r in rows], [r["validation"][metric] for r in rows],
                      ".-", label=label, color=color, markersize=3)
    axes[0].set(title="Auxiliary aqueous task", ylabel="RMSE (logS units)", xlabel="Auxiliary epoch")
    axes[1].set(title="BigSolDB validation error", ylabel="RMSE (logS units)", xlabel="Fine-tuning epoch", xlim=(1, 30))
    axes[2].set(title="BigSolDB validation ranking", ylabel="Spearman correlation", xlabel="Fine-tuning epoch", xlim=(1, 30))
    for axis in axes:
        axis.grid(alpha=.2)
        axis.legend(frameon=False, fontsize=8)
    fig.suptitle(f"Aqueous transfer pilot — seed {seed}, no new test evaluation")
    fig.tight_layout()
    filename = "ensol_aqueous_transfer_learning_curves.png" if seed == 42 else f"ensol_aqueous_transfer_seed_{seed}_learning_curves.png"
    path = root / "outputs" / filename
    temporary = path.with_suffix(".tmp.png")
    fig.savefig(temporary, dpi=170)
    os.replace(temporary, path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    output = args.output_dir or (root / "artifacts/ensol_aqueous_transfer" if args.seed == 42
                                 else root / "artifacts/ensol_aqueous_replication" / f"seed_{args.seed}")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (output / "runner.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = {"seed": args.seed, "auxiliary_max_epochs": 20, "auxiliary_patience": 5,
                "auxiliary_loss": "Huber delta=1 logS unit", "auxiliary_selection": "validation RMSE",
                "finetuning_epochs": 30, "finetuning_loss": "Gaussian mixture NLL",
                "finetuning_selection": "validation Spearman", "optimizer": "Adam", "lr": 1e-4,
                "batch_size": 32, "cpu_threads": 6, "test_evaluated": False,
                "input_sha256": {path: hashlib.sha256((root/path).read_bytes()).hexdigest() for path in (
                    "data/pretraining/aqueous_pilot/dataset.csv.gz", "data/processed/dataset.csv.gz", "data/processed/mordred_2d.csv")}}
    path = output / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError("Aqueous experiment protocol changed on resume")
    write_json(path, protocol)
    status_path = output / "experiment_status.json"
    status = {"stage": "starting", "runner_pid": os.getpid(), "seed": args.seed, "test_evaluated": False}
    write_json(status_path, status)
    stages = [("pretraining", [sys.executable, "-u", "-m", "pretraining.train_aqueous", "--seed", str(args.seed),
                               "--output-dir", str(output / "pretraining")], "history.json"),
              ("finetuning", [sys.executable, "-u", "-m", "ensol.train", "--descriptor-hybrid", "--validation-only",
               "--aqueous-pretrained-solute", str(output / "pretraining/solute_encoder.pt"),
               "--epochs", "30", "--seed", str(args.seed), "--cpu-threads", "6", "--device", "cpu",
               "--log-training-evaluation", "--output-dir", str(output / "finetuning")], f"ensol_seed_{args.seed}_history.json")]
    for stage, command, history_name in stages:
        directory = output / stage
        directory.mkdir(exist_ok=True)
        done = directory / ("metrics.json" if stage == "pretraining" else f"ensol_seed_{args.seed}_metrics.json")
        if done.exists():
            print(f"Reusing completed {stage}", flush=True)
            continue
        print(f"Starting {stage}", flush=True)
        write_json(directory / "command.json", command)
        with (directory / "training.log").open("a") as log:
            child = subprocess.Popen(command, cwd=root, stdout=log, stderr=subprocess.STDOUT)
            status.update(stage=stage, pid=child.pid, completed_epoch=0)
            status.pop("validation", None)
            write_json(status_path, status)
            previous = None
            while child.poll() is None:
                history_path = directory / history_name
                if history_path.exists() and history_path.stat().st_mtime_ns != previous:
                    try:
                        history = json.loads(history_path.read_text())
                    except json.JSONDecodeError:
                        time.sleep(2)
                        continue
                    previous = history_path.stat().st_mtime_ns
                    status.update(completed_epoch=history[-1]["epoch"], validation=history[-1]["validation"])
                    write_json(status_path, status)
                    plot_curves(root, args.seed, output)
                    print(json.dumps({"stage": stage, "epoch": history[-1]["epoch"], "validation": history[-1]["validation"]}), flush=True)
                time.sleep(10)
        if child.returncode:
            status.update(stage="failed", failed_stage=stage, returncode=child.returncode)
            write_json(status_path, status)
            raise SystemExit(child.returncode)
        plot_curves(root, args.seed, output)
    baseline_dir = root / "artifacts/ensol_hybrid" if args.seed == 42 else root / "artifacts/ensol_hybrid_ensemble" / f"seed_{args.seed}"
    baseline = json.loads((baseline_dir / f"ensol_seed_{args.seed}_metrics.json").read_text())
    fine = json.loads((output / "finetuning" / f"ensol_seed_{args.seed}_metrics.json").read_text())
    aux = json.loads((output / "pretraining/metrics.json").read_text())
    comparison = {"seed": args.seed, "test_evaluated": False, "aqueous_pretraining": aux,
                  "baseline_no_pretraining": {"best_epoch": baseline["best_epoch"], "validation": baseline["validation"]},
                  "aqueous_transfer": {"best_epoch": fine["best_epoch"], "validation": fine["validation"]},
                  "validation_delta_transfer_minus_baseline": {key: fine["validation"][key]-baseline["validation"][key]
                                                               for key in ("rmse", "mae", "spearman_r", "nll")},
                  "note": "One-seed pilot with additional supervised pretraining; not evidence of a general benefit without replication."}
    write_json(output / "comparison.json", comparison)
    status.update(stage="complete", completed_epoch=30, best_epoch=fine["best_epoch"], validation=fine["validation"])
    status.pop("pid", None)
    write_json(status_path, status)
    plot_curves(root, args.seed, output)
    print(json.dumps(comparison, indent=2), flush=True)


if __name__ == "__main__":
    main()
