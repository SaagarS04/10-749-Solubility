"""Resumable validation-only descriptor pilot, with live learning curves."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def update_plot(root, output):
    path = output / "ensol_seed_42_history.json"
    if not path.exists():
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    history = json.loads(path.read_text())
    reference_path = root / "artifacts/ensol_long/original/ensol_seed_42_history.json"
    reference = json.loads(reference_path.read_text()) if reference_path.exists() else []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for records, label, color in ((history, "Descriptor + EnSol", "tab:blue"),
                                  (reference, "Original EnSol", "tab:orange")):
        for axis, metric in zip(axes, ("rmse", "spearman_r")):
            axis.plot([r["epoch"] for r in records],
                      [r["validation"][metric] for r in records], label=label, color=color, marker=".")
            if metric == "rmse":
                train = [r for r in records if "train_evaluation" in r]
                axis.plot([r["epoch"] for r in train], [r["train_evaluation"][metric] for r in train],
                          color=color, linestyle="--", marker=".", alpha=.65, label=label + " training")
    axes[0].set_ylabel("RMSE (logS units)")
    axes[1].set_ylabel("Validation Spearman correlation")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    fig.tight_layout()
    destination = root / "outputs/ensol_hybrid_learning_curves.png"
    temporary = destination.with_suffix(".tmp.png")
    fig.savefig(temporary, dpi=180)
    os.replace(temporary, destination)
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    output = root / "artifacts/ensol_hybrid"
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "experiment_status.json"
    command = [sys.executable, "-u", "-m", "ensol.train", "--descriptor-hybrid",
               "--validation-only", "--epochs", "30", "--seed", "42", "--cpu-threads", "6",
               "--device", "cpu", "--log-training-evaluation", "--output-dir", str(output)]
    (output / "command.json").write_text(json.dumps(command, indent=2))
    child = subprocess.Popen(command, cwd=root)
    status = {"stage": "training", "pid": child.pid, "runner_pid": os.getpid(),
              "seed": 42, "target_epoch": 30, "test_evaluated": False}
    status_path.write_text(json.dumps(status, indent=2))
    previous = None
    while child.poll() is None:
        history_path = output / "ensol_seed_42_history.json"
        if history_path.exists() and history_path.stat().st_mtime_ns != previous:
            previous = history_path.stat().st_mtime_ns
            update_plot(root, output)
            history = json.loads(history_path.read_text())
            status.update(completed_epoch=history[-1]["epoch"], validation=history[-1]["validation"])
            status_path.write_text(json.dumps(status, indent=2))
        time.sleep(20)
    code = child.returncode
    update_plot(root, output)
    if code == 0:
        hybrid = json.loads((output / "ensol_seed_42_metrics.json").read_text())
        original = json.loads((root / "artifacts/ensol_long/original/ensol_seed_42_metrics.json").read_text())
        comparison = {"hybrid": {"best_epoch": hybrid["best_epoch"], "validation": hybrid["validation"]},
                      "original": {"best_epoch": original["best_epoch"], "validation": original["validation"]},
                      "selection": "Best validation Spearman; seed 42 pilot; no new test evaluation"}
        (output / "comparison.json").write_text(json.dumps(comparison, indent=2))
        status.update(stage="complete", completed_epoch=30, best_epoch=hybrid["best_epoch"])
    else:
        status.update(stage="failed", returncode=code)
    status_path.write_text(json.dumps(status, indent=2))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
