"""Train fixed seeds 43–45, reuse seed 42, and average held-out predictions."""
from __future__ import annotations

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


SEEDS = (42, 43, 44, 45)


def write_json(path, value):
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(value, indent=2))
    os.replace(temporary, path)


def member_dir(root, seed):
    if seed == 42:
        return root / "artifacts/ensol_hybrid"
    return root / "artifacts/ensol_hybrid_ensemble" / f"seed_{seed}"


def combine_predictions(member_frames, expected, seeds=SEEDS):
    """Match predictions by observation ID, never by file order."""
    expected = expected.sort_values("raw_row_id").reset_index(drop=True)
    if len(member_frames) != len(seeds):
        raise ValueError("Prediction file count differs from the fixed ensemble seed list")
    ids = expected.raw_row_id.to_numpy()
    truth = expected.logS.to_numpy()
    if expected.raw_row_id.duplicated().any():
        raise ValueError("Duplicate test observation IDs")
    aligned = []
    variances = []
    for frame in member_frames:
        frame = frame.sort_values("raw_row_id").reset_index(drop=True)
        if frame.raw_row_id.duplicated().any() or not np.array_equal(frame.raw_row_id.to_numpy(), ids):
            raise ValueError("Member predictions do not match the frozen test rows")
        if not np.allclose(frame.measured_logS.to_numpy(), truth, rtol=1e-6, atol=1e-6):
            raise ValueError("Member test labels differ from the frozen dataset")
        prediction = frame.predicted_logS.to_numpy()
        variance = frame.predictive_variance.to_numpy()
        if not np.isfinite(prediction).all() or not np.isfinite(variance).all() or (variance < 0).any():
            raise ValueError("Invalid member predictions or variances")
        aligned.append(prediction)
        variances.append(variance)
    stacked = np.stack(aligned)
    mean = stacked.mean(axis=0)
    # Variance of an equally weighted mixture of the four predictive models.
    between = stacked.var(axis=0, ddof=0)
    within = np.stack(variances).mean(axis=0)
    result = pd.DataFrame({"raw_row_id": ids, "measured_logS": truth,
                           "predicted_logS": mean, "between_model_std": np.sqrt(between),
                           "predictive_variance": within + between})
    for index, prediction in enumerate(aligned):
        result[f"prediction_seed_{seeds[index]}"] = prediction
    return result


def plot_progress(root, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for seed in SEEDS:
        path = member_dir(root, seed) / f"ensol_seed_{seed}_history.json"
        if not path.exists():
            continue
        try:
            history = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        epochs = [row["epoch"] for row in history]
        for axis, values in zip(axes, ([r["train_nll"] for r in history],
                                      [r["validation"]["rmse"] for r in history],
                                      [r["validation"]["spearman_r"] for r in history])):
            axis.plot(epochs, values, label=f"Seed {seed}", marker=".", markersize=3)
    for axis, label in zip(axes, ("Online training NLL ↓", "Validation RMSE ↓", "Validation Spearman ↑")):
        axis.set(xlabel="Epoch", ylabel=label, xlim=(1, 30))
        axis.grid(alpha=.2)
        axis.legend(fontsize=8, frameon=False)
    fig.suptitle("Descriptor–EnSol ensemble: training progress")
    fig.tight_layout()
    temporary = destination.with_suffix(".tmp.png")
    fig.savefig(temporary, dpi=170)
    os.replace(temporary, destination)
    plt.close(fig)


def summarize(root, output):
    from ensol.train import metrics
    frame = pd.read_csv(root / "data/processed/dataset.csv.gz")
    expected = frame.loc[frame.split.eq("test"), ["raw_row_id", "logS"]]
    members, predictions = [], []
    for seed in SEEDS:
        directory = member_dir(root, seed)
        result = json.loads((directory / f"ensol_seed_{seed}_metrics.json").read_text())
        if "test" not in result or result["config"]["seed"] != seed:
            raise ValueError(f"Incomplete result for seed {seed}")
        for key, required in (("epochs", 30), ("learning_rate", 1e-4), ("batch_size", 32),
                              ("hidden_dim", 256), ("parameter_count", 4058121)):
            if result["config"][key] != required:
                raise ValueError(f"Unexpected member setting: seed {seed}, {key}")
        members.append({"seed": seed, "best_epoch": result["best_epoch"],
                        "validation": result["validation"], "test": result["test"]})
        predictions.append(pd.read_csv(directory / f"ensol_seed_{seed}_test_predictions.csv"))
    combined = combine_predictions(predictions, expected)
    combined.to_csv(output / "test_predictions.csv", index=False)
    scores = metrics(combined.measured_logS.to_numpy(), combined.predicted_logS.to_numpy())
    fastsolv = json.loads((root / "outputs/fastsolv_baseline_metrics.json").read_text())
    variation = {metric: {"mean": float(np.mean([m["test"][metric] for m in members])),
                          "sample_std": float(np.std([m["test"][metric] for m in members], ddof=1))}
                 for metric in ("rmse", "mae", "spearman_r")}
    result = {"seeds": list(SEEDS), "aggregation": "Unweighted mean of four predicted mixture means",
              "checkpoint_selection": "Best validation Spearman within 30 epochs, independently per seed",
              "members": members, "member_variation": variation, "ensemble": scores,
              "fastsolv_four_model_ensemble": fastsolv["ensemble"],
              "comparison_note": "Same frozen solute-disjoint dataset split; training budgets and selection metrics differ.",
              "uncertainty_note": "Mixture-moment variance includes within- and between-model variance; calibration is not established. Ensemble NLL is not computed."}
    write_json(output / "metrics.json", result)
    import matplotlib.pyplot as plt
    fig, axis = plt.subplots(figsize=(6, 6))
    axis.scatter(combined.measured_logS, combined.predicted_logS, s=5, alpha=.15)
    limits = [min(combined.measured_logS.min(), combined.predicted_logS.min()) - .2,
              max(combined.measured_logS.max(), combined.predicted_logS.max()) + .2]
    axis.plot(limits, limits, color="black", lw=1)
    axis.set(xlim=limits, ylim=limits, xlabel="Measured logS (mol/L)", ylabel="Predicted logS (mol/L)",
             title=f"Four-model hybrid ensemble — RMSE {scores['rmse']:.3f}")
    fig.tight_layout()
    fig.savefig(output / "parity.png", dpi=180)
    plt.close(fig)
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    output = root / "artifacts/ensol_hybrid_ensemble"
    output.mkdir(parents=True, exist_ok=True)
    # Hold an OS lock for the lifetime of this runner to prevent duplicate jobs.
    import fcntl
    lock = (output / "runner.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    completed_pilot = member_dir(root, 42)
    pilot = json.loads((completed_pilot / "ensol_seed_42_metrics.json").read_text())
    pilot_history = json.loads((completed_pilot / "ensol_seed_42_history.json").read_text())
    if ("test" not in pilot or pilot_history[-1]["epoch"] != 30
            or pilot["config"]["parameter_count"] != 4058121):
        raise ValueError("Expected the completed, test-evaluated 30-epoch descriptor pilot")
    protocol = {"seeds": list(SEEDS), "epochs": 30, "batch_size": 32, "learning_rate": 1e-4,
                "hidden_dim": 256, "checkpoint_selection": "validation_spearman",
                "aggregation": "equal_weight_predicted_means",
                "input_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                                 for name in ("data/processed/dataset.csv.gz", "data/processed/mordred_2d.csv")}}
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Saved experiment protocol differs from current inputs/settings")
    write_json(protocol_path, protocol)
    status = {"stage": "starting", "runner_pid": os.getpid(), "seeds": list(SEEDS),
              "completed_seeds": [42], "epochs_per_seed": 30}
    status_path = output / "experiment_status.json"
    write_json(status_path, status)
    plot_path = root / "outputs/ensol_hybrid_ensemble_learning_curves.png"
    plot_progress(root, plot_path)
    for seed in SEEDS[1:]:
        directory = member_dir(root, seed)
        directory.mkdir(parents=True, exist_ok=True)
        result_path = directory / f"ensol_seed_{seed}_metrics.json"
        if result_path.exists():
            result = json.loads(result_path.read_text())
            history = json.loads((directory / f"ensol_seed_{seed}_history.json").read_text())
            if "test" in result and history[-1]["epoch"] == 30:
                status["completed_seeds"].append(seed)
                continue
        if shutil.disk_usage(root).free < 220 * 1024**2:
            status.update(stage="failed", reason="Less than 220 MiB free for atomic checkpoint writes")
            write_json(status_path, status)
            raise RuntimeError(status["reason"])
        command = [sys.executable, "-u", "-m", "ensol.train", "--descriptor-hybrid",
                   "--epochs", "30", "--seed", str(seed), "--cpu-threads", "6", "--device", "cpu",
                   "--log-training-evaluation", "--output-dir", str(directory)]
        write_json(directory / "command.json", command)
        print(f"Starting hybrid seed {seed}: 30 epochs, validation-selected checkpoint", flush=True)
        with (directory / "training.log").open("a") as log:
            child = subprocess.Popen(command, cwd=root, stdout=log, stderr=subprocess.STDOUT)
            status.update(stage="training", seed=seed, pid=child.pid, completed_epoch=0)
            status.pop("validation", None)
            write_json(status_path, status)
            previous = None
            while child.poll() is None:
                history_path = directory / f"ensol_seed_{seed}_history.json"
                if history_path.exists() and history_path.stat().st_mtime_ns != previous:
                    try:
                        history = json.loads(history_path.read_text())
                    except json.JSONDecodeError:
                        time.sleep(2)
                        continue
                    previous = history_path.stat().st_mtime_ns
                    status.update(completed_epoch=history[-1]["epoch"], validation=history[-1]["validation"])
                    write_json(status_path, status)
                    plot_progress(root, plot_path)
                    print(json.dumps({"seed": seed, "epoch": history[-1]["epoch"],
                                      "validation": history[-1]["validation"]}), flush=True)
                time.sleep(20)
        if child.returncode:
            status.update(stage="failed", returncode=child.returncode)
            write_json(status_path, status)
            raise SystemExit(child.returncode)
        status["completed_seeds"].append(seed)
        write_json(status_path, status)
    status.update(stage="evaluating_ensemble")
    write_json(status_path, status)
    result = summarize(root, output)
    plot_progress(root, plot_path)
    status.update(stage="complete", completed_epoch=30, ensemble=result["ensemble"])
    status.pop("pid", None)
    write_json(status_path, status)


if __name__ == "__main__":
    main()
