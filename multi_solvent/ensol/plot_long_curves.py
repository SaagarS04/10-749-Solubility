"""Matched end-of-epoch training/validation losses for extended runs."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    root = Path("artifacts/ensol_long")
    rows = [("original", "Original EnSol"), ("sandwich", "GNN → attention → GNN"),
            ("early", "Attention → GNN → GNN")]
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
    any_data = False
    for i, (name, label) in enumerate(rows):
        path = root / name / "ensol_seed_42_history.json"
        history = []
        if path.exists():
            try: history = json.loads(path.read_text())
            except json.JSONDecodeError: pass
        any_data |= bool(history)
        for j, metric in enumerate(("nll", "rmse")):
            ax = axes[i, j]
            for key, legend, style, color in (("train_evaluation", "Training", "-", "#0072B2"),
                                               ("validation", "Validation", "--", "#D55E00")):
                available = [row for row in history if metric in row.get(key, {})]
                ax.plot([row["epoch"] for row in available], [row[key][metric] for row in available],
                        style, color=color, label=legend, linewidth=1.8)
            ax.axvline(10, color="gray", linestyle=":", alpha=.6)
            ax.set_title(f"{label}: {'negative log likelihood' if metric == 'nll' else 'RMSE'} ↓", fontsize=11)
            ax.set_xlim(1, 30)
            ax.grid(alpha=.2)
            ax.legend(frameon=False, fontsize=9)
            if i == 2: ax.set_xlabel("Total epoch")
    fig.suptitle("Extended EnSol runs — matched training and validation metrics", fontsize=15)
    fig.text(.5,.015,"Solid: training; dashed: validation. Vertical line: original 10-epoch budget.\n"
             "Endpoint losses are reconstructed at epoch 10; missing historical losses are left unplotted. Training NLL uses a fixed model after each epoch.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.96))
    if any_data:
        fig.savefig("outputs/ensol_long_learning_curves.png", dpi=160)
        fig.savefig("outputs/ensol_long_learning_curves.svg")
    plt.close(fig)

    # The extended histories already include epochs 1–10; do not append those
    # epochs a second time. Online training NLL is recorded for all 30 epochs,
    # unlike fixed-model end-of-epoch training evaluations introduced later.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    colors = ("#0072B2", "#D55E00", "#009E73")
    for (name, label), color in zip(rows, colors):
        path = root / name / "ensol_seed_42_history.json"
        if not path.exists():
            continue
        history = json.loads(path.read_text())
        epochs = [r["epoch"] for r in history]
        assert epochs == list(range(1, len(history) + 1)), path
        initial_path = (Path("artifacts/ensol") if name == "original" else
                        Path("artifacts/ensol_stacked") / name) / "ensol_seed_42_history.json"
        initial = json.loads(initial_path.read_text())
        for old, extended in zip(initial, history):
            assert old["epoch"] == extended["epoch"]
            assert old["train_nll"] == extended["train_nll"]
            assert old["validation"]["rmse"] == extended["validation"]["rmse"]
        series = ([r["train_nll"] for r in history],
                  [r["validation"]["rmse"] for r in history],
                  [r["validation"]["spearman_r"] for r in history])
        for ax, values in zip(axes, series):
            ax.plot(epochs, values, color=color, linewidth=1.8, label=label)
    for ax, title, ylabel in zip(axes,
            ("Training loss", "Validation error", "Validation ranking"),
            ("Online training NLL (lower is better)", "RMSE (logS units; lower is better)",
             "Spearman correlation (higher is better)")):
        ax.axvline(10, color="gray", linestyle=":", alpha=.7)
        ax.set(title=title, xlabel="Total epoch", ylabel=ylabel, xlim=(1, 30))
        ax.grid(alpha=.2)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Full EnSol training runs: epochs 1–30 (seed 42)", fontsize=15)
    fig.text(.5, .025, "Dotted line: initial 10-epoch budget. Training NLL is averaged during optimization; "
             "validation metrics use the fixed model after each epoch.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.93))
    fig.savefig("outputs/ensol_full_training_curves.png", dpi=180)
    fig.savefig("outputs/ensol_full_training_curves.svg")
    plt.close(fig)


if __name__ == "__main__": main()
