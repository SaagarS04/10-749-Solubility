"""Plot seed-42 learning curves for original EnSol and the two-block pilots."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def main():
    runs = [
        ("Original EnSol", Path("artifacts/ensol"), "#222222"),
        ("GNN → attention → GNN", Path("artifacts/ensol_stacked/sandwich"), "#0072B2"),
        ("Attention → GNN → GNN", Path("artifacts/ensol_stacked/early"), "#D55E00"),
    ]
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharex=True)
    panels = [("Training negative log likelihood ↓", None, "train_nll"),
              ("Validation RMSE ↓", "validation", "rmse"),
              ("Validation Spearman ↑", "validation", "spearman_r")]
    for name, directory, color in runs:
        history = json.loads((directory / "ensol_seed_42_history.json").read_text())
        chosen = max(history, key=lambda row: row["validation"]["spearman_r"])
        epochs = [row["epoch"] for row in history]
        for axis, (title, parent, metric) in zip(axes, panels):
            values = [row[parent][metric] if parent else row[metric] for row in history]
            axis.plot(epochs, values, color=color, marker="o", markersize=4, linewidth=2, label=name)
            value = chosen[parent][metric] if parent else chosen[metric]
            axis.scatter([chosen["epoch"]], [value], color=color, marker="*", s=160,
                         edgecolors="white", linewidths=0.6, zorder=5)
            axis.set_title(title, fontsize=12, pad=12)
            axis.set_xlabel("Epoch")
            axis.grid(alpha=0.2)
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            axis.set_xlim(0.7, 10.3)
    axes[0].set_ylabel("Mean NLL (can be negative)")
    axes[1].set_ylabel("log₁₀ solubility units")
    axes[2].set_ylabel("Rank correlation")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.92), ncol=3, frameon=False)
    figure.suptitle("EnSol learning curves — same frozen split, seed 42", fontsize=15, y=0.99)
    figure.text(0.5, 0.015,
        "Stars mark the checkpoint selected by highest validation Spearman: original epoch 8; GNN–attention–GNN epoch 6; attention-first control epoch 10.\n"
        "Training NLL and validation RMSE measure different objectives; validation predictions use the Gaussian-mixture mean.",
        ha="center", va="bottom", fontsize=9)
    figure.tight_layout(rect=(0, 0.11, 1, 0.84))
    output = Path("outputs/ensol_stacked_learning_curves")
    figure.savefig(output.with_suffix(".png"), dpi=200, facecolor="white")
    figure.savefig(output.with_suffix(".svg"), facecolor="white")
    plt.close(figure)
    print(output.with_suffix(".png"))


if __name__ == "__main__":
    main()
