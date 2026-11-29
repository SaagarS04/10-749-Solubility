"""Render the multi-solvent appendix figures from its checked-in result snapshot."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPORT = Path(__file__).resolve().parent
DATA = REPORT / "multi_solvent_data"
OUTPUT = REPORT.parent / "figures/multi_solvent"
BLUE, TEAL, ORANGE, PURPLE = "#266198", "#087d70", "#be612a", "#785294"
SCRATCH, AQUEOUS, SOLVATION, FASTSOLV = BLUE, PURPLE, TEAL, ORANGE


def finish(fig, name):
    fig.savefig(OUTPUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def labels(ax, x, y, title):
    ax.set(xlabel=x, ylabel=y, title=title)
    ax.grid(True, axis="y", color="#dce4ea", linewidth=0.7)
    ax.set_axisbelow(True)


def internal():
    frame = pd.read_csv(DATA / "internal_predictions.csv.gz")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75), layout="constrained", sharex=True, sharey=True)
    for ax, model, name in zip(axes, ["FastSolv", "EnSol from scratch", "Solvation pretraining"],
                               ["FastSolv", "EnSol from scratch", "Solvation-pretrained EnSol"]):
        error = np.sqrt(np.mean((frame[model] - frame.logS)**2))
        ax.hexbin(frame.logS, frame[model], gridsize=39, extent=(-8.2, 3, -8.2, 3), bins="log",
                  mincnt=1, cmap="Blues", linewidths=0, rasterized=True)
        ax.plot([-8.2, 3], [-8.2, 3], color="#243947", linewidth=0.8, linestyle="--")
        ax.set(xlabel="Measured log S", title=f"{name}\nRMSE {error:.3f}", xlim=(-8.2, 3), ylim=(-8.2, 3))
        ax.set_aspect("equal")
    axes[0].set_ylabel("Predicted log S")
    finish(fig, "MS1_internal_parity")


def scaling():
    graph = pd.read_csv(DATA / "ensol_scaling.csv")
    dense = pd.read_csv(DATA / "fastsolv_scaling.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.65), layout="constrained")
    ax.plot(graph.solutes, graph.min_validation_rmse, "o-", color=TEAL)
    ax.set_xticks(graph.solutes)
    labels(ax, "Unique training solutes", "Validation RMSE (log S)", "EnSol training-solute curve")
    for metric, color, name in [("bigsoldb_test_rmse", BLUE, "BigSolDB test"), ("leeds_rmse", ORANGE, "Leeds")]:
        bx.plot(dense.training_experiments, dense[metric], "o-", color=color, label=name)
    bx.set_xticks(dense.training_experiments, ["500", "2k", "5k", "11.3k"])
    bx.legend(frameon=False)
    labels(bx, "Training experiments", "Test RMSE (log S)", "FastSolv experiment-count curve")
    finish(fig, "MS2_data_scaling")


def external():
    frame = pd.read_csv(DATA / "external.csv")
    names = ["Full", "Training excluded", "All BigSolDB excluded", "Training + solvation excluded", "Original strict"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.65), layout="constrained", sharey=True)
    for ax, benchmark in zip(axes, ["SolProp nonaqueous", "Leeds"]):
        rows = frame[frame.benchmark.eq(benchmark)]
        assert len(rows) == len(names)
        for column, color, marker, offset, name in [
            ("ensol_from_scratch", SCRATCH, "o", -0.16, "EnSol from scratch"),
            ("ensol", SOLVATION, "^", 0, "Solvation-pretrained EnSol"),
            ("fastsolv", FASTSOLV, "s", 0.16, "FastSolv"),
        ]:
            ax.scatter(rows[column], np.arange(len(rows)) + offset, s=25, marker=marker, color=color, label=name)
        ax.set_yticks(range(len(names)), names)
        ax.set(xlabel="RMSE (log S)", title=benchmark)
        ax.grid(True, axis="y", color="#dce4ea", linewidth=0.7)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.16, .79)
    axes[1].set_xlim(.79, .98)
    axes[1].legend(loc="lower left", bbox_to_anchor=(0, -0.56), frameon=False)
    finish(fig, "MS3_external_filters")


def solvent():
    frame = pd.read_csv(DATA / "solprop_by_solvent.csv")
    pairs = [("ensol_from_scratch", SCRATCH, "From scratch"), ("ensol_aqueous_pretraining", AQUEOUS, "Aqueous pretraining"),
             ("ensol", SOLVATION, "Solvation pretraining"), ("fastsolv", FASTSOLV, "FastSolv")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.85), layout="constrained", sharey=True)
    for ax, title, (scope, rows) in zip(axes, ["Exclude BigSolDB training", "Also exclude both auxiliary datasets"],
                                      frame.groupby("scope", sort=False)):
        data = rows.set_index("solvent").loc[["water", "nonaqueous"]]
        for i, (column, color, name) in enumerate(pairs):
            ax.bar(np.arange(2) + (i - 1.5) * 0.18, data[column], width=0.16, color=color, label=name)
        ax.set_xticks(range(2), [f"Water\n{data.iloc[0].rows:,} rows", f"Nonaqueous\n{data.iloc[1].rows:,} rows"])
        labels(ax, "", "RMSE (log S)" if ax is axes[0] else "", title)
    axes[1].legend(frameon=False, fontsize=7.4)
    finish(fig, "MS4_solprop_water")


def matching():
    data = json.loads((DATA / "matching_rules.json").read_text())
    coverage = json.loads((DATA / "repeat_coverage.json").read_text())["within_bigsoldb_test"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.9), layout="constrained")
    for i, key in enumerate(["literal_smiles", "canonical_smiles"]):
        for j, (policy, color, name) in enumerate([("first_pair", BLUE, "First pair"), ("all_pairs", TEAL, "All pairs")]):
            result = data[key]["pooled"][policy]
            x = i + (j - 0.5) * 0.34
            ax.bar(x, result["rmse"], width=0.29, color=color, label=name if i == 0 else None)
            ax.text(x, result["rmse"] + .022, f'{result["pairs"]:,}', ha="center", fontsize=8)
    ax.axhline(.75, color="#667781", linestyle="--", linewidth=1, label="Published 0.750")
    ax.set_ylim(0, .92)
    ax.set_xticks(range(2), ["Literal SMILES", "Canonical SMILES"])
    labels(ax, "", "Pair disagreement RMSE", "Cross-dataset matching")
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    for i, key in enumerate(["exact", "within_1K"]):
        group = coverage[key]
        bars = [(group["pair_rmse"], "#7c91a3", "Measurement difference"),
                (group["ensol"]["matched"]["model_rmse"], SOLVATION, "Pretrained EnSol error"),
                (group["fastsolv"]["matched"]["model_rmse"], FASTSOLV, "FastSolv error")]
        for j, (value, color, name) in enumerate(bars):
            bx.bar(i + (j - 1) * .22, value, width=.19, color=color, label=name if i == 0 else None)
    bx.set_xticks(range(2), ["Exact temperature", "Within 1 K"])
    bx.set_ylim(0, 1.15)
    labels(bx, "", "RMSE (log S)", "Matched BigSolDB test conditions")
    bx.legend(frameon=False, fontsize=7, loc="upper center", ncol=1)
    finish(fig, "MS5_measurement_disagreement")


def pretraining():
    frame = pd.read_csv(DATA / "joint_curves.csv")
    cols = pd.read_csv(DATA / "molformer.csv")
    joint_result = pd.read_csv(DATA / "joint_finetuning.csv").set_index("pretraining")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.8), layout="constrained")
    for (name, rows), color in zip(frame.groupby("arm", sort=False), [BLUE, PURPLE]):
        ax.plot(rows.epoch, rows.solvation_validation_rmse, "o-", color=color, label=name)
    ax.set_yscale("log")
    ax.set_yticks([0.5, 0.6, 0.8, 1.0, 2.0, 3.0], ["0.5", "0.6", "0.8", "1.0", "2.0", "3.0"])
    ax.legend(frameon=False)
    labels(ax, "Auxiliary epoch", "Solvation RMSE (kcal/mol)", "Auxiliary validation (log axis)")
    points = [*cols.validation_rmse, joint_result.loc["joint", "validation_RMSE"]]
    for y, (value, color) in enumerate(zip(points, [BLUE, ORANGE, TEAL, PURPLE])):
        bx.scatter(value, y, s=45, color=color, zorder=3)
        bx.annotate(f"{value:.3f}", (value, y), xytext=(5, 0), textcoords="offset points", va="center")
    bx.set_yticks(range(4), [*cols.arm, "Joint aqueous + solvation"])
    bx.invert_yaxis()
    bx.set_xlim(.783, .860)
    labels(bx, "BigSolDB validation RMSE (log S)", "", "Fine-tuning after pretraining")
    finish(fig, "MS6_transfer_and_fusion")


def architecture():
    frame = pd.read_csv(DATA / "validation_curves.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.8), layout="constrained")
    for (name, rows), color in zip(frame.groupby("model", sort=False), [BLUE, ORANGE, PURPLE, TEAL]):
        ax.plot(rows.epoch, rows.validation_rmse, color=color, label=name)
    labels(ax, "Epoch", "Validation RMSE (log S)", "Depth, attention order and descriptors")
    ax.legend(frameon=False, fontsize=7)
    hybrid = frame[frame.model.eq("Descriptor EnSol")]
    bx.plot(hybrid.epoch, hybrid.validation_rmse, color=TEAL, label="Validation RMSE")
    bx.plot(hybrid.epoch, hybrid.train_rmse, color=BLUE, linestyle="--", label="Training RMSE")
    labels(bx, "Epoch", "RMSE (log S)", "Descriptor EnSol generalization gap")
    bx.legend(frameon=False, fontsize=7)
    finish(fig, "MS7_architecture_curves")


def correlations():
    d = pd.read_csv(DATA / "correlation.csv")
    fig, ax = plt.subplots(figsize=(6.2, 2.5), layout="constrained")
    for i, (column, color, label) in enumerate([
        ("model_model", SOLVATION, "Model vs. model"),
        ("fastsolv_measured", FASTSOLV, "FastSolv vs. measurement"),
        ("ensol_measured", SCRATCH, "EnSol vs. measurement"),
    ]):
        ax.bar(np.arange(len(d)) + (i - 1) * .21, d[column], width=.18, color=color, label=label)
    ax.set_xticks(range(len(d)), [f"{name}\n{n:,} rows" for name, n in zip(d["set"], d["rows"])])
    ax.set_ylim(0, 1.22)
    labels(ax, "", "Pearson r", "Agreement between models and measurements")
    ax.legend(frameon=False, ncol=3, loc="upper center", fontsize=7)
    finish(fig, "MS8_prediction_correlations")


def molformer_bridge():
    aqueous = pd.read_csv(REPORT.parent / "results/h1_layers.csv")
    aqueous = aqueous[aqueous.model.eq("molformer_smiles")].sort_values("layer")
    fusion = pd.read_csv(DATA / "molformer.csv")
    selected = aqueous.loc[aqueous.val_mae_mean.idxmin()]
    assert selected.layer == 6
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.3, 2.38), layout="constrained")
    ax.fill_between(aqueous.layer, aqueous.mae_mean - aqueous.mae_std,
                    aqueous.mae_mean + aqueous.mae_std, color=BLUE, alpha=.15, linewidth=0)
    ax.plot(aqueous.layer, aqueous.mae_mean, color=BLUE)
    ax.scatter(selected.layer, selected.mae_mean, color=TEAL, s=30, zorder=4)
    ax.annotate("Layer 6", (selected.layer, selected.mae_mean), xytext=(0, -13),
                textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks([0, 3, 6, 9, 12])
    labels(ax, "Frozen MolFormer layer", "Scaffold test MAE", "Aqueous ridge probes")
    for y, row, color in zip(range(len(fusion)), fusion.itertuples(), [BLUE, ORANGE, TEAL]):
        bx.scatter(row.validation_rmse, y, color=color, s=36, zorder=3)
        bx.annotate(f"{row.validation_rmse:.4f}", (row.validation_rmse, y), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8)
    bx.set_yticks(range(3), ["No MolFormer", "Late fusion", "Early fusion"])
    bx.set(ylim=(2.5, -.5), xlim=(.787, .819), xticks=[.79, .80, .81])
    labels(bx, "BigSolDB validation RMSE", "", "Multi-solvent EnSol, seed 42")
    finish(fig, "MS9_molformer_bridge")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titleweight": "bold",
                         "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#203645", "text.color": "#203645", "pdf.fonttype": 42})
    for plot in [internal, scaling, external, solvent, matching, pretraining, architecture, correlations, molformer_bridge]:
        plot()


if __name__ == "__main__":
    main()
