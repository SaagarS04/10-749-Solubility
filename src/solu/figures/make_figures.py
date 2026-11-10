"""Stage 8 - figures F1-F8 (vector PDF for the report + 300-dpi PNG for slides) from results/ only.

Conventions: one colour per model everywhere (configs/figures.yaml), colourblind-safe palette in fixed order,
labelled axes with units, no in-figure titles (captions carry them), recessive grid, thin marks, legends for
>= 2 series, direct labels where they help. Figures whose inputs are missing are skipped with a note.

    python src/solu/figures/make_figures.py [--only F2 F3]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from solu.analysis.metrics import is_valid, load_preds  # noqa: E402
from solu.baselines import common  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CFG = yaml.safe_load((ROOT / "configs" / "figures.yaml").read_text(encoding="utf-8"))
COL, INK, LAB, LAY = CFG["colors"], CFG["ink"], CFG["labels"], CFG["layout"]
W = LAY["text_width_in"]

plt.rcParams.update({
    "font.size": LAY["font_size"], "axes.labelsize": LAY["font_size"], "legend.fontsize": LAY["font_size"] - 1,
    "xtick.labelsize": LAY["font_size"] - 1, "ytick.labelsize": LAY["font_size"] - 1, "axes.titlesize": LAY["font_size"],
    "lines.linewidth": LAY["line_width"], "lines.markersize": LAY["marker_size"], "axes.edgecolor": INK["axis"],
    "axes.labelcolor": INK["primary"], "xtick.color": INK["secondary"], "ytick.color": INK["secondary"], "grid.color": INK["grid"],
    "grid.linewidth": 0.6, "axes.grid": True, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "font.family": "sans-serif", "pdf.fonttype": 42, "savefig.bbox": "tight",
})


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png", dpi=LAY["dpi_png"])
    plt.close(fig)
    print(f"  wrote figures/{name}.pdf|png")


def label(model):
    return LAB.get(model, model)


def summary():
    return json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))


def main_mae(model, split, population="own_valid"):
    table = pd.read_csv(RESULTS / "main_table.csv")
    row = table[(table["model"] == model) & (table["split"] == split) & (table["population"] == population)]
    return (float(row["mae_mean"].iloc[0]), float(row["mae_std"].iloc[0])) if len(row) else (np.nan, np.nan)


def reference_lines(ax, models, split="scaffold", xpos=0.995):
    """Dashed, direct-labelled horizontal references (baselines + noise floor); muted so the series stay primary."""
    for m in models:
        mae, _ = main_mae(m, split)
        if np.isfinite(mae):
            ax.axhline(mae, color=COL["reference_line"], linestyle=(0, (4, 3)), linewidth=0.9, zorder=1)
            ax.text(xpos, mae, label(m), color=INK["secondary"], fontsize=LAY["font_size"] - 2, ha="right", va="bottom", transform=ax.get_yaxis_transform())
    floor = summary()["noise_floor"]["value"]
    ax.axhline(floor, color=COL["noise_floor"], linestyle=":", linewidth=1.0, zorder=1)
    ax.text(xpos, floor, "noise floor", color=INK["muted"], fontsize=LAY["font_size"] - 2, ha="right", va="bottom", transform=ax.get_yaxis_transform())


# ----------------------------------------------------------------------------- F1 pipeline schematic
def f1():
    fig, ax = plt.subplots(figsize=(W, 2.3))
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)

    def box(x, y, w, h, text, color=INK["axis"], face="white"):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=face, edgecolor=color, linewidth=1.0, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=LAY["font_size"] - 1, zorder=3)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK["secondary"], linewidth=0.9))

    box(0.2, 1.5, 1.6, 1.0, "molecule\nSMILES / name")
    box(2.4, 2.6, 2.6, 1.0, "Qwen3 (0.6B-4B)\nSMILES or name", COL["probe_qwen3-4b_smiles_best"])
    box(2.4, 1.2, 2.6, 1.0, "MolFormer-XL\nSMILES", COL["probe_molformer_smiles_best"])
    box(2.4, 0.0, 2.6, 0.9, "baselines: GC, ESOL,\nECFP, GINE, Chemprop", COL["gc_expanded"])
    box(5.6, 1.9, 2.0, 1.0, "per-layer pooled\nlatents (L x d)")
    box(8.1, 2.6, 1.7, 0.9, "ridge / MLP\nprobes")
    box(8.1, 1.3, 1.7, 0.9, "LoRA at the\nbest layer")
    box(8.1, 0.0, 1.7, 0.9, "logS\n(mol/L)")
    for y in (3.1, 1.7):
        arrow(1.8, 2.0, 2.4, y)
    arrow(1.8, 2.0, 2.4, 0.45)
    arrow(5.0, 3.1, 5.6, 2.5)
    arrow(5.0, 1.7, 5.6, 2.3)
    arrow(7.6, 2.4, 8.1, 3.0)
    arrow(7.6, 2.4, 8.1, 1.75)
    arrow(5.0, 0.45, 8.1, 0.45)
    arrow(8.95, 2.6, 8.95, 0.9)
    arrow(8.95, 1.3, 8.95, 0.9)
    save(fig, "F1_pipeline")


# ----------------------------------------------------------------------------- F2 layer sweep
def f2():
    lw = pd.read_csv(RESULTS / "probes_layerwise.csv")
    best = json.loads((RESULTS / "best_layers.json").read_text(encoding="utf-8"))
    ridge = lw[(lw["probe"] == "ridge") & (lw["split"] == "scaffold")]

    def curve(ax, model, inp, pool, color, name, marker="o"):
        sub = ridge[(ridge["model"] == model) & (ridge["input"] == inp) & (ridge["pool"] == pool)]
        if sub.empty:
            return
        g = sub.groupby("layer").agg(frac=("layer_frac", "first"), mae=("mae", "mean"), std=("mae", "std")).reset_index()
        ax.plot(g["frac"], g["mae"], color=color, label=name, zorder=3)
        ax.fill_between(g["frac"], g["mae"] - g["std"], g["mae"] + g["std"], color=color, alpha=0.15, linewidth=0, zorder=2)
        key = f"{model}_{inp}" + ("_last" if pool == "last" else "")
        if key in best:
            b = best[key]["best_layer"]
            row = g[g["layer"] == b].iloc[0]
            ax.plot(row["frac"], row["mae"], marker=marker, color=color, markeredgecolor="white", markeredgewidth=0.8, markersize=LAY["marker_size"] + 2, zorder=4)

    fig, axes = plt.subplots(1, 2, figsize=(W, 2.6), sharey=True)
    ax = axes[0]
    curve(ax, "qwen3-4b", "smiles", "mean", COL["probe_qwen3-4b_smiles_best"], "Qwen3-4B (SMILES)")
    curve(ax, "qwen3-4b", "name", "mean", COL["probe_qwen3-4b_name_best"], "Qwen3-4B (name)")
    curve(ax, "molformer", "smiles", "mean", COL["probe_molformer_smiles_best"], "MolFormer")
    curve(ax, "molformer-random", "smiles", "mean", COL["probe_molformer-random_smiles_best"], "MolFormer, random weights")
    reference_lines(ax, ["gc_expanded", "chemprop", "ecfp_ridge"])
    ax.set_xlabel("relative depth (layer / n layers)")
    ax.set_ylabel("scaffold-split test MAE (log10 mol/L)")
    ax.legend(loc="upper right", ncol=1)
    ax.text(0.02, 0.98, "(a)", transform=ax.transAxes, va="top", fontweight="bold")
    ax = axes[1]
    for name, size in (("qwen3-0.6b", "0.6B"), ("qwen3-1.7b", "1.7B"), ("qwen3-4b", "4B")):
        curve(ax, name, "smiles", "mean", COL[name], f"Qwen3-{size} (SMILES)", marker="s")
    reference_lines(ax, ["gc_expanded", "chemprop", "ecfp_ridge"])
    ax.set_xlabel("relative depth (layer / n layers)")
    ax.legend(loc="upper right")
    ax.text(0.02, 0.98, "(b)", transform=ax.transAxes, va="top", fontweight="bold")
    save(fig, "F2_layer_sweep")


# ----------------------------------------------------------------------------- F3 random vs scaffold
def f3():
    table = pd.read_csv(RESULTS / "h3_delta.csv")
    keep = [m for m in ("probe_qwen3-4b_smiles_best", "probe_qwen3-4b_name_best", "probe_molformer_smiles_best", "probe_molformer-random_smiles_best",
                        "probe_molformer-gse_smiles_best", "gc_expanded", "gc_element", "chemprop", "gnn", "ecfp_ridge", "esol_refit", "esol_frozen", "lora_r4", "lora_r16", "headonly", "lora_r16_molformer", "mean") if m in set(table["model"])]
    table = table[table["model"].isin(keep)].sort_values("delta")
    fig, ax = plt.subplots(figsize=(W, 0.28 * len(table) + 0.8))
    y = np.arange(len(table))
    for i, row in enumerate(table.itertuples()):
        color = COL.get(row.model, INK["secondary"])
        ax.plot([row.mae_random, row.mae_scaffold], [i, i], color=color, linewidth=1.2, zorder=2)
        ax.plot(row.mae_random, i, marker="o", markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.2, zorder=3)
        ax.plot(row.mae_scaffold, i, marker="o", color=color, zorder=3)
        ax.text(max(row.mae_random, row.mae_scaffold) + 0.03, i, f"Δ = {row.delta:+.2f} [{row.ci_low:+.2f}, {row.ci_high:+.2f}]", va="center", fontsize=LAY["font_size"] - 2, color=INK["secondary"])
    ax.set_yticks(y)
    ax.set_yticklabels([label(m) for m in table["model"]])
    ax.set_xlabel("test MAE (log10 mol/L); open = random split, filled = scaffold split")
    ax.set_xlim(right=ax.get_xlim()[1] + 0.45)
    ax.grid(axis="y", visible=False)
    save(fig, "F3_random_vs_scaffold")


# ----------------------------------------------------------------------------- F4 learning curves
def f4():
    lc = pd.read_csv(RESULTS / "h4_learning_curves.csv")
    fig, ax = plt.subplots(figsize=(W * 0.62, 2.6))
    order = ["probe_qwen3-4b_smiles", "probe_molformer_smiles", "gc_expanded", "chemprop", "ecfp_ridge", "gnn"]
    for m in order:
        sub = lc[lc["model"] == m].sort_values("fraction")
        if sub.empty:
            continue
        key = m + "_best" if m.startswith("probe_") else m
        ax.plot(sub["fraction"] * 100, sub["mae"], marker="o", color=COL[key], label=label(key), zorder=3)
        ax.fill_between(sub["fraction"] * 100, sub["mae"] - sub["mae_std"].fillna(0), sub["mae"] + sub["mae_std"].fillna(0), color=COL[key], alpha=0.15, linewidth=0)
    ax.set_xscale("log")
    ax.set_xticks([1, 5, 10, 25, 50, 100])
    ax.set_xticklabels(["1", "5", "10", "25", "50", "100"])
    ax.set_xlabel("training fraction (%), scaffold split")
    ax.set_ylabel("test MAE (log10 mol/L)")
    ax.legend(loc="upper right")
    save(fig, "F4_learning_curves")


# ----------------------------------------------------------------------------- F5 name vs SMILES
def f5():
    h2 = json.loads((RESULTS / "h2_name_vs_smiles.json").read_text(encoding="utf-8"))
    if "source_breakdown" not in h2:
        print("  F5 skipped (H2 missing)")
        return
    models = ["probe_qwen3-4b_smiles_best", "probe_qwen3-4b_name_best", "probe_molformer_smiles_best"]
    groups = ["AqSolDB", "BigSolDB_only"]
    fig, ax = plt.subplots(figsize=(W * 0.6, 2.4))
    width = 0.25
    for j, m in enumerate(models):
        vals = [h2["source_breakdown"][m][g] for g in groups]
        x = np.arange(len(groups)) + (j - 1) * width
        ax.bar(x, vals, width * 0.92, color=COL[m], label=label(m), zorder=3)
        for xi, v in zip(x, vals):
            ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=LAY["font_size"] - 2, color=INK["secondary"])
    ns = h2["source_breakdown"][models[0]]["n"]
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels([f"AqSolDB-sourced\n(n = {ns['AqSolDB']:,})", f"BigSolDB-only\n(n = {ns['BigSolDB_only']:,})"])
    ax.set_ylabel("scaffold-split MAE (log10 mol/L)")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 1.45 * max(h2["source_breakdown"][m][g] for m in models for g in groups))  # headroom for the legend
    ax.legend(loc="upper left", ncol=1)
    save(fig, "F5_name_vs_smiles")


# ----------------------------------------------------------------------------- F6 parity plots
def f6():
    candidates = ["gc_expanded", "probe_qwen3-4b_smiles_best", "lora_r16", "lora_r16_molformer", "chemprop", "probe_molformer_smiles_best", "lora_r4"]
    present = [m for m in candidates if not load_preds(m, "scaffold").empty][:4]
    if len(present) < 2:
        print("  F6 skipped")
        return
    cmap = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#2a78d6", "#0d366b"])
    fig, axes = plt.subplots(2, 2, figsize=(W, W), sharex=True, sharey=True)
    for ax, m in zip(axes.ravel(), present):
        p = load_preds(m, "scaffold")
        valid = is_valid(p["y_pred"])
        x, y = p["y_true"].to_numpy()[valid], p["y_pred"].to_numpy()[valid]
        ax.hexbin(x, y, gridsize=45, cmap=cmap, mincnt=1, bins="log", linewidths=0.1, extent=(-13.5, 3, -13.5, 3))
        ax.plot([-13.5, 3], [-13.5, 3], color=INK["secondary"], linewidth=0.8)
        ax.fill_between([-13.5, 3], [-14.5, 2], [-12.5, 4], color=INK["muted"], alpha=0.12, linewidth=0)
        mae = np.mean(np.abs(y - x))
        ax.text(0.03, 0.97, f"{label(m)}\nMAE {mae:.2f}, n = {valid.sum():,}", transform=ax.transAxes, va="top", fontsize=LAY["font_size"] - 1)
        ax.set_xlim(-13.5, 3)
        ax.set_ylim(-13.5, 3)
        ax.set_aspect("equal")
    for ax in axes[1]:
        ax.set_xlabel("measured logS (mol/L)")
    for ax in axes[:, 0]:
        ax.set_ylabel("predicted logS (mol/L)")
    save(fig, "F6_parity")


# ----------------------------------------------------------------------------- F7 error vs size
def f7():
    table = pd.read_csv(RESULTS / "size_analysis.csv")
    fig, ax = plt.subplots(figsize=(W * 0.62, 2.6))
    bins = ["<=10", "11-17", "18-25", "26-35", ">35"]
    for m in ["probe_qwen3-4b_smiles_best", "probe_molformer_smiles_best", "gc_expanded", "chemprop", "ecfp_ridge", "gnn"]:
        sub = table[table["model"] == m].set_index("bin").reindex(bins)
        if sub["mae"].isna().all():
            continue
        ax.plot(range(len(bins)), sub["mae"], marker="o", color=COL[m], label=label(m), zorder=3)
    counts = table[table["model"] == table["model"].iloc[0]].set_index("bin").reindex(bins)["n"]
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels([f"{b}\n(n={int(c):,})" for b, c in zip(bins, counts)])
    ax.set_xlabel("heavy atoms, scaffold-split test molecules")
    ax.set_ylabel("MAE (log10 mol/L)")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, lo + (hi - lo) * 1.35)  # headroom so the legend does not cover the small-molecule points
    ax.legend(loc="upper left", ncol=2)
    save(fig, "F7_error_vs_size")


# ----------------------------------------------------------------------------- F8 probe selectivity
def f8():
    lw = pd.read_csv(RESULTS / "probes_layerwise.csv")
    best = json.loads((RESULTS / "best_layers.json").read_text(encoding="utf-8"))
    rows = []
    for key, entry in best.items():
        model, inp = key.split("_")[0], key.split("_")[1]
        pool = "last" if key.endswith("_last") else "mean"
        sub = lw[(lw["model"] == model) & (lw["input"] == inp) & (lw["pool"] == pool) & (lw["split"] == "scaffold") & (lw["layer"] == entry["best_layer"])]
        real = sub[sub["probe"] == "ridge"]["mae"].mean()
        perm = sub[sub["probe"] == "ridge_permuted"]["mae"].mean()
        if np.isfinite(real) and np.isfinite(perm):
            rows.append(dict(key=key, real=real, perm=perm))
    if not rows:
        print("  F8 skipped")
        return
    table = pd.DataFrame(rows).sort_values("real")
    fig, ax = plt.subplots(figsize=(W * 0.7, 0.32 * len(table) + 0.8))
    y = np.arange(len(table))
    ax.barh(y + 0.18, table["perm"], 0.34, color=INK["axis"], label="permuted labels (control task)", zorder=3)
    ax.barh(y - 0.18, table["real"], 0.34, color=COL["probe_qwen3-4b_smiles_best"], label="real labels", zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([label(f"probe_{k}_best") if f"probe_{k}_best" in LAB else k for k in table["key"]])
    ax.set_xlabel("scaffold-split MAE at the best layer (log10 mol/L)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    save(fig, "F8_selectivity")


# ----------------------------------------------------------------------------- F9 physics ablation
def f9():
    """The four physics arms. Does the GSE residual buy anything beyond the logP term inside it?

    Arms are identified by their row label, so colour is secondary; the dashed line is the
    lambda_M = lambda_G = 0 ablation, which is the reference every other arm is judged against.
    """
    table = pd.read_csv(RESULTS / "physics_ablation.csv")
    order = ["plain", "logp_only", "gdb_gse", "bradley_gse"]
    key = {"plain": "probe_molformer_smiles_best", "logp_only": "probe_molformer-gdblogp_smiles_best",
           "gdb_gse": "probe_molformer-gdb_smiles_best", "bradley_gse": "probe_molformer-gse_smiles_best"}
    name = {"plain": "MolFormer, unadapted", "logp_only": "+ logP auxiliary only (ablation)",
            "gdb_gse": "+ GSE, Joback melting points", "bradley_gse": "+ GSE, measured melting points"}
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.75), sharey=True)
    for panel, (ax, split) in enumerate(zip(axes, ("scaffold", "random"))):
        sub = table[table["split"] == split].set_index("arm")
        if sub.empty:
            continue
        ax.axvline(sub.loc["logp_only", "mae_mean"], color=COL["reference_line"], linestyle=(0, (4, 3)),
                   linewidth=0.9, zorder=1)
        for i, arm in enumerate(order):
            if arm not in sub.index:
                continue
            row, color = sub.loc[arm], COL[key[arm]]
            ax.errorbar(row["mae_mean"], i, xerr=row["fold_std"], color=color, ecolor=color, elinewidth=1.0,
                        capsize=2, marker="o", markersize=LAY["marker_size"] + 1, markeredgecolor="white",
                        markeredgewidth=0.8, zorder=3)
            ax.annotate(f"{row['mae_mean']:.3f}", (row["mae_mean"], i), textcoords="offset points",
                        xytext=(0, -11), ha="center", fontsize=LAY["font_size"] - 2, color=INK["secondary"],
                        bbox=dict(facecolor=INK["surface"], edgecolor="none", pad=0.8), zorder=4)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([name[a] for a in order])
        ax.set_ylim(len(order) - 0.4, -0.75)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(f"{split}-split test MAE (log10 mol/L)")
        ax.text(0.02, 0.98, "(a)" if panel == 0 else "(b)", transform=ax.transAxes, va="top", fontweight="bold")
    save(fig, "F9_physics_ablation")


FIGS = dict(F1=f1, F2=f2, F3=f3, F4=f4, F5=f5, F6=f6, F7=f7, F8=f8, F9=f9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", default=None)
    args = parser.parse_args()
    for name, fn in FIGS.items():
        if args.only and name not in args.only:
            continue
        try:
            fn()
        except FileNotFoundError as error:
            print(f"  {name} skipped: missing {Path(str(error).split(': ')[-1]).name}")


if __name__ == "__main__":
    main()
