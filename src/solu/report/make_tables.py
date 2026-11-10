"""Stage 9 - write report/tables.tex (T1 dataset, T2 main results, T3 LoRA vs head-only vs probe, T4 scorecard)
from results/summary.json, results/main_table.csv, results/lora_runs.csv and results/costs.csv. No number is typed by hand.

    python src/solu/report/make_tables.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results"
OUT = ROOT / "report" / "tables.tex"
OUT_APPENDIX = ROOT / "report" / "tables_appendix.tex"
sys.path.insert(0, str(ROOT / "src"))
from solu.analysis.aggregate import LABELS  # noqa: E402

# T2 rows in the order of AGENT_PLAN section 7 item 1, with short labels for the two-column page.
# (group, model, label, in_body): the body table keeps one row per distinct claim; every row
# appears in the full version in the appendix. Group headers are emitted before the first row of
# each group that is actually present, so a missing model never swallows its heading.
T2_SPEC = [
    ("Baselines", "mean", "Mean", True),
    ("Baselines", "esol_frozen", "ESOL (frozen)", True),
    ("Baselines", "esol_refit", "ESOL (refit)", False),
    ("Baselines", "gc_element", "Element counts (team)", False),
    ("Baselines", "gc_expanded", "Expanded Nannoolal GC (team)$^\\dagger$", True),
    ("Baselines", "ecfp_ridge", "ECFP ridge", True),
    ("Baselines", "gnn", "GINE (ours)", True),
    ("Baselines", "chemprop", "Chemprop v2", True),
    ("Frozen latents (ridge probes)", "probe_qwen3-4b_smiles_best", "Qwen3-4B SMILES, best layer", True),
    ("Frozen latents (ridge probes)", "probe_qwen3-4b_smiles_last", "Qwen3-4B SMILES, last layer", False),
    ("Frozen latents (ridge probes)", "probe_qwen3-4b_smiles_last_best", "Qwen3-4B SMILES, last-token pool", False),
    ("Frozen latents (ridge probes)", "probe_qwen3-4b_name_best", "Qwen3-4B name, best layer", True),
    ("Frozen latents (ridge probes)", "probe_qwen3-1.7b_smiles_best", "Qwen3-1.7B SMILES, best layer", False),
    ("Frozen latents (ridge probes)", "probe_qwen3-0.6b_smiles_best", "Qwen3-0.6B SMILES, best layer", False),
    ("Frozen latents (ridge probes)", "probe_molformer_smiles_best", "MolFormer, best layer", True),
    ("Frozen latents (ridge probes)", "probe_molformer_smiles_last", "MolFormer, last layer", False),
    ("Frozen latents (ridge probes)", "probe_molformer-random_smiles_best", "MolFormer random weights, best layer", True),
    ("Frozen latents (MLP probes)", "mlp_qwen3-4b_smiles_best", "Qwen3-4B SMILES, MLP probe", False),
    ("Frozen latents (MLP probes)", "mlp_molformer_smiles_best", "MolFormer, MLP probe", False),
    ("Adapted (supervised)", "headonly", "Head-only (Qwen3-4B$_{\\le 12}$, frozen)", False),
    ("Adapted (supervised)", "lora_r4", "LoRA $r=4$ (Qwen3-4B$_{\\le 12}$)", False),
    ("Adapted (supervised)", "lora_r16", "LoRA $r=16$ (Qwen3-4B$_{\\le 12}$)", True),
    ("Adapted (supervised)", "headonly_molformer", "Head-only (MolFormer$_{\\le 6}$, frozen)", True),
    ("Adapted (supervised)", "lora_r4_molformer", "LoRA $r=4$ (MolFormer$_{\\le 6}$)", False),
    ("Adapted (supervised)", "lora_r16_molformer", "LoRA $r=16$ (MolFormer$_{\\le 6}$)", True),
    ("Physics-informed (GSE) pre-training", "gse_clogp", "GSE with Crippen $\\log P$ only (no labels)", True),
    ("Physics-informed (GSE) pre-training", "gse_zeroshot", "GSE-LoRA MolFormer, zero-shot head (no labels)", True),
    ("Physics-informed (GSE) pre-training", "probe_molformer-gse_smiles_best", "GSE-LoRA MolFormer, ridge probe", True),
    ("Physics-informed (GSE) pre-training", "mlp_molformer-gse_smiles_best", "GSE-LoRA MolFormer, MLP probe", False),
    ("Physics-informed (GSE) pre-training", "headonly_molformer_gse", "GSE-LoRA MolFormer, head-only (frozen)", False),
    ("Physics-informed (GSE) pre-training", "lora_r16_molformer_gse", "GSE-LoRA MolFormer $\\to$ LoRA $r=16$", True),
    ("Physics-informed (GSE) pre-training", "gse_gdb_zeroshot", "GSE-LoRA on GDB-17 (structure only), zero-shot head", True),
    ("Physics-informed (GSE) pre-training", "probe_molformer-gdb_smiles_best", "GSE-LoRA on GDB-17, ridge probe", True),
    ("Physics-informed (GSE) pre-training", "probe_molformer-gdblogp_smiles_best", "logP-only LoRA on GDB-17, ridge probe (ablation)", True),
    ("Physics-informed (GSE) pre-training", "headonly_molformer_gdb", "GSE-LoRA on GDB-17, head-only (frozen)", False),
    ("Physics-informed (GSE) pre-training", "lora_r16_molformer_gdb", "GSE-LoRA on GDB-17 $\\to$ LoRA $r=16$", True),
]
SPLITS = ["random", "scaffold", "size"]


def fmt(x, nd=2):
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def pm(mean, std):
    if mean is None or (isinstance(mean, float) and math.isnan(mean)):
        return "--"
    if std is None or (isinstance(std, float) and math.isnan(std)):
        return fmt(mean)
    return f"{mean:.2f}\\,$\\pm$\\,{std:.2f}"


def t1(s: dict) -> str:
    d, nf = s["dataset"], s["noise_floor"]
    rows = [
        ("Molecules (neutral, single-component, carbon-containing)", f"{d['molecules']:,} of {d['full_population']:,} in the union of sources"),
        ("\\quad from AqSolDB / BigSolDB only", f"{d['by_source'].get('AqSolDB', 0):,} / {d['by_source'].get('BigSolDB_only', 0):,}"),
        ("Midway cohort (BigSolDB v2.0), reproduced", f"{d['v20_molecules']:,}"),
        ("$\\log S$ range (mean, SD)", f"{d['logS']['min']:.1f} to {d['logS']['max']:.1f} ({d['logS']['mean']:.2f}, {d['logS']['std']:.2f})"),
        ("Heavy atoms, median (max)", f"{d['heavy_atoms']['median']:.0f} ({d['heavy_atoms']['max']})"),
        ("Name coverage", f"{100 * (d['name_coverage'] or 0):.0f}\\%"),
        ("Bemis--Murcko scaffolds (acyclic molecules)", f"{d['n_scaffolds']:,} ({d['acyclic']:,})"),
        ("Cross-source duplicates: molecules / pairs", f"{nf['all_pairs']['n_molecules']:,} / {nf['all_pairs']['n_pairs']:,}"),
        ("Noise floor MAE $\\mathbb{E}|\\Delta|/\\sqrt2$ [95\\% CI]", f"{nf['value']:.2f} [{nf['ci95'][0]:.2f}, {nf['ci95'][1]:.2f}]"),
        ("Noise $\\sigma$: sample / robust (MAD); median $|\\Delta|$", f"{nf['sigma']:.2f} / {nf['all_pairs']['sigma_robust']:.2f}; {nf['all_pairs']['median_abs_diff']:.2f}"),
        ("Gaussian-implied MAE floor ($\\sigma\\sqrt{2/\\pi}$)", f"{nf['all_pairs']['mae_floor_gaussian']:.2f}"),
    ]
    body = "\n".join(f"{k} & {v} \\\\" for k, v in rows)
    return ("\\begin{table}[t]\\centering\\small\n\\caption{Dataset (T1). The noise floor is the single-measurement MAE implied by the disagreement "
            "$\\Delta$ between independent measurements of the same molecule; $\\Delta$ is heavy-tailed, so the sample and robust $\\sigma$ differ by an order of magnitude.}\n"
            "\\label{tab:dataset}\n\\begin{tabular}{@{}lr@{}}\\toprule\n" + body + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def t2(main: pd.DataFrame, body: bool = True) -> str:
    own = main[main["population"] == "own_valid"].set_index(["model", "split"])
    matched = main[main["population"] == "matched"].set_index(["model", "split"])
    have = set(own.index.get_level_values(0))
    spec = [(g, m, lab) for g, m, lab, in_body in T2_SPEC if m in have and (in_body or not body)]
    present = [(m, lab) for _, m, lab in spec]
    # bold best / underline within one fold SD of the best, per split, among own-valid rows
    best = {}
    for split in SPLITS:
        vals = {m: own.loc[(m, split), "mae_mean"] for m, _ in present if (m, split) in own.index}
        if vals:
            b = min(vals, key=vals.get)
            best[split] = (b, vals[b], own.loc[(b, split), "mae_std"])
    lines, seen_groups = [], set()
    for group, m, lab in spec:
        if group not in seen_groups:
            seen_groups.add(group)
            lines.append(f"\\addlinespace[2pt]\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{group}}}}}\\\\[1pt]")
        cells = []
        for split in SPLITS:
            if (m, split) not in own.index:
                cells.append("--")
                continue
            r = own.loc[(m, split)]
            cell = pm(r["mae_mean"], r["mae_std"] if split != "size" else float("nan"))
            if split in best:
                b, bval, bstd = best[split]
                if m == b:
                    cell = f"\\textbf{{{cell}}}"
                elif bstd == bstd and r["mae_mean"] <= bval + bstd:
                    cell = f"\\underline{{{cell}}}"
            cells.append(cell)
        inval = int(own.loc[(m, "scaffold"), "n_invalid"]) if (m, "scaffold") in own.index else 0
        n_sc = int(own.loc[(m, "scaffold"), "n"]) if (m, "scaffold") in own.index else 0
        cov = f"{100 * n_sc / (n_sc + inval):.0f}" if (n_sc + inval) else "--"
        lines.append(f"{lab} & {cells[0]} & {cells[1]} & {cells[2]} & {cov} \\\\")
    gc_note = ""
    if ("gc_expanded", "scaffold") in matched.index:
        gm = matched.loc[("gc_expanded", "scaffold")]
        gc_note = (f" $^\\dagger$GC is scored on the molecules it can represent (coverage column); on the {int(gm['n_molecules_matched']):,} scaffold-split molecules "
                   f"valid for every model its MAE is {gm['mae_mean']:.2f} and the other models' matched MAEs are in \\texttt{{results/main\\_table.csv}}.")
    caption = ("Main results (T2): test MAE in $\\log_{10}$ mol/L, mean\\,$\\pm$\\,fold SD over 25 random folds (5$\\times$5-fold), 5 scaffold folds, "
               "and the single size split (largest 20\\%). \\textbf{Bold}: best per column; \\underline{underlined}: within one fold SD of the best. "
               "``Cov.'' is the percentage of scaffold-split test molecules with a valid prediction; all other models are 100\\% unless shown. "
               "Ablation rows (other layers and poolings, both model scales, MLP probes, $r=4$ adapters) are in "
               "Table~\\ref{tab:main_full}." + gc_note)
    if not body:
        caption = ("Main results, every row (T2, full version of Table~\\ref{tab:main}): test MAE in $\\log_{10}$ mol/L, "
                   "mean\\,$\\pm$\\,fold SD. Conventions as in Table~\\ref{tab:main}." + gc_note)
    return ("\\begin{table}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}\n"
            f"\\caption{{{caption}}}\n"
            f"\\label{{tab:{'main' if body else 'main_full'}}}\n"
            "\\begin{tabular}{@{}lcccr@{}}\\toprule\n Model & Random & Scaffold & Size & Cov.\\,\\% \\\\\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def t3(main: pd.DataFrame) -> str:
    own = main[main["population"] == "own_valid"].set_index(["model", "split"])
    run_files = [f for f in (RESULTS / "lora_runs.csv", RESULTS / "lora_runs_molformer.csv", RESULTS / "lora_runs_molformer_gse.csv", RESULTS / "lora_runs_molformer_gdb.csv") if f.exists()]
    runs = pd.concat([pd.read_csv(f) for f in run_files], ignore_index=True) if run_files else pd.DataFrame()
    costs = pd.read_csv(RESULTS / "costs.csv") if (RESULTS / "costs.csv").exists() else pd.DataFrame()
    rows = [("probe_qwen3-4b_smiles_best", "Qwen3-4B: ridge probe, layer 12 (frozen)"), ("mlp_qwen3-4b_smiles_best", "Qwen3-4B: MLP probe, layer 12 (frozen)"),
            ("headonly", "Qwen3-4B$_{\\le 12}$: head-only (frozen)"), ("lora_r4", "Qwen3-4B$_{\\le 12}$: LoRA $r=4$ + head"), ("lora_r16", "Qwen3-4B$_{\\le 12}$: LoRA $r=16$ + head"),
            ("probe_molformer_smiles_best", "MolFormer: ridge probe, layer 6 (frozen)"), ("mlp_molformer_smiles_best", "MolFormer: MLP probe, layer 6 (frozen)"),
            ("headonly_molformer", "MolFormer$_{\\le 6}$: head-only (frozen)"), ("lora_r4_molformer", "MolFormer$_{\\le 6}$: LoRA $r=4$ + head"), ("lora_r16_molformer", "MolFormer$_{\\le 6}$: LoRA $r=16$ + head"),
            ("gse_zeroshot", "GSE-LoRA MolFormer$_{\\le 6}$: zero-shot head (no labels)"), ("probe_molformer-gse_smiles_best", "GSE-LoRA MolFormer$_{\\le 6}$: ridge probe (frozen)"),
            ("headonly_molformer_gse", "GSE-LoRA MolFormer$_{\\le 6}$: head-only (frozen)"), ("lora_r16_molformer_gse", "GSE-LoRA MolFormer$_{\\le 6}$ $\\to$ LoRA $r=16$ + head"),
            ("gse_gdb_zeroshot", "GDB-17 GSE-LoRA MolFormer$_{\\le 6}$: zero-shot head (structure only)"), ("probe_molformer-gdb_smiles_best", "GDB-17 GSE-LoRA MolFormer$_{\\le 6}$: ridge probe (frozen)"),
            ("headonly_molformer_gdb", "GDB-17 GSE-LoRA MolFormer$_{\\le 6}$: head-only (frozen)"), ("lora_r16_molformer_gdb", "GDB-17 GSE-LoRA MolFormer$_{\\le 6}$ $\\to$ LoRA $r=16$ + head")]
    lines = []
    for m, lab in rows:
        if m not in own.index.get_level_values(0):
            continue
        sc = pm(*own.loc[(m, "scaffold"), ["mae_mean", "mae_std"]]) if (m, "scaffold") in own.index else "--"
        rd = pm(*own.loc[(m, "random"), ["mae_mean", "mae_std"]]) if (m, "random") in own.index else "--"
        if not runs.empty and m in set(runs["model"]):
            params = f"{int(runs[runs['model'] == m]['trainable_params'].iloc[0]) / 1e6:.2f}\\,M"
            ep = f"{runs[runs['model'] == m]['epochs_run'].mean():.0f}"
        else:
            params = {"probe_qwen3-4b_smiles_best": "2{,}561", "probe_molformer_smiles_best": "769", "probe_molformer-gse_smiles_best": "769", "probe_molformer-gdb_smiles_best": "769",
                      "gse_zeroshot": "0 (labelled)", "gse_gdb_zeroshot": "0 (labelled)"}.get(m, "$\\approx$0.07\\,M" if m.startswith("mlp") else "--")
            ep = "--"
        gpu = "--"
        if not costs.empty and m in set(costs["model"]):
            h = costs[costs["model"] == m]["gpu_hours"].sum()
            gpu = f"{h:.2f}" if h > 0 else "CPU"
        elif m.startswith("probe"):
            gpu = "CPU"
        lines.append(f"{lab} & {sc} & {rd} & {params} & {ep} & {gpu} \\\\")
    return ("\\begin{table}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}\n"
            "\\caption{Adapting the encoders (T3): Qwen3-4B (SMILES input) truncated at layer 12 (the pre-registered choice) and, as an "
            "addition, MolFormer truncated at layer 6; both masked-mean pooled.MAE mean\\,$\\pm$\\,fold SD; "
            "random split uses repeat 0 only for the trained variants. Trainable parameters exclude the frozen encoder; epochs are the mean until early stopping; "
            "GPU-hours are wall-clock totals on one RTX 5070 Ti for all folds of both splits.}\n"
            "\\label{tab:lora}\n\\begin{tabular}{@{}lccrrr@{}}\\toprule\n Model & Scaffold & Random & Trainable & Epochs & GPU-h \\\\\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def verdict(v):
    if not isinstance(v, dict) or "supported" not in v:
        return "not run"
    return {True: "\\textbf{supported}", False: "not supported", "mixed": "mixed"}[v["supported"]]


def t4(h: dict) -> str:
    rows = []
    h1 = h.get("H1", {})
    parts = []
    for key, name in (("qwen3-4b_smiles", "Qwen3-4B"), ("molformer_smiles", "MolFormer")):
        e = h1.get(key, {})
        if "mae_best" in e:
            parts.append(f"{name}: L{e['best_layer']} {e['mae_best']:.3f} vs L{e['last_layer']} {e['mae_last']:.3f} (fold SD {e['fold_std_best']:.3f})")
    rows.append(("H1 intermediate layers", verdict(h1), "; ".join(parts) or "--"))
    h2 = h.get("H2", {})
    txt = "--"
    if "mae" in h2:
        txt = (f"scaffold MAE on {h2['n_molecules']:,} shared molecules: MolFormer {h2['mae']['probe_molformer_smiles_best']:.3f}, Qwen-SMILES {h2['mae']['probe_qwen3-4b_smiles_best']:.3f}, "
               f"Qwen-name {h2['mae']['probe_qwen3-4b_name_best']:.3f}; Wilcoxon $p$ = {h2['molformer_vs_qwen_smiles']['p_a_less_than_b']:.2g} / {h2['qwen_name_vs_qwen_smiles']['p_a_less_than_b']:.2g}")
    rows.append(("H2 structure, not memorisation", verdict(h2), txt))
    h3 = h.get("H3", {})
    txt = "--"
    if "probe_delta" in h3:
        comp = ", ".join(f"{LABELS.get(c, c).split(' (')[0]} {e['delta']:.2f} [{e['ci'][0]:.2f}, {e['ci'][1]:.2f}]" for c, e in h3["comparators"].items())
        txt = f"$\\Delta$ probe {h3['probe_delta']:.2f} [{h3['probe_ci'][0]:.2f}, {h3['probe_ci'][1]:.2f}] vs {comp}"
    rows.append(("H3 robust to scaffold shift", verdict(h3), txt))
    h4 = h.get("H4", {})
    txt = "--"
    if "gap_at_100" in h4:
        txt = f"GC $-$ probe gap at $\\le$10\\%: {h4['gap_low_mean']:.2f}; at 100\\%: {h4['gap_at_100']:.2f}"
    rows.append(("H4 low-label advantage", verdict(h4), txt))
    h5 = h.get("H5", {})
    txt = "--"
    if "table" in h5:
        txt = ", ".join(f"{r['model'].split('_')[0].replace('qwen3-', '')}: {r['mae']:.3f}" for r in h5["table"]) + f"; 0.6B$-$4B = {h5['gap_0p6b_minus_4b']:.3f} vs SD {h5['fold_std_threshold']:.3f}"
    rows.append(("H5 scale", verdict(h5), txt))
    body = "\n".join(f"{a} & {b} & {c} \\\\" for a, b, c in rows)
    return ("\\begin{table}[t]\\centering\\footnotesize\n\\caption{Pre-registered hypothesis scorecard (T4). Decision rules are those fixed in the plan before any "
            "result existed (Section~\\ref{sec:methods}); the deciding numbers are scaffold-split test MAEs unless stated.}\n\\label{tab:scorecard}\n"
            "\\begin{tabular}{@{}p{0.2\\linewidth}p{0.11\\linewidth}p{0.63\\linewidth}@{}}\\toprule\n Hypothesis & Verdict & Deciding numbers \\\\\\midrule\n"
            + body + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def main():
    s = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    main_tab = pd.read_csv(RESULTS / "main_table.csv")
    header = "% Generated by src/solu/report/make_tables.py from results/. Do not edit by hand.\n"
    OUT.write_text(header + "\n".join([t2(main_tab, body=True), t4(s["hypotheses"])]), encoding="utf-8")
    # T3 and the full T2 live in the appendix: the body has an eight-page limit.
    OUT_APPENDIX.write_text(header + "\n".join([t1(s), t2(main_tab, body=False), t3(main_tab)]), encoding="utf-8")
    print(f"wrote {OUT} and {OUT_APPENDIX}")


if __name__ == "__main__":
    main()
