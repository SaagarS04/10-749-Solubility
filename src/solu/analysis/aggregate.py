"""Stage 7 - every table and hypothesis test, from prediction files only, into results/summary.json.

Outputs: main_table.csv (own-valid and matched populations), h1_layers.csv, h2_name_vs_smiles.json,
h3_delta.csv, h4_learning_curves.csv (from learning_curves.csv), h5_size_sweep.csv, size_analysis.csv,
coverage_analysis.csv, noise_floor_gap.csv, costs.csv, hypotheses.json, summary.json.
Decision rules are the pre-registered ones in AGENT_PLAN section 4; nothing here is tuned after seeing results.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from solu.analysis import gc_coverage as coverage_mod, size_analysis, stats  # noqa: E402
from solu.analysis.metrics import compute_metrics, is_valid, list_preds, load_preds, summarize  # noqa: E402
from solu.baselines import common  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results"
SPLITS = ["random", "scaffold", "size"]

LABELS = {
    "mean": "Mean", "esol_frozen": "ESOL (frozen, RDKit refit)", "esol_delaney": "ESOL (Delaney coef., sensitivity)", "esol_refit": "ESOL (refit)",
    "gc_element": "Element counts + size/ridge", "gc_expanded": "Expanded Nannoolal GC (adaptive)", "ecfp_ridge": "ECFP ridge",
    "gnn": "PyG GINE (ours)", "chemprop": "Chemprop D-MPNN",
    "probe_qwen3-4b_smiles_best": "Qwen3-4B SMILES probe (best layer)", "probe_qwen3-4b_smiles_last": "Qwen3-4B SMILES probe (last layer)",
    "probe_qwen3-4b_smiles_last_best": "Qwen3-4B SMILES probe (last-token pooling, best layer)",
    "probe_qwen3-4b_name_best": "Qwen3-4B name probe (best layer)", "probe_qwen3-4b_name_last": "Qwen3-4B name probe (last layer)",
    "probe_qwen3-1.7b_smiles_best": "Qwen3-1.7B SMILES probe (best layer)", "probe_qwen3-0.6b_smiles_best": "Qwen3-0.6B SMILES probe (best layer)",
    "probe_molformer_smiles_best": "MolFormer probe (best layer)", "probe_molformer_smiles_last": "MolFormer probe (last layer)",
    "probe_molformer-random_smiles_best": "MolFormer random-weights probe (best layer)",
    "mlp_qwen3-4b_smiles_best": "Qwen3-4B SMILES MLP probe (best layer)", "mlp_molformer_smiles_best": "MolFormer MLP probe (best layer)",
    "lora_r4": "LoRA r=4", "lora_r16": "LoRA r=16", "headonly": "Head-only (frozen, truncated)",
    "lora_r4_molformer": "MolFormer LoRA r=4", "lora_r16_molformer": "MolFormer LoRA r=16", "headonly_molformer": "MolFormer head-only (frozen, truncated)",
    "gse_clogp": "GSE with Crippen logP only (label-free)", "gse_zeroshot": "GSE-LoRA MolFormer, zero-shot logS head (label-free)",
    "probe_molformer-gse_smiles_best": "GSE-LoRA MolFormer probe (best layer)", "probe_molformer-gse_smiles_last": "GSE-LoRA MolFormer probe (last layer)",
    "mlp_molformer-gse_smiles_best": "GSE-LoRA MolFormer MLP probe (best layer)",
    "lora_r16_molformer_gse": "MolFormer LoRA r=16, warm-started from GSE adapters", "headonly_molformer_gse": "MolFormer head-only on GSE-adapted encoder",
    "gse_gdb_zeroshot": "GSE-LoRA MolFormer (GDB-17, structure-only), zero-shot logS head",
    "probe_molformer-gdb_smiles_best": "GSE-LoRA MolFormer (GDB-17) probe (best layer)", "mlp_molformer-gdb_smiles_best": "GSE-LoRA MolFormer (GDB-17) MLP probe",
    "lora_r16_molformer_gdb": "MolFormer LoRA r=16, warm-started from GDB-17 GSE adapters", "headonly_molformer_gdb": "MolFormer head-only on GDB-17 GSE-adapted encoder",
    "probe_molformer-gdblogp_smiles_best": "logP-only LoRA MolFormer (GDB-17) probe (ablation)", "mlp_molformer-gdblogp_smiles_best": "logP-only LoRA MolFormer (GDB-17) MLP probe (ablation)",
}
MAIN_ORDER = list(LABELS)


def available_models() -> list[str]:
    present = set(list_preds()["model"]) if not list_preds().empty else set()
    return [m for m in MAIN_ORDER if m in present] + sorted(m for m in present if m not in MAIN_ORDER and not m.startswith("control_"))


def main_table(models) -> pd.DataFrame:
    rows = []
    for model in models:
        for split in SPLITS:
            s = summarize(model, split)
            if s:
                rows.append(dict(label=LABELS.get(model, model), **s))
    own = pd.DataFrame(rows)
    own["population"] = "own_valid"
    # matched population: molecules with a valid prediction from every model that has predictions for the split (seed 0)
    matched_rows = []
    for split in SPLITS:
        preds = {m: load_preds(m, split) for m in models}
        preds = {m: p[p["seed"] == 0] if split == "random" else p for m, p in preds.items() if not p.empty}
        valid_sets = [set(p.loc[is_valid(p["y_pred"]), "inchikey"]) for p in preds.values()]
        if not valid_sets:
            continue
        common_keys = set.intersection(*valid_sets)
        for m, p in preds.items():
            q = p[p["inchikey"].isin(common_keys)]
            per_fold = [compute_metrics(g["y_true"], g["y_pred"])["mae"] for _, g in q.groupby(["seed", "fold"])]
            overall = compute_metrics(q["y_true"], q["y_pred"])
            matched_rows.append(dict(label=LABELS.get(m, m), model=m, split=split, population="matched", n=len(q), n_molecules_matched=len(common_keys),
                                     mae_mean=float(np.mean(per_fold)), mae_std=stats.fold_std(per_fold), rmse_mean=overall["rmse"], r2_mean=overall["r2"],
                                     within10x_mean=overall["within10x"]))
    table = pd.concat([own, pd.DataFrame(matched_rows)], ignore_index=True)
    table.to_csv(RESULTS / "main_table.csv", index=False)
    return table


def layerwise() -> pd.DataFrame:
    path = RESULTS / "probes_layerwise.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def h1(lw: pd.DataFrame, best: dict) -> dict:
    """Best layer is not the last and best-layer MAE < last-layer MAE by > 1 fold std (scaffold, ridge), both models."""
    out, rows = {}, []
    for name in ("qwen3-4b_smiles", "molformer_smiles"):
        if name not in best:
            out[name] = dict(status="missing")
            continue
        model, inp = name.split("_")
        sub = lw[(lw["model"] == model) & (lw["input"] == inp) & (lw["pool"] == "mean") & (lw["probe"] == "ridge") & (lw["split"] == "scaffold")]
        b, last = best[name]["best_layer"], best[name]["last_layer"]
        per_fold_best = sub[sub["layer"] == b].sort_values("fold")["mae"].to_numpy()
        per_fold_last = sub[sub["layer"] == last].sort_values("fold")["mae"].to_numpy()
        diff = per_fold_last - per_fold_best
        entry = dict(best_layer=b, last_layer=last, n_layers=best[name]["n_layers"], best_layer_frac=best[name]["layer_frac"],
                     mae_best=float(per_fold_best.mean()), fold_std_best=stats.fold_std(per_fold_best),
                     mae_last=float(per_fold_last.mean()), fold_std_last=stats.fold_std(per_fold_last),
                     paired_diff_mean=float(diff.mean()), paired_diff_std=stats.fold_std(diff),
                     best_val_mae=best[name]["val_mae"], last_val_mae=best[name]["val_mae_last"])
        entry["supported"] = bool(b != last and (entry["mae_last"] - entry["mae_best"]) > entry["fold_std_best"])
        out[name] = entry
        for layer, g in sub.groupby("layer"):
            rows.append(dict(model=name, layer=layer, layer_frac=g["layer_frac"].iloc[0], mae_mean=g["mae"].mean(), mae_std=stats.fold_std(g["mae"]), val_mae_mean=g["val_mae"].mean()))
    pd.DataFrame(rows).to_csv(RESULTS / "h1_layers.csv", index=False)
    present = [v for v in out.values() if "supported" in v]
    out["supported"] = bool(present) and all(v["supported"] for v in present) and len(present) == 2
    if present and not out["supported"] and any(v["supported"] for v in present):
        out["supported"] = "mixed"
    return out


def h2(cohort: pd.DataFrame) -> dict:
    """Scaffold split, name-available subset (= full cohort), paired Wilcoxon on per-molecule |error|."""
    needed = ["probe_molformer_smiles_best", "probe_qwen3-4b_smiles_best", "probe_qwen3-4b_name_best"]
    preds = {m: load_preds(m, "scaffold") for m in needed}
    if any(p.empty for p in preds.values()):
        return dict(status="missing", have=[m for m, p in preds.items() if not p.empty])
    err = {m: stats.per_molecule_abs_error(p, seed=0) for m, p in preds.items()}
    names_available = set(cohort.loc[cohort["name"].astype(str).str.strip() != "", "inchikey"])
    err = {m: e[e.index.isin(names_available)] for m, e in err.items()}
    common_idx = set.intersection(*[set(e.dropna().index) for e in err.values()])
    err = {m: e[e.index.isin(common_idx)] for m, e in err.items()}
    test1 = stats.paired_wilcoxon(err["probe_molformer_smiles_best"], err["probe_qwen3-4b_smiles_best"])
    test2 = stats.paired_wilcoxon(err["probe_qwen3-4b_name_best"], err["probe_qwen3-4b_smiles_best"])
    mae = {m: float(e.mean()) for m, e in err.items()}
    source = cohort.set_index("inchikey")["source"]
    breakdown = {}
    for m, e in err.items():
        breakdown[m] = {src: float(e[source.reindex(e.index).to_numpy() == src].mean()) for src in ("AqSolDB", "BigSolDB_only")}
        breakdown[m]["n"] = {src: int((source.reindex(e.index).to_numpy() == src).sum()) for src in ("AqSolDB", "BigSolDB_only")}
    supported = bool(mae["probe_molformer_smiles_best"] < mae["probe_qwen3-4b_smiles_best"] and test1["p_a_less_than_b"] < 0.05
                     and mae["probe_qwen3-4b_name_best"] < mae["probe_qwen3-4b_smiles_best"] and test2["p_a_less_than_b"] < 0.05)
    ordering = sorted(mae, key=mae.get)
    out = dict(n_molecules=int(len(common_idx)), name_available=int(len(names_available)), mae=mae, ordering=ordering,
               molformer_vs_qwen_smiles=test1, qwen_name_vs_qwen_smiles=test2, source_breakdown=breakdown, supported=supported)
    (RESULTS / "h2_name_vs_smiles.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def h3(models) -> dict:
    rows = []
    for m in models:
        ps, pr = load_preds(m, "scaffold"), load_preds(m, "random")
        if ps.empty or pr.empty:
            continue
        d = stats.delta_bootstrap(stats.per_fold_abs_errors(ps), stats.per_fold_abs_errors(pr))
        rows.append(dict(model=m, label=LABELS.get(m, m), mae_random=float(np.mean([f.mean() for f in stats.per_fold_abs_errors(pr)])),
                         mae_scaffold=float(np.mean([f.mean() for f in stats.per_fold_abs_errors(ps)])), delta=d["delta"], ci_low=d["ci95"][0], ci_high=d["ci95"][1]))
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "h3_delta.csv", index=False)
    probes = table[table["model"].str.startswith("probe_") & table["model"].str.endswith("_best") & ~table["model"].str.contains("random")]
    if probes.empty:
        return dict(status="missing")
    best_probe = probes.sort_values("mae_scaffold").iloc[0]
    comparators = {c: table[table["model"] == c].iloc[0] for c in ("gc_expanded", "gnn", "chemprop") if (table["model"] == c).any()}
    verdicts = {c: dict(delta=float(r["delta"]), ci=[float(r["ci_low"]), float(r["ci_high"])],
                        probe_smaller_and_nonoverlapping=bool(best_probe["delta"] < r["delta"] and best_probe["ci_high"] < r["ci_low"])) for c, r in comparators.items()}
    supported = bool(verdicts) and all(v["probe_smaller_and_nonoverlapping"] for v in verdicts.values()) and len(verdicts) == 3
    if verdicts and not supported and any(v["probe_smaller_and_nonoverlapping"] for v in verdicts.values()):
        supported = "mixed"
    return dict(best_frozen_probe=best_probe["model"], probe_delta=float(best_probe["delta"]), probe_ci=[float(best_probe["ci_low"]), float(best_probe["ci_high"])],
                comparators=verdicts, supported=supported)


def h4() -> dict:
    path = RESULTS / "learning_curves.csv"
    if not path.exists():
        return dict(status="missing")
    lc = pd.read_csv(path)
    agg = lc.groupby(["model", "fraction"]).agg(mae=("mae", "mean"), mae_std=("mae", "std"), n_train=("n_train", "mean")).reset_index()
    agg.to_csv(RESULTS / "h4_learning_curves.csv", index=False)
    probes = [m for m in agg["model"].unique() if m.startswith("probe_")]
    if "gc_expanded" not in set(agg["model"]) or not probes:
        return dict(status="missing", have=sorted(agg["model"].unique()))
    gc = agg[agg["model"] == "gc_expanded"].set_index("fraction")["mae"]
    best_latent = agg[agg["model"].isin(probes)].groupby("fraction")["mae"].min()
    gap = (gc - best_latent).dropna()
    low = gap[gap.index <= 0.10]
    out = dict(gap_by_fraction={f"{k:.2f}": float(v) for k, v in gap.items()}, gap_low_mean=float(low.mean()) if len(low) else np.nan,
               gap_at_100=float(gap.get(1.0, np.nan)), probes=probes)
    out["supported"] = bool(len(low) and np.isfinite(out["gap_at_100"]) and out["gap_low_mean"] > out["gap_at_100"])
    return out


def h5(lw: pd.DataFrame, best: dict) -> dict:
    rows = []
    for name, params in (("qwen3-0.6b_smiles", 0.6), ("qwen3-1.7b_smiles", 1.7), ("qwen3-4b_smiles", 4.0)):
        if name not in best:
            continue
        model, inp = name.split("_")
        sub = lw[(lw["model"] == model) & (lw["input"] == inp) & (lw["pool"] == "mean") & (lw["probe"] == "ridge") & (lw["split"] == "scaffold") & (lw["layer"] == best[name]["best_layer"])]
        rows.append(dict(model=name, params_b=params, best_layer=best[name]["best_layer"], n_layers=best[name]["n_layers"], mae=float(sub["mae"].mean()), fold_std=stats.fold_std(sub["mae"])))
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "h5_size_sweep.csv", index=False)
    if len(table) < 3:
        return dict(status="missing", have=table.to_dict("records"))
    maes = table.sort_values("params_b")["mae"].to_numpy()
    monotone = bool(np.all(np.diff(maes) < 0))
    gap = float(maes[0] - maes[-1])
    threshold = float(max(table["fold_std"].iloc[0], table["fold_std"].iloc[-1]))
    return dict(table=table.to_dict("records"), monotone_decreasing=monotone, gap_0p6b_minus_4b=gap, fold_std_threshold=threshold,
                supported=bool(monotone and gap > threshold))


def costs() -> pd.DataFrame:
    path = RESULTS / "costs_raw.jsonl"
    if not path.exists():
        return pd.DataFrame()
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    table = pd.DataFrame(rows)
    table["gpu_hours"] = np.where(table["device"] == "cuda", table["seconds"] / 3600, 0.0)
    table = table.sort_values("timestamp").drop_duplicates(["model", "split"], keep="last")
    table.to_csv(RESULTS / "costs.csv", index=False)
    return table


PHYSICS_ARMS = {
    "plain": "probe_molformer_smiles_best",
    "logp_only": "probe_molformer-gdblogp_smiles_best",
    "gdb_gse": "probe_molformer-gdb_smiles_best",
    "bradley_gse": "probe_molformer-gse_smiles_best",
}
# (candidate, reference): does the candidate's per-molecule error beat the reference's?
PHYSICS_PAIRS = [("logp_only", "plain"), ("gdb_gse", "logp_only"), ("bradley_gse", "logp_only"), ("bradley_gse", "gdb_gse")]


def physics_ablation() -> dict:
    """Does the GSE residual buy anything beyond the logP auxiliary task it contains?

    The logP-only arm sets lambda_M = lambda_G = 0, so it shares the architecture, the pre-training pool
    and the budget with the full objective and differs only in the melting-point head and the residual.
    Paired per-molecule Wilcoxon on both splits. This is not one of the pre-registered hypotheses: the
    physics arm was added after the H1-H5 rules in AGENT_PLAN section 4 were fixed, so no threshold here
    decides a pre-registered verdict.
    """
    out: dict = dict(arms={}, pairs={}, note="lambda_M = lambda_G = 0 ablation; not pre-registered")
    rows = []
    for split in ("scaffold", "random"):
        preds = {k: load_preds(m, split) for k, m in PHYSICS_ARMS.items()}
        missing = [k for k, pr in preds.items() if pr.empty]
        if missing:
            out["arms"][split] = dict(status="missing", missing=missing)
            continue
        for k, pr in preds.items():
            fold_mae = [compute_metrics(g["y_true"], g["y_pred"])["mae"] for _, g in pr.groupby(["seed", "fold"])]
            entry = dict(model=PHYSICS_ARMS[k], mae_mean=float(np.mean(fold_mae)), fold_std=stats.fold_std(fold_mae), n_folds=len(fold_mae))
            out["arms"].setdefault(split, {})[k] = entry
            rows.append(dict(split=split, arm=k, **entry))
        err = {k: stats.per_molecule_abs_error(pr, seed=0) for k, pr in preds.items()}
        common_idx = set.intersection(*[set(e.dropna().index) for e in err.values()])
        err = {k: e[e.index.isin(common_idx)] for k, e in err.items()}
        for a, b in PHYSICS_PAIRS:
            test = stats.paired_wilcoxon(err[a], err[b])
            test["n_molecules"] = int(len(common_idx))
            test["candidate_better"] = bool(test["mean_a"] < test["mean_b"] and test["p_a_less_than_b"] < 0.05)
            out["pairs"].setdefault(split, {})[f"{a}_vs_{b}"] = test
    pd.DataFrame(rows).to_csv(RESULTS / "physics_ablation.csv", index=False)
    for split in ("scaffold", "random"):
        pairs = out["pairs"].get(split, {})
        if pairs:
            out.setdefault("gse_beyond_logp", {})[split] = dict(
                structure_only=pairs["gdb_gse_vs_logp_only"]["candidate_better"],
                experimental_mp=pairs["bradley_gse_vs_logp_only"]["candidate_better"])
    return out


def main():
    cohort = common.load_cohort()
    models = available_models()
    table = main_table(models)
    lw = layerwise()
    best = json.loads((RESULTS / "best_layers.json").read_text(encoding="utf-8")) if (RESULTS / "best_layers.json").exists() else {}
    hyps = dict(H1=h1(lw, best) if not lw.empty else dict(status="missing"), H2=h2(cohort), H3=h3(models), H4=h4(), H5=h5(lw, best) if not lw.empty else dict(status="missing"))
    physics = physics_ablation()
    (RESULTS / "hypotheses.json").write_text(json.dumps(hyps, indent=2, default=float) + "\n", encoding="utf-8")
    # size / coverage / noise floor on the scaffold split, main models with predictions
    main_models = [m for m in ("gc_expanded", "ecfp_ridge", "gnn", "chemprop", "probe_qwen3-4b_smiles_best", "probe_molformer_smiles_best", "lora_r4", "lora_r16", "lora_r16_molformer", "lora_r16_molformer_gse", "gse_zeroshot", "lora_r16_molformer_gdb", "probe_molformer-gdb_smiles_best") if m in models]
    preds_scaf = {m: load_preds(m, "scaffold") for m in main_models}
    size_analysis.size_table(preds_scaf, cohort).to_csv(RESULTS / "size_analysis.csv", index=False)
    cov_path = RESULTS / f"gc_coverage_{common.MAIN_VERSION}.csv"
    if cov_path.exists():
        coverage_mod.coverage_table(preds_scaf, pd.read_csv(cov_path)).to_csv(RESULTS / "coverage_analysis.csv", index=False)
    noise = json.loads((RESULTS / "noise_floor.json").read_text(encoding="utf-8"))
    floor = noise["primary"]["value"]
    gap = table[(table["population"] == "own_valid")][["model", "label", "split", "mae_mean"]].copy()
    gap["noise_floor_mae"] = floor
    gap["mae_minus_floor"] = gap["mae_mean"] - floor
    gap.to_csv(RESULTS / "noise_floor_gap.csv", index=False)
    cost_table = costs()
    audit = json.loads((RESULTS / f"cohort_audit_{common.MAIN_VERSION}.json").read_text(encoding="utf-8"))
    dataset = dict(version=common.MAIN_VERSION, molecules=audit["cohort"], by_source=audit["by_source"], logS=audit["logS"], n_scaffolds=audit["n_scaffolds"],
                   acyclic=audit["acyclic"], heavy_atoms=audit["heavy_atoms"], name_coverage=audit["names"].get("coverage"), v20_molecules=json.loads((RESULTS / "cohort_audit_v20.json").read_text(encoding="utf-8"))["cohort"],
                   full_population=audit["full_population"])
    main = {}
    for row in table[table["population"] == "own_valid"].itertuples():
        main.setdefault(row.model, {})[row.split] = dict(mae_mean=row.mae_mean, mae_std=row.mae_std, rmse_mean=row.rmse_mean, r2_mean=row.r2_mean, within10x_mean=row.within10x_mean, n=int(row.n), n_invalid=int(row.n_invalid), label=row.label)
    matched = {}
    for row in table[table["population"] == "matched"].itertuples():
        matched.setdefault(row.model, {})[row.split] = dict(mae_mean=row.mae_mean, mae_std=row.mae_std, n_molecules=int(row.n_molecules_matched))
    summary = dict(generated=dt.datetime.now().isoformat(timespec="seconds"), dataset=dataset, noise_floor=noise["primary"] | dict(all_pairs=noise["all_pairs"], per_molecule=noise["per_molecule_mean_abs_diff"]),
                   main=main, matched=matched, layerwise=dict(available=not lw.empty, file="probes_layerwise.csv"), best_layers=best, hypotheses=hyps,
                   physics_ablation=physics, learning_curves=hyps["H4"], size=dict(file="size_analysis.csv"), coverage=dict(file="coverage_analysis.csv"),
                   costs=dict(total_gpu_hours=float(cost_table["gpu_hours"].sum()) if not cost_table.empty else 0.0, file="costs.csv"),
                   gates=dict(cohort_v20=json.loads((RESULTS / "cohort_audit_v20.json").read_text(encoding="utf-8"))["gate"]["passed"],
                              folds=json.loads((ROOT / "splits" / "random_v20.json").read_text(encoding="utf-8"))["team_fold_verification"]["passed"],
                              gc=json.loads((RESULTS / "gc_equivalence_gate.json").read_text(encoding="utf-8"))["passed"] if (RESULTS / "gc_equivalence_gate.json").exists() else None))
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8")
    print(json.dumps({k: (v.get("supported", v.get("status")) if isinstance(v, dict) else v) for k, v in hyps.items()}, indent=1))
    print(f"wrote results/summary.json ({len(models)} models)")


if __name__ == "__main__":
    main()
