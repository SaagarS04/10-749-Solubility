"""Stage 1 - aleatoric noise floor from cross-source duplicate measurements.

Source-level values follow the team's rules exactly: BigSolDB water rows at 293.15-303.15 K,
``LogS(mol/L)``, median per (molecule, Source, temperature), then the temperatures nearest
298.15 K per Source, then the median -> one value per (molecule, Source). AqSolDB contributes
one curated value per molecule. For every cohort molecule with >= 2 distinct sources we take all
pairwise differences between source-level values.

Under additive noise with equal variance per source, Var(diff) = 2 sigma^2, so
sigma = std(diff)/sqrt(2); the MAE floor is mean|diff|/sqrt(2); for Gaussian noise the MAE of a
single measurement is sigma*sqrt(2/pi). Bootstrap CIs resample molecules (2,000 draws).
AqSolDB's own per-molecule ``SD`` (std across its merged sources, where ``Ocurrences`` >= 2) is
reported as an independent supplementary estimate.

    python src/solu/data/noise_floor.py [--version v22] [--draws 2000]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from solu import pfdsim_bridge as bridge  # noqa: E402

bridge.ensure_utf8_mode()

RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
BIGSOLDB_FILE = {"v20": "BigSolDBv2.0.csv", "v22": "BigSolDBv2.2.csv"}
T_LOW, T_HIGH, T_REF = 293.15, 303.15, 298.15


def source_level_values(version: str, cohort_inchis: set[str]) -> dict[str, dict[str, float]]:
    """inchi -> {source label -> logS}; sources are 'AqSolDB' and 'BigSolDB:<Source>'."""
    chemical = bridge.team_module("benchmark_solubility_transfer").chemical
    values: dict[str, dict[str, float]] = defaultdict(dict)
    aq = pd.read_csv(RAW / "aqsoldb.csv", usecols=["SMILES", "InChI", "Solubility"])
    for smiles, inchi, value in zip(aq["SMILES"], aq["InChI"], aq["Solubility"]):
        identity = chemical(smiles, inchi)
        if identity and identity[0] in cohort_inchis and np.isfinite(value):
            values[identity[0]].setdefault("AqSolDB", []).append(float(value))
    for key in list(values):
        values[key]["AqSolDB"] = float(np.median(values[key]["AqSolDB"]))
    big = pd.read_csv(RAW / BIGSOLDB_FILE[version], low_memory=False,
                      usecols=["SMILES_Solute", "Temperature_K", "Solvent", "LogS(mol/L)", "Source"])
    big = big[(big["Solvent"].astype(str).str.strip().str.casefold() == "water")
              & big["Temperature_K"].between(T_LOW, T_HIGH) & big["LogS(mol/L)"].notna()]
    per_temperature: dict[tuple, list] = defaultdict(list)
    for smiles, temperature, value, source in zip(big["SMILES_Solute"], big["Temperature_K"], big["LogS(mol/L)"], big["Source"]):
        identity = chemical(smiles)
        if identity and identity[0] in cohort_inchis and np.isfinite(value):
            per_temperature[identity[0], str(source), float(temperature)].append(float(value))
    by_source: dict[tuple, list] = defaultdict(list)
    for (key, source, temperature), vals in per_temperature.items():
        by_source[key, source].append((temperature, float(np.median(vals))))
    for (key, source), temps in by_source.items():
        distance = min(abs(t - T_REF) for t, _ in temps)
        nearest = [y for t, y in temps if abs(abs(t - T_REF) - distance) < 1e-9]
        values[key][f"BigSolDB:{source}"] = float(np.median(nearest))
    return values


def pairwise(values: dict[str, dict[str, float]]):
    """Per molecule: list of (kind, diff) for every pair of distinct sources."""
    rows = []
    for inchi, sources in values.items():
        labels = sorted(sources)
        if len(labels) < 2:
            continue
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                kind = "AqSolDB_vs_BigSolDB" if "AqSolDB" in (labels[i], labels[j]) else "BigSolDB_vs_BigSolDB"
                rows.append(dict(inchi=inchi, kind=kind, a=labels[i], b=labels[j], diff=sources[labels[i]] - sources[labels[j]]))
    return pd.DataFrame(rows)


def estimates(diff: np.ndarray) -> dict:
    diff = np.asarray(diff, dtype=float)
    mad = float(np.median(np.abs(diff - np.median(diff))))
    sigma = float(np.std(diff, ddof=1) / np.sqrt(2)) if len(diff) > 1 else float("nan")
    return dict(n_pairs=int(len(diff)), sigma=sigma, sigma_robust=1.4826 * mad / np.sqrt(2),
                mae_floor=float(np.mean(np.abs(diff)) / np.sqrt(2)), mae_floor_gaussian=sigma * np.sqrt(2 / np.pi),
                median_abs_diff=float(np.median(np.abs(diff))), mean_abs_diff=float(np.mean(np.abs(diff))),
                abs_diff_95pct=float(np.quantile(np.abs(diff), 0.95)), mean_diff=float(np.mean(diff)))


def bootstrap(pairs: pd.DataFrame, draws: int, seed: int = 0) -> dict:
    """Resample molecules (clusters), keeping all of a molecule's pairs together."""
    rng = np.random.default_rng(seed)
    groups = [g["diff"].to_numpy() for _, g in pairs.groupby("inchi", sort=False)]
    stats = defaultdict(list)
    for _ in range(draws):
        sample = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        est = estimates(sample)
        for key in ("sigma", "sigma_robust", "mae_floor", "mae_floor_gaussian"):
            stats[key].append(est[key])
    return {key: dict(ci95=[float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]) for key, v in stats.items()}


def aqsoldb_internal(cohort_inchis: set[str]) -> dict:
    chemical = bridge.team_module("benchmark_solubility_transfer").chemical
    aq = pd.read_csv(RAW / "aqsoldb.csv", usecols=["SMILES", "InChI", "SD", "Ocurrences"])
    keep = [bool((identity := chemical(s, i)) and identity[0] in cohort_inchis) for s, i in zip(aq["SMILES"], aq["InChI"])]
    aq = aq[keep]
    multi = aq[aq["Ocurrences"] >= 2]
    sd = multi["SD"].to_numpy(dtype=float)
    return dict(description="AqSolDB per-molecule SD across its merged sources (Ocurrences >= 2), cohort molecules only",
                n_molecules=int(len(multi)), n_cohort_aqsoldb=int(len(aq)), rms_sd=float(np.sqrt(np.mean(sd ** 2))),
                mean_sd=float(np.mean(sd)), median_sd=float(np.median(sd)))


def compute(version: str, draws: int) -> dict:
    cohort = pd.read_parquet(PROCESSED / f"cohort_{version}.parquet", columns=["inchi", "source"])
    inchis = set(cohort["inchi"])
    values = source_level_values(version, inchis)
    pairs = pairwise(values)
    n_sources = pd.Series({k: len(v) for k, v in values.items()})
    out = dict(version=version, date=dt.date.today().isoformat(), draws=draws,
               definition=("sigma = std(diff)/sqrt(2); mae_floor = mean|diff|/sqrt(2); mae_floor_gaussian = sigma*sqrt(2/pi); "
                           "sigma_robust = 1.4826*MAD(diff)/sqrt(2). Pairs are between source-level values (team rules); "
                           "bootstrap resamples molecules."),
               cohort_molecules=int(len(cohort)),
               molecules_with_n_sources={str(k): int(v) for k, v in n_sources.value_counts().sort_index().items()},
               molecules_with_2plus_sources=int((n_sources >= 2).sum()))
    for kind, subset in (("all_pairs", pairs), ("AqSolDB_vs_BigSolDB", pairs[pairs["kind"] == "AqSolDB_vs_BigSolDB"]),
                         ("BigSolDB_vs_BigSolDB", pairs[pairs["kind"] == "BigSolDB_vs_BigSolDB"])):
        if len(subset) < 2:
            out[kind] = dict(n_pairs=int(len(subset)), note="too few pairs")
            continue
        block = estimates(subset["diff"].to_numpy())
        block["n_molecules"] = int(subset["inchi"].nunique())
        block["bootstrap"] = bootstrap(subset, draws)
        out[kind] = block
    # One difference per molecule (molecule-level mean of its pairwise |diff|) as a weighting sensitivity
    per_molecule = pairs.groupby("inchi")["diff"].apply(lambda d: float(np.mean(np.abs(d)))).to_numpy()
    out["per_molecule_mean_abs_diff"] = dict(n_molecules=int(len(per_molecule)), mae_floor=float(np.mean(per_molecule) / np.sqrt(2)),
                                             median=float(np.median(per_molecule)))
    out["aqsoldb_internal_sd"] = aqsoldb_internal(inchis)
    out["primary"] = dict(estimator="all_pairs.mae_floor", value=out["all_pairs"]["mae_floor"],
                          ci95=out["all_pairs"]["bootstrap"]["mae_floor"]["ci95"], sigma=out["all_pairs"]["sigma"])
    pairs.to_csv(RESULTS / f"noise_floor_pairs_{version}.csv", index=False)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default=None, help="default: the main version from configs/data.yaml")
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    import yaml

    main_version = yaml.safe_load((ROOT / "configs" / "data.yaml").read_text(encoding="utf-8"))["cohort"]["main_version"]
    versions = [args.version] if args.version else ["v20", "v22"]
    RESULTS.mkdir(parents=True, exist_ok=True)
    for version in versions:
        result = compute(version, args.draws)
        target = RESULTS / ("noise_floor.json" if version == main_version else f"noise_floor_{version}.json")
        if version == main_version:
            (RESULTS / f"noise_floor_{version}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        p = result["primary"]
        print(f"[{version}] molecules with >=2 sources: {result['molecules_with_2plus_sources']}, pairs: {result['all_pairs']['n_pairs']}; "
              f"sigma={p['sigma']:.3f}, MAE floor={p['value']:.3f} CI95 [{p['ci95'][0]:.3f}, {p['ci95'][1]:.3f}] -> {target.name}")


if __name__ == "__main__":
    main()
