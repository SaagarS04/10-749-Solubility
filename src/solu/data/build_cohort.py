"""Stage 1 - build the molecule cohort with the team's exact label and domain rules.

For each dataset version (v20 = team data, v22 = BigSolDB 2.2 renamed into a team-layout
directory) this calls the team's ``prepare_water`` unchanged, applies the team's domain rule
(``neutral_single`` and at least one carbon atom, as in ``analyze_aqueous_count_domains.py``),
adds derived columns and names, and writes ``data/processed/cohort_{version}.parquet``.
``cohort.parquet`` is the main version chosen in configs/data.yaml.

Gate: the v20 cohort must contain exactly 9,044 molecules and match the team's saved
``domain_membership.csv`` molecule for molecule. Otherwise the script stops.

    python src/solu/data/build_cohort.py [--versions v20 v22] [--no-names]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from solu import pfdsim_bridge as bridge  # noqa: E402

bridge.ensure_utf8_mode()
import yaml  # noqa: E402
from rdkit import Chem  # noqa: E402
from rdkit.Chem import Crippen, Descriptors  # noqa: E402
from rdkit.Chem.Scaffolds import MurckoScaffold  # noqa: E402

from solu.data import names as names_module  # noqa: E402

CONFIG = yaml.safe_load((ROOT / "configs" / "data.yaml").read_text(encoding="utf-8"))
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
GATE_V20 = int(CONFIG["cohort"]["gate_v20_molecules"])
MAIN_VERSION = CONFIG["cohort"]["main_version"]

VERSION_FILES = {
    # version -> (AqSolDB file, BigSolDB file presented to the team code as BigSolDBv2.0.csv)
    "v20": ("aqsoldb.csv", "BigSolDBv2.0.csv"),
    "v22": ("aqsoldb.csv", "BigSolDBv2.2.csv"),
}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def team_layout_dir(version: str) -> Path:
    """A directory shaped like the team's solubility/data so prepare_water can read it unchanged."""
    aq, big = VERSION_FILES[version]
    directory = INTERIM / f"team_layout_{version}"
    directory.mkdir(parents=True, exist_ok=True)
    for src_name, dest_name in ((aq, "curated-solubility-dataset.csv"), (big, "BigSolDBv2.0.csv")):
        src, dest = RAW / src_name, directory / dest_name
        if not dest.exists() or sha256(dest) != sha256(src):
            shutil.copyfile(src, dest)
    return directory


def element_counts(smiles: str) -> np.ndarray:
    """Exactly the element vector of the team's featurize_batch (H added, index z-1)."""
    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    return np.bincount([a.GetAtomicNum() for a in molecule.GetAtoms()], minlength=119)[1:]


def derived_columns(smiles: str, inchi: str) -> dict:
    mol = Chem.MolFromSmiles(smiles)
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    return dict(inchikey=Chem.InchiToInchiKey(inchi), heavy_atoms=int(mol.GetNumHeavyAtoms()),
                mw=float(Descriptors.MolWt(mol)), clogp=float(Crippen.MolLogP(mol)), scaffold=scaffold,
                n_fragments=len(Chem.GetMolFrags(mol)), formal_charge=int(Chem.GetFormalCharge(mol)))


def build(version: str, with_names: bool) -> tuple[pd.DataFrame, dict]:
    started = time.monotonic()
    bq = bridge.team_module("benchmark_aqueous_count_regression")
    data_dir = team_layout_dir(version)
    rows, team_audit = bq.prepare_water(data_dir)
    full = pd.DataFrame(rows)
    assert (full["index"].to_numpy() == np.arange(len(full))).all(), "team row order must be positional"
    elements = np.array([element_counts(s) for s in full["smiles"]], dtype=float)
    neutral_single = full["neutral_single"].to_numpy(dtype=bool)
    carbon = elements[:, 5] > 0  # index 5 <-> Z = 6, exactly as analyze_aqueous_count_domains.py
    clean = neutral_single & carbon
    cohort = full.loc[clean].copy()
    cohort = cohort.rename(columns={"index": "team_index", "smiles": "canonical_smiles", "logS_mol_L": "logS",
                                    "AqSolDB_logS": "aqsoldb_logS", "BigSolDB_logS": "bigsoldb_logS"})
    cohort["aqsoldb_logS"] = pd.to_numeric(cohort["aqsoldb_logS"], errors="coerce")
    cohort["bigsoldb_logS"] = pd.to_numeric(cohort["bigsoldb_logS"], errors="coerce")
    derived = pd.DataFrame([derived_columns(s, i) for s, i in zip(cohort["canonical_smiles"], cohort["inchi"])],
                           index=cohort.index)
    cohort = pd.concat([cohort, derived], axis=1)
    cohort.insert(0, "cohort_index", np.arange(len(cohort)))
    cohort["dataset_version"] = version
    if with_names:
        cohort, name_report = names_module.attach_names(cohort, version)
    else:
        name_report = {"skipped": True}
    ordered = ["cohort_index", "team_index", "inchikey", "inchi", "canonical_smiles", "name", "name_source", "logS",
               "source", "aqsoldb_logS", "bigsoldb_logS", "heavy_atoms", "mw", "clogp", "scaffold", "n_fragments",
               "formal_charge", "neutral_single", "dataset_version"]
    cohort = cohort[[c for c in ordered if c in cohort.columns]].reset_index(drop=True)
    audit = dict(
        version=version, date=dt.date.today().isoformat(), team_commit=bridge.team_commit(),
        inputs={name: sha256(data_dir / name) for name in ("curated-solubility-dataset.csv", "BigSolDBv2.0.csv")},
        input_files={"curated-solubility-dataset.csv": VERSION_FILES[version][0], "BigSolDBv2.0.csv": VERSION_FILES[version][1]},
        team_prepare_water_audit=team_audit,
        full_population=int(len(full)), neutral_single=int(neutral_single.sum()), carbon_containing=int(carbon.sum()),
        cohort=int(clean.sum()), dropped_not_neutral_single=int((~neutral_single).sum()),
        dropped_neutral_single_but_no_carbon=int((neutral_single & ~carbon).sum()),
        by_source=cohort["source"].value_counts().to_dict(),
        logS=dict(min=float(cohort["logS"].min()), max=float(cohort["logS"].max()), mean=float(cohort["logS"].mean()),
                  std=float(cohort["logS"].std(ddof=0))),
        unique_inchikey=int(cohort["inchikey"].nunique()), unique_inchikey_connectivity=int(cohort["inchikey"].str[:14].nunique()),
        n_scaffolds=int(cohort["scaffold"].nunique()), acyclic=int((cohort["scaffold"] == "").sum()),
        heavy_atoms=dict(min=int(cohort["heavy_atoms"].min()), max=int(cohort["heavy_atoms"].max()),
                         median=float(cohort["heavy_atoms"].median())),
        names=name_report, elapsed_seconds=round(time.monotonic() - started, 1),
    )
    return cohort, audit


def gate_v20(cohort: pd.DataFrame, audit: dict):
    problems = []
    if len(cohort) != GATE_V20:
        problems.append(f"v20 cohort has {len(cohort)} molecules, expected {GATE_V20}")
    membership = pd.read_csv(bridge.TEAM_RESULTS / "aqueous-count-domain-check" / "domain_membership.csv")
    team_clean = membership.loc[membership["neutral_single_organic"].astype(str) == "True", ["index", "inchi"]]
    if not np.array_equal(team_clean["index"].to_numpy(), cohort["team_index"].to_numpy()):
        problems.append("clean-row indices differ from the team's domain_membership.csv")
    if not (team_clean["inchi"].to_numpy() == cohort["inchi"].to_numpy()).all():
        problems.append("InChI strings differ from the team's domain_membership.csv")
    team_molecules = pd.read_csv(bridge.TEAM_RESULTS / "aqueous-count-regression" / "molecules.csv")
    merged = team_molecules.iloc[cohort["team_index"].to_numpy()]
    if not np.allclose(merged["logS_mol_L"].to_numpy(), cohort["logS"].to_numpy()):
        problems.append("labels differ from the team's molecules.csv")
    if audit["full_population"] != len(team_molecules):
        problems.append(f"full population {audit['full_population']} != team's {len(team_molecules)}")
    audit["gate"] = dict(expected=GATE_V20, observed=len(cohort), passed=not problems, problems=problems,
                         checked_against=["aqueous-count-domain-check/domain_membership.csv",
                                          "aqueous-count-regression/molecules.csv"])
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--versions", nargs="+", default=["v20", "v22"], choices=list(VERSION_FILES))
    parser.add_argument("--no-names", action="store_true")
    args = parser.parse_args()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    summary = {}
    for version in args.versions:
        print(f"[{version}] building cohort", flush=True)
        cohort, audit = build(version, with_names=not args.no_names)
        if version == "v20":
            problems = gate_v20(cohort, audit)
            (RESULTS / f"cohort_audit_{version}.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
            if problems:
                print("GATE FAILED (v20 cohort):\n  - " + "\n  - ".join(problems), file=sys.stderr)
                sys.exit(3)
            print(f"[{version}] GATE PASSED: {len(cohort)} molecules, identical to the team's domain membership", flush=True)
        else:
            (RESULTS / f"cohort_audit_{version}.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        cohort.to_parquet(PROCESSED / f"cohort_{version}.parquet", index=False)
        summary[version] = dict(molecules=len(cohort), by_source=audit["by_source"], names=audit["names"])
        print(f"[{version}] {len(cohort)} molecules -> {PROCESSED / f'cohort_{version}.parquet'} "
              f"(full population {audit['full_population']}, {audit['elapsed_seconds']}s)", flush=True)
    if MAIN_VERSION in args.versions:
        shutil.copyfile(PROCESSED / f"cohort_{MAIN_VERSION}.parquet", PROCESSED / "cohort.parquet")
        print(f"cohort.parquet = {MAIN_VERSION}", flush=True)
    manifest_path = RESULTS / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"stages": {}}
    manifest["stages"]["data"] = dict(timestamp=dt.datetime.now().isoformat(timespec="seconds"), main_version=MAIN_VERSION,
                                       cohorts=summary, wall_clock_seconds=round(time.monotonic() - started, 1))
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
