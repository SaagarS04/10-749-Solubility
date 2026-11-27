from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger


EXPECTED_MD5 = "a1e12ae9575319ac4f89fea6a63a6422"
REQUIRED_COLUMNS = {
    "SMILES_Solute",
    "SMILES_Solvent",
    "Temperature_K",
    "LogS(mol/L)",
    "Source",
}


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonicalize(smiles: object) -> str | None:
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def create_split(solutes: list[str], seed: int) -> dict[str, str]:
    ordered = np.array(sorted(solutes), dtype=object)
    rng = np.random.default_rng(seed)
    rng.shuffle(ordered)
    n_total = len(ordered)
    n_test = int(round(0.10 * n_total))
    n_validation = int(round(0.10 * n_total))
    split = {solute: "test" for solute in ordered[:n_test]}
    split.update({solute: "validation" for solute in ordered[n_test : n_test + n_validation]})
    split.update({solute: "train" for solute in ordered[n_test + n_validation :]})
    return split


def prepare(raw_path: Path, output_dir: Path, seed: int = 3511) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    observed_md5 = file_md5(raw_path)
    if observed_md5 != EXPECTED_MD5:
        raise ValueError(f"Unexpected dataset checksum: {observed_md5}; expected {EXPECTED_MD5}")

    raw = pd.read_csv(raw_path, low_memory=False)
    missing = REQUIRED_COLUMNS.difference(raw.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    frame = raw.copy()
    frame.insert(0, "raw_row_id", np.arange(len(frame), dtype=np.int64))
    frame["temperature"] = pd.to_numeric(frame["Temperature_K"], errors="coerce")
    frame["logS"] = pd.to_numeric(frame["LogS(mol/L)"], errors="coerce")

    RDLogger.DisableLog("rdApp.error")
    frame["solute_smiles"] = frame["SMILES_Solute"].map(canonicalize)
    frame["solvent_smiles"] = frame["SMILES_Solvent"].map(canonicalize)
    RDLogger.EnableLog("rdApp.error")

    invalid_solute = frame["solute_smiles"].isna()
    invalid_solvent = frame["solvent_smiles"].isna()
    invalid_temperature = ~np.isfinite(frame["temperature"])
    invalid_target = ~np.isfinite(frame["logS"])
    keep = ~(invalid_solute | invalid_solvent | invalid_temperature | invalid_target)
    clean = frame.loc[keep].copy().reset_index(drop=True)

    clean["solute_id"], _ = pd.factorize(clean["solute_smiles"], sort=True)
    clean["solvent_id"], _ = pd.factorize(clean["solvent_smiles"], sort=True)
    clean["solute_id"] = clean["solute_id"].map(lambda value: f"solute_{value:05d}")
    clean["solvent_id"] = clean["solvent_id"].map(lambda value: f"solvent_{value:04d}")
    source = clean["Source"].fillna("missing_source").astype(str)
    group_key = (
        clean["solute_smiles"].astype(str)
        + "|"
        + clean["solvent_smiles"].astype(str)
        + "|"
        + clean["temperature"].map(lambda value: f"{value:.8g}")
        + "|"
        + source
    )
    clean["observation_group_id"], _ = pd.factorize(group_key, sort=True)
    clean["observation_group_id"] = clean["observation_group_id"].map(lambda value: f"obs_{value:07d}")

    split_lookup = create_split(clean["solute_smiles"].unique().tolist(), seed)
    clean["split"] = clean["solute_smiles"].map(split_lookup)

    split_solutes = {
        name: set(clean.loc[clean["split"] == name, "solute_smiles"])
        for name in ("train", "validation", "test")
    }
    assert split_solutes["train"].isdisjoint(split_solutes["validation"])
    assert split_solutes["train"].isdisjoint(split_solutes["test"])
    assert split_solutes["validation"].isdisjoint(split_solutes["test"])
    assert not clean.groupby("observation_group_id")["split"].nunique().gt(1).any()

    selected_columns = [
        "raw_row_id",
        "solute_id",
        "solvent_id",
        "solute_smiles",
        "solvent_smiles",
        "temperature",
        "logS",
        "Source",
        "observation_group_id",
        "split",
    ]
    for optional in ("Solvent", "Solubility(mole_fraction)", "solid_form_label"):
        if optional in clean:
            selected_columns.append(optional)
    clean[selected_columns].to_csv(output_dir / "dataset.csv.gz", index=False)
    clean[["raw_row_id", "solute_id", "solvent_id", "observation_group_id", "split"]].to_csv(
        output_dir / "split_manifest.csv.gz", index=False
    )

    split_summary = {}
    for name in ("train", "validation", "test"):
        part = clean[clean["split"] == name]
        split_summary[name] = {
            "rows": int(len(part)),
            "row_fraction": float(len(part) / len(clean)),
            "solutes": int(part["solute_smiles"].nunique()),
            "solvents": int(part["solvent_smiles"].nunique()),
        }
    audit = {
        "dataset": "BigSolDB v2.2",
        "raw_path": str(raw_path),
        "raw_md5": observed_md5,
        "raw_rows": int(len(raw)),
        "retained_rows": int(len(clean)),
        "removed_rows": int((~keep).sum()),
        "removal_reasons": {
            "invalid_solute_smiles": int(invalid_solute.sum()),
            "invalid_solvent_smiles": int(invalid_solvent.sum()),
            "invalid_temperature": int(invalid_temperature.sum()),
            "invalid_target": int(invalid_target.sum()),
        },
        "unique_solutes": int(clean["solute_smiles"].nunique()),
        "unique_solvents": int(clean["solvent_smiles"].nunique()),
        "observation_groups": int(clean["observation_group_id"].nunique()),
        "temperature": clean["temperature"].describe().to_dict(),
        "logS": clean["logS"].describe().to_dict(),
        "split_seed": seed,
        "split": split_summary,
    }
    with (output_dir / "audit.json").open("w") as handle:
        json.dump(audit, handle, indent=2)
    return audit


def descriptors(dataset_path: Path, output_path: Path) -> None:
    from fastprop.defaults import ALL_2D
    from fastprop.descriptors import get_descriptors

    frame = pd.read_csv(dataset_path, usecols=["solute_smiles", "solvent_smiles"])
    unique_smiles = sorted(set(frame["solute_smiles"]).union(frame["solvent_smiles"]))
    mols = [Chem.MolFromSmiles(smiles) for smiles in unique_smiles]
    if any(mol is None for mol in mols):
        raise ValueError("A canonical SMILES failed to parse during descriptor generation")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    desc = get_descriptors(False, ALL_2D, mols)
    desc.insert(0, "smiles", unique_smiles)
    desc.to_csv(output_path, index=False)
    metadata = {
        "molecules": len(unique_smiles),
        "descriptors": len(ALL_2D),
        "nonfinite_values": int((~np.isfinite(desc.iloc[:, 1:].to_numpy(dtype=np.float64))).sum()),
        "mordred_processes": int(os.environ.get("MORDRED_NUM_PROC", "0")),
    }
    with output_path.with_suffix(".json").open("w") as handle:
        json.dump(metadata, handle, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/BigSolDBv2.2.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=3511)
    parser.add_argument("--skip-descriptors", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    audit = prepare(args.raw, args.output_dir, args.seed)
    print(json.dumps(audit, indent=2))
    if not args.skip_descriptors:
        descriptors(args.output_dir / "dataset.csv.gz", args.output_dir / "mordred_2d.csv")


if __name__ == "__main__":
    main()

