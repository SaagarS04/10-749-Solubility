"""Prepare CombiSolv-QM with conservative protection across both molecular roles."""
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from rdkit import RDLogger

from baseline.audit_external import identity


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / "data/pretraining/solvation_pilot"
    out.mkdir(parents=True, exist_ok=True)
    RDLogger.DisableLog("rdApp.*")
    archive = root / "data/external_audit/raw/SolProp_v1.2.zip"
    if hashlib.md5(archive.read_bytes()).hexdigest() != "677d6f107df6fbd0e6d3963e32f06bdb":
        raise ValueError("Source archive checksum differs")
    with zipfile.ZipFile(archive) as z:
        with z.open("SolProp_v1.2/Data/CombiSolv-QM.txt") as handle:
            frame = pd.read_csv(handle)
    frame.insert(0, "source_row_id", np.arange(len(frame)))
    print(f"Loaded {len(frame):,} calculated solvation pairs", flush=True)
    # Reuse molecular identities checked during the experimental-data audit.
    checked = pd.read_csv(root / "data/external_audit/all_sources_audit.csv.gz", low_memory=False)
    fields = ["exact", "parent", "single_component", "uncharged", "supported_elements", "no_radicals"]
    known = {}
    for row in checked.to_dict("records"):
        if isinstance(row["exact"], str) and isinstance(row["parent"], str):
            values = {key: row[key] for key in fields}
            known[row["raw_smiles"]] = values
            known[row["exact"]] = values
    base = pd.read_csv(root / "data/processed/dataset.csv.gz")
    protected = {identity(s)["parent"] for s in base.loc[base.split.isin(["validation", "test"]), "solute_smiles"].unique()}
    protected.discard(None)
    base_parents = {identity(s)["parent"] for s in base.solute_smiles.unique()}
    smiles = sorted(set(frame["smiles solute"]) | set(frame["smiles solvent"]))
    records = []
    for index, s in enumerate(smiles):
        info = known.get(s) or identity(s)
        records.append({"raw_smiles": s, **{k: info[k] for k in fields}})
        if (index+1) % 1000 == 0:
            print(f"Checked {index+1:,}/{len(smiles):,} molecular identities", flush=True)
    molecules = pd.DataFrame(records).set_index("raw_smiles")
    molecules["safe"] = molecules.exact.notna() & molecules.parent.notna() & molecules[
        ["single_component", "uncharged", "supported_elements", "no_radicals"]].all(axis=1)
    molecules.to_csv(out / "molecule_identity_audit.csv.gz")
    for role in ("solute", "solvent"):
        frame[f"{role}_smiles"] = frame[f"smiles {role}"].map(molecules.exact)
        frame[f"{role}_parent"] = frame[f"smiles {role}"].map(molecules.parent)
        frame[f"{role}_safe"] = frame[f"smiles {role}"].map(molecules.safe)
    frame["dGsolv_kcal_mol"] = pd.to_numeric(frame["dGsolv (298K) [kcal/mol]"], errors="coerce")
    valid = frame.solute_safe & frame.solvent_safe & np.isfinite(frame.dGsolv_kcal_mol)
    heldout = frame.solute_parent.isin(protected) | frame.solvent_parent.isin(protected)
    clean = frame.loc[valid & ~heldout].copy()
    duplicated = clean.duplicated(["solute_smiles", "solvent_smiles"])
    # Retain one source record for repeated exact pairs; never inflate their weight.
    duplicate_count = int(duplicated.sum())
    clean = clean.loc[~duplicated].copy()
    solute_parents = set(clean.solute_parent)
    eligible = sorted(solute_parents - set(clean.solvent_parent) - base_parents)
    rng = np.random.default_rng(42)
    rng.shuffle(eligible)
    n_validation = min(round(.1 * len(solute_parents)), len(eligible))
    if n_validation < 1:
        raise ValueError("No safe auxiliary validation solutes")
    auxiliary_validation = set(eligible[:n_validation])
    clean["auxiliary_split"] = np.where(clean.solute_parent.isin(auxiliary_validation), "validation", "train")
    assert not set(clean.solute_parent) & protected
    assert not set(clean.solvent_parent) & protected
    train = clean.loc[clean.auxiliary_split.eq("train")]
    validation = clean.loc[clean.auxiliary_split.eq("validation")]
    assert set(validation.solute_parent).isdisjoint(set(train.solute_parent) | set(train.solvent_parent))
    columns = ["source_row_id", "solute_smiles", "solvent_smiles", "solute_parent", "solvent_parent", "dGsolv_kcal_mol", "auxiliary_split"]
    clean[columns].to_csv(out / "dataset.csv.gz", index=False)
    manifest = {"source": "SolProp v1.2 CombiSolv-QM", "source_archive_md5": "677d6f107df6fbd0e6d3963e32f06bdb",
                "raw_pairs": len(frame), "invalid_or_unsupported_rows": int((~valid).sum()),
                "protected_identity_rows_either_role": int(heldout.sum()), "duplicate_exact_pairs_removed": duplicate_count,
                "retained_pairs": len(clean), "unique_exact_solutes": int(clean.solute_smiles.nunique()),
                "unique_parent_solutes": len(solute_parents), "unique_exact_solvents": int(clean.solvent_smiles.nunique()),
                "new_parent_solutes_relative_to_BigSolDB": len(solute_parents-base_parents),
                "split_rows": clean.auxiliary_split.value_counts().to_dict(),
                "split_solute_parents": {"train": int(train.solute_parent.nunique()), "validation": int(validation.solute_parent.nunique())},
                "target": "Calculated gas-to-solution solvation free energy at 298 K, kcal/mol, 1 M reference state; not logS",
                "protection": "BigSolDB validation/test parent identities removed from both solute and solvent roles. Auxiliary validation parents also absent from training in either role and absent from all BigSolDB solutes.",
                "dataset_sha256": hashlib.sha256((out / "dataset.csv.gz").read_bytes()).hexdigest()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
