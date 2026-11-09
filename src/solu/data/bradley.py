"""Bradley open melting-point dataset -> data/interim/bradley_mp.parquet (one row per molecule).

Rows flagged ``donotuse == 'x'`` and melting points outside the configured range are dropped; SMILES are parsed with
RDKit, identity is the standard InChIKey, duplicates are reduced to the median melting point. Molecules that are in
our solubility cohort are kept in the table but flagged ``in_cohort`` so the physics stage can exclude their labels.

    python src/solu/data/bradley.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from solu.baselines import common  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
CFG = yaml.safe_load((ROOT / "configs" / "physics.yaml").read_text(encoding="utf-8"))["bradley"]
OUT = ROOT / "data" / "interim" / "bradley_mp.parquet"


def verify(path: Path) -> None:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != CFG["sha256"]:
        raise SystemExit(f"{path} sha256 {digest} != pinned {CFG['sha256']}")


def crippen_logp(smiles: str) -> float:
    from rdkit import Chem
    from rdkit.Chem import Crippen

    mol = Chem.MolFromSmiles(smiles)
    return float(Crippen.MolLogP(mol)) if mol is not None else float("nan")


def build(version: str | None = None) -> pd.DataFrame:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    path = ROOT / CFG["file"]
    verify(path)
    raw = pd.read_excel(path)
    n_raw = len(raw)
    if CFG["drop_flagged"]:
        raw = raw[raw["donotuse"].astype(str).str.lower() != "x"]
    lo, hi = CFG["mp_range_c"]
    raw = raw[pd.to_numeric(raw["mpC"], errors="coerce").between(lo, hi)]
    rows = []
    for smi, mp in zip(raw["smiles"].astype(str), raw["mpC"].astype(float)):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        rows.append(dict(inchikey=Chem.MolToInchiKey(mol), canonical_smiles=Chem.MolToSmiles(mol), mp_c=mp,
                         n_fragments=len(Chem.GetMolFrags(mol)), formal_charge=Chem.GetFormalCharge(mol)))
    table = pd.DataFrame(rows)
    agg = table.groupby("inchikey").agg(canonical_smiles=("canonical_smiles", "first"), mp_c=("mp_c", "median"), mp_sd=("mp_c", "std"),
                                        n_measurements=("mp_c", "size"), n_fragments=("n_fragments", "first"), formal_charge=("formal_charge", "first")).reset_index()
    cohort_keys = set(common.load_cohort(version)["inchikey"])
    agg["in_cohort"] = agg["inchikey"].isin(cohort_keys)
    agg["clogp"] = [crippen_logp(s) for s in agg["canonical_smiles"]]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    agg.to_parquet(OUT, index=False)
    summary = dict(rows_raw=int(n_raw), rows_after_filters=int(len(raw)), molecules=int(len(agg)), in_cohort=int(agg["in_cohort"].sum()),
                   usable_for_mp=int((~agg["in_cohort"]).sum()), mp_c=dict(min=float(agg["mp_c"].min()), median=float(agg["mp_c"].median()), max=float(agg["mp_c"].max())),
                   duplicate_measurement_sd_median=float(agg.loc[agg["n_measurements"] > 1, "mp_sd"].median()), sha256=CFG["sha256"], source=CFG["source"])
    (ROOT / "results" / "bradley_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return agg


if __name__ == "__main__":
    build()
