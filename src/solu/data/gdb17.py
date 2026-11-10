"""Random sample of the GDB-17 lead-like set with structure-only targets -> data/interim/gdb17_sample.parquet.

Two passes over the gzipped SMILES file (count, then pick sorted random line numbers with the configured seed), RDKit
canonicalisation, Crippen logP, and the Joback group-contribution melting-point estimate (thermo.group_contribution.Joback,
Kelvin -> deg C). Molecules RDKit or Joback cannot handle, or with an estimate outside the configured range, are dropped.
Nothing experimental is used. GDB terms forbid redistribution, so only this local sample is kept (gitignored).

    python src/solu/data/gdb17.py
"""
from __future__ import annotations

import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

ROOT = Path(__file__).resolve().parents[3]
CFG = yaml.safe_load((ROOT / "configs" / "physics.yaml").read_text(encoding="utf-8"))["gdb17"]
OUT = ROOT / "data" / "interim" / "gdb17_sample.parquet"


def joback_tm_c(smiles: str) -> float:
    from thermo.group_contribution import Joback

    try:
        j = Joback(smiles)
        tm = j.Tm(j.counts)
        return float(tm) - 273.15 if tm is not None and np.isfinite(tm) else float("nan")
    except Exception:
        return float("nan")


def sample_lines(path: Path, n: int, seed: int) -> list[str]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        total = sum(1 for _ in f)
    rng = np.random.default_rng(seed)
    wanted = np.sort(rng.choice(total, size=min(n, total), replace=False))
    out, ptr = [], 0
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if ptr < len(wanted) and i == wanted[ptr]:
                out.append(line.split()[0])
                ptr += 1
                if ptr == len(wanted):
                    break
    return out, total


def build() -> pd.DataFrame:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Crippen

    RDLogger.DisableLog("rdApp.*")
    path = ROOT / CFG["file"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if CFG.get("sha256") and digest != CFG["sha256"]:
        raise SystemExit(f"{path} sha256 {digest} != pinned {CFG['sha256']}")
    t0 = time.monotonic()
    smiles, total = sample_lines(path, CFG["sample_size"], CFG["seed"])
    rows, n_bad_rdkit, n_bad_joback = [], 0, 0
    lo, hi = CFG["joback_tm_range_c"]
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            n_bad_rdkit += 1
            continue
        can = Chem.MolToSmiles(mol)
        tm = joback_tm_c(can)
        if not np.isfinite(tm) or not (lo <= tm <= hi):
            n_bad_joback += 1
            continue
        rows.append(dict(canonical_smiles=can, clogp=float(Crippen.MolLogP(mol)), joback_tm_c=tm, heavy_atoms=mol.GetNumHeavyAtoms()))
    table = pd.DataFrame(rows).drop_duplicates("canonical_smiles").reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(OUT, index=False)
    summary = dict(file=str(CFG["file"]), sha256=digest, lines_total=int(total), sampled=len(smiles), rdkit_failures=n_bad_rdkit, joback_failures_or_out_of_range=n_bad_joback,
                   molecules=int(len(table)), heavy_atoms=dict(min=int(table["heavy_atoms"].min()), median=float(table["heavy_atoms"].median()), max=int(table["heavy_atoms"].max())),
                   joback_tm_c=dict(min=float(table["joback_tm_c"].min()), median=float(table["joback_tm_c"].median()), max=float(table["joback_tm_c"].max())),
                   clogp=dict(median=float(table["clogp"].median())), seed=CFG["seed"], seconds=round(time.monotonic() - t0, 1), citation=CFG["citation"])
    (ROOT / "results" / "gdb17_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return table


if __name__ == "__main__":
    build()
