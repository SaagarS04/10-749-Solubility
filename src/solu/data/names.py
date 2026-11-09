"""Stage 1 - molecule names for the Qwen3 "name" arm.

Names arrive with the data: ``prepare_water`` carries AqSolDB ``Name`` for AqSolDB molecules and
BigSolDB ``Compound_Name`` for BigSolDB-only molecules. For anything still blank we try
BigSolDB 2.2's ``PubChem_CID`` and then PubChem by InChIKey (pubchempy), cached in
``data/interim/names_cache.json``. Adds ``name_source`` and writes
``results/name_coverage_{version}.json``.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "interim" / "names_cache.json"
RESULTS = ROOT / "results"


def _load_cache() -> dict:
    return json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}


def _save_cache(cache: dict):
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(cache, indent=1, sort_keys=True), encoding="utf-8")


def _bigsoldb_cids(inchis: set[str]) -> dict[str, int]:
    """InChI -> PubChem_CID from BigSolDB 2.2, using the team's identity function."""
    from solu import pfdsim_bridge as bridge

    chemical = bridge.team_module("benchmark_solubility_transfer").chemical
    frame = pd.read_csv(RAW / "BigSolDBv2.2.csv", usecols=["SMILES_Solute", "PubChem_CID"], low_memory=False)
    frame = frame.dropna().drop_duplicates("SMILES_Solute")
    out = {}
    for smiles, cid in zip(frame["SMILES_Solute"], frame["PubChem_CID"]):
        identity = chemical(smiles)
        if identity and identity[0] in inchis:
            out.setdefault(identity[0], int(cid))
    return out


def _pubchem_lookup(inchikey: str, cid: int | None, cache: dict) -> tuple[str | None, str | None]:
    key = f"{inchikey}|{cid}"
    if key in cache:
        return cache[key]["name"], cache[key]["source"]
    import pubchempy as pcp

    name, source = None, None
    for attempt in range(3):
        try:
            compounds = [pcp.Compound.from_cid(cid)] if cid else pcp.get_compounds(inchikey, "inchikey")
            for compound in compounds:
                synonyms = compound.synonyms or []
                if synonyms:
                    name, source = synonyms[0], f"PubChem_synonym({'cid' if cid else 'inchikey'})"
                elif compound.iupac_name:
                    name, source = compound.iupac_name, f"PubChem_iupac({'cid' if cid else 'inchikey'})"
                if name:
                    break
            break
        except Exception as error:  # noqa: BLE001  network / rate limit
            time.sleep(1.5 * (attempt + 1))
            if attempt == 2:
                source = f"lookup_failed: {type(error).__name__}"
        time.sleep(0.25)  # PubChem: at most 5 requests / s
    cache[key] = dict(name=name, source=source)
    return name, source


def attach_names(cohort: pd.DataFrame, version: str) -> tuple[pd.DataFrame, dict]:
    cohort = cohort.copy()
    names = cohort["name"].fillna("").astype(str).str.strip()
    source = pd.Series("", index=cohort.index, dtype=object)
    source[(names != "") & (cohort["source"] == "AqSolDB")] = "AqSolDB_Name"
    source[(names != "") & (cohort["source"] != "AqSolDB")] = "BigSolDB_Compound_Name"
    missing = cohort.index[names == ""]
    report = dict(version=version, total=int(len(cohort)), from_data=int((names != "").sum()),
                  missing_before_lookup=int(len(missing)), pubchem_found=0, still_missing=0)
    if len(missing):
        cache = _load_cache()
        cids = _bigsoldb_cids(set(cohort.loc[missing, "inchi"]))
        for idx in missing:
            cid = cids.get(cohort.at[idx, "inchi"])
            name, name_source = _pubchem_lookup(cohort.at[idx, "inchikey"], cid, cache)
            if name:
                names.at[idx] = name
                source.at[idx] = name_source
                report["pubchem_found"] += 1
        _save_cache(cache)
    cohort["name"] = names
    cohort["name_source"] = source.where(names != "", "missing")
    report["still_missing"] = int((cohort["name_source"] == "missing").sum())
    report["coverage"] = round(1 - report["still_missing"] / report["total"], 4)
    report["by_source"] = cohort["name_source"].value_counts().to_dict()
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"name_coverage_{version}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return cohort, report
