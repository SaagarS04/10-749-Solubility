"""Audit external solubility sources without changing the frozen benchmark."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/external_audit/raw"
OUT = ROOT / "data/external_audit"
ELEMENTS = {1, 6, 7, 8, 9, 15, 16, 17, 35, 53}


@lru_cache(maxsize=None)
def identity(smiles):
    if not isinstance(smiles, str):
        return {"exact": None, "parent": None, "single_component": False,
                "uncharged": False, "supported_elements": False, "organic": False, "no_radicals": False,
                "normalization_error": "invalid_structure"}
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return identity(None)
    exact = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    error = ""
    try:
        parent = rdMolStandardize.FragmentParent(mol)
        parent = rdMolStandardize.Uncharger().uncharge(parent)
        Chem.RemoveStereochemistry(parent)
        parent = rdMolStandardize.TautomerEnumerator().Canonicalize(parent)
        parent_key = Chem.MolToSmiles(parent, canonical=True, isomericSmiles=False)
    except (ValueError, RuntimeError) as exc:
        parent_key = None
        error = type(exc).__name__
    return {"exact": exact, "parent": parent_key, "normalization_error": error,
            "single_component": len(Chem.GetMolFrags(mol)) == 1,
            "uncharged": all(a.GetFormalCharge() == 0 for a in mol.GetAtoms()),
            "supported_elements": all(a.GetAtomicNum() in ELEMENTS for a in mol.GetAtoms()),
            "organic": any(a.GetAtomicNum() == 6 for a in mol.GetAtoms()),
            "no_radicals": all(a.GetNumRadicalElectrons() == 0 for a in mol.GetAtoms())}


def prepare_sources():
    sources = {}
    aq = pd.read_csv(RAW / "AqSolDB.csv")
    sources["AqSolDB"] = pd.DataFrame({"source_id": aq.ID, "raw_smiles": aq.SMILES,
        "logS": pd.to_numeric(aq.Solubility, errors="coerce"), "solvent_smiles": "O",
        "temperature_K": np.nan, "temperature_metadata": "Not supplied per row",
        "quality_ok": ~aq.Group.isin(["G2", "G4"]), "quality_group": aq.Group,
        "reference": aq.ID.str.split("-").str[0], "std": aq.SD,
        "source_temperature_assumption": False})
    mirror = RAW / "AqSolDBc.csv"
    if mirror.exists():
        c = pd.read_csv(mirror)
        sources["AqSolDBc_mirror"] = pd.DataFrame({"source_id": c.ID, "raw_smiles": c.SmilesCurated,
            "logS": pd.to_numeric(c.ExperimentalLogS, errors="coerce"), "solvent_smiles": "O",
            "temperature_K": np.nan, "temperature_metadata": "Not supplied per row in mirror",
            "quality_ok": c.HasError.eq("No") & (c.Composition.isna() | c.Composition.eq("mono-constituent")),
            "quality_group": c.ErrorType.fillna("not flagged"), "reference": c.Dataset,
            "std": c.SD, "source_temperature_assumption": False})
    folder = RAW / "solprop"
    aq = pd.read_csv(folder / "SolProp_v1.2__Data__AqueousSolu.csv")
    sources["SolProp_AqueousSolu"] = pd.DataFrame({"source_id": np.arange(len(aq)), "raw_smiles": aq["smiles solute"],
        "logS": pd.to_numeric(aq.logS_aq_avg, errors="coerce"), "solvent_smiles": "O",
        "temperature_K": 298., "temperature_metadata": "298 K per collection README; aggregated source records",
        "quality_ok": aq.logS_aq_std.le(.5), "quality_group": aq["general data source"],
        "reference": aq["more specific data source"], "std": aq.logS_aq_std,
        "source_temperature_assumption": True})
    for suffix in ("CombiSolu-Exp", "CombiSolu-Exp-HighT"):
        f = pd.read_csv(folder / f"SolProp_v1.2__Data__{suffix}.csv")
        units = f.temperature_units.fillna("").str.strip()
        temp = pd.to_numeric(f.temperature, errors="coerce")
        # Missing units are not silently assigned, even when the magnitude looks Kelvin-like.
        temp = temp.where(units.eq("K"), np.nan)
        warning = f.logS_warning.fillna("").str.lower()
        conversion_ok = ~warning.str.contains("higher than|between 0.1", regex=True) & f.warning_density.isna()
        if "reported pressure" in f:
            pressure = pd.to_numeric(f["reported pressure"], errors="coerce")
            factor = f.pressure_units.map({"MPa": 1000., "atm": 101.325, "bar": 100., "kPa": 1.})
            pressure_kpa = pressure * factor
            pressure_review = f["reported pressure"].notna() & (pressure_kpa.isna() | (pressure_kpa - 101.325).abs().gt(20))
        else:
            pressure_review = pd.Series(False, index=f.index)
        sources[f"SolProp_{suffix}"] = pd.DataFrame({"source_id": np.arange(len(f)),
            "raw_smiles": f.solute_smiles, "logS": pd.to_numeric(f["experimental_logS [mol/L]"], errors="coerce"),
            "solvent_smiles": f.solvent_smiles, "temperature_K": temp,
            "temperature_metadata": units.replace("", "missing units"),
            "quality_ok": conversion_ok & ~pressure_review, "quality_group": f.logS_warning,
            "reference": f.source, "std": pd.to_numeric(f["std reported in paper"], errors="coerce"),
            "source_temperature_assumption": False, "pressure_review": pressure_review,
            "conversion_or_density_review": ~conversion_ok})
    return sources


def audit():
    OUT.mkdir(parents=True, exist_ok=True)
    RDLogger.DisableLog("rdApp.*")
    base = pd.read_csv(ROOT / "data/processed/dataset.csv.gz")
    exact = {split: set(base.loc[base.split.eq(split), "solute_smiles"]) for split in ("train", "validation", "test")}
    parents = {split: {identity(s)["parent"] for s in values} for split, values in exact.items()}
    all_exact = set.union(*exact.values())
    all_parents = set.union(*parents.values())
    protected = parents["validation"] | parents["test"]
    summary, audited = {}, []
    for name, frame in prepare_sources().items():
        print(f"Auditing {name}: {len(frame)} rows", flush=True)
        f = frame.copy()
        cached_path = OUT / f"{name}_audit.csv.gz"
        identity_columns = ["exact", "parent", "normalization_error", "single_component", "uncharged",
                            "supported_elements", "organic", "no_radicals"]
        if cached_path.exists():
            cached = pd.read_csv(cached_path)
            if (len(cached) != len(f) or not cached.raw_smiles.fillna("").equals(f.raw_smiles.fillna(""))
                    or not np.allclose(cached.logS, f.logS, equal_nan=True)):
                raise ValueError(f"Cached source differs from raw input: {name}")
            features = cached[identity_columns].copy()
            features["normalization_error"] = features.normalization_error.fillna("")
            print(f"Reusing checked molecular identities for {name}", flush=True)
        else:
            features = pd.DataFrame([identity(s) for s in f.raw_smiles], index=f.index)
        f = pd.concat([f, features], axis=1)
        solvents = pd.DataFrame([identity(s) for s in f.solvent_smiles], index=f.index)
        f["canonical_solvent"] = solvents.exact
        f["valid_structure_and_label"] = f.exact.notna() & np.isfinite(f.logS) & solvents.exact.notna()
        for split in exact:
            f[f"exact_overlap_{split}"] = f.exact.isin(exact[split])
            f[f"parent_overlap_{split}"] = f.parent.isin(parents[split])
        f["protected_parent"] = f.parent.isin(protected)
        f["new_exact"] = f.exact.notna() & ~f.exact.isin(all_exact)
        f["new_parent"] = f.parent.notna() & ~f.parent.isin(all_parents)
        chemistry = ["single_component", "uncharged", "supported_elements", "organic", "no_radicals"]
        f["chemistry_screen"] = f[chemistry].all(axis=1)
        f["solvent_screen"] = solvents[["single_component", "uncharged", "supported_elements", "no_radicals"]].all(axis=1)
        f["candidate"] = f.valid_structure_and_label & f.parent.notna() & f.chemistry_screen & f.solvent_screen & f.quality_ok & ~f.protected_parent
        f["new_candidate"] = f.candidate & f.new_parent
        f["explicit_row_temperature"] = np.isfinite(f.temperature_K) & ~f.source_temperature_assumption
        f["source"] = name
        f.to_csv(OUT / f"{name}_audit.csv.gz", index=False)
        valid = f.loc[f.valid_structure_and_label]
        summary[name] = {"rows": len(f), "valid_rows": len(valid), "unique_exact_solutes": int(valid.exact.nunique()),
            "exact_overlap_solutes": {s: int(valid.loc[valid[f"exact_overlap_{s}"]].exact.nunique()) for s in exact},
            "parent_overlap_solutes": {s: int(valid.loc[valid[f"parent_overlap_{s}"]].parent.nunique()) for s in parents},
            "new_exact_solutes": int(valid.loc[valid.new_exact].exact.nunique()),
            "new_parent_solutes": int(valid.loc[valid.new_parent].parent.nunique()),
            "protected_parent_rows": int(f.protected_parent.sum()),
            "candidate_rows": int(f.candidate.sum()), "candidate_new_parent_rows": int(f.new_candidate.sum()),
            "candidate_new_parent_solutes": int(f.loc[f.new_candidate].parent.nunique()),
            "candidate_new_rows_with_explicit_temperature": int((f.new_candidate & f.explicit_row_temperature).sum()),
            "raw_rows_missing_explicit_temperature": int((~f.explicit_row_temperature).sum()),
            "chemistry_screen_failure_rows": {c: int((~f[c]).sum()) for c in chemistry},
            "parent_normalization_failure_rows": int((f.exact.notna() & f.parent.isna()).sum()),
            "quality_screen_failure_rows": int((~f.quality_ok).sum()),
            "quality_groups": {str(k): int(v) for k, v in f.quality_group.value_counts(dropna=False).items()}}
        audited.append(f)
    combined = pd.concat(audited, ignore_index=True)
    new = combined.loc[combined.new_candidate].copy()
    # Keep all provenance for the audit; a molecule listed in two collections is not two new molecules.
    combined.to_csv(OUT / "all_sources_audit.csv.gz", index=False)
    aqueous = new.loc[new.canonical_solvent.eq("O")]
    organic = new.loc[~new.canonical_solvent.eq("O")]
    primary = new.loc[~new.source.eq("AqSolDBc_mirror")]
    union = {"all_sources_new_candidate_parent_solutes": int(new.parent.nunique()),
             "primary_sources_new_candidate_parent_solutes": int(primary.parent.nunique()),
             "aqueous_new_candidate_parent_solutes": int(aqueous.parent.nunique()),
             "nonwater_new_candidate_parent_solutes": int(organic.parent.nunique()),
             "new_candidate_parent_solutes_with_explicit_row_temperature": int(new.loc[new.explicit_row_temperature].parent.nunique()),
             "AqSolDB_SolProp_AqueousSolu_candidate_parent_intersection": int(len(
                 set(new.loc[new.source.eq("AqSolDB"), "parent"]) &
                 set(new.loc[new.source.eq("SolProp_AqueousSolu"), "parent"])))}
    result = {"datasets": summary, "union": union,
              "identity_policy": "RDKit exact canonical isomeric SMILES plus conservative fragment-parent, uncharged, stereo-free canonical tautomer keys for overlap screening only. Labels are never transferred between salt or protonation states.",
              "candidate_policy": "Valid finite label; single component; no formal atomic charges or radicals; carbon-containing solute; only H,C,N,O,F,P,S,Cl,Br,I; compatible single-component solvent; quality screen; no validation/test parent overlap. Candidate does not mean compatible intrinsic solubility or training approved.",
              "quality_policy": "AqSolDB excludes G2/G4 disagreements; SolProp aqueous requires reported aggregate SD <=0.5 (singletons may have SD=0); CombiSolu excludes high-mole-fraction/density warnings and flags known pressure >20 kPa from 101.325 for review; missing temperature units remain unknown.",
              "training_started": False}
    (OUT / "summary.json").write_text(json.dumps(result, indent=2))
    provenance = {str(p.relative_to(ROOT)): {"bytes": p.stat().st_size,
                  "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                  for p in RAW.rglob("*") if p.is_file() and p.suffix in (".csv", ".txt", ".xlsx", ".zip")}
    (OUT / "checksums.json").write_text(json.dumps(provenance, indent=2))
    print(json.dumps({"datasets": {k:{key:v for key,v in d.items() if key not in ("quality_groups", "chemistry_screen_failure_rows")} for k,d in summary.items()}, "union":union},indent=2),flush=True)
    return result


def finish_report():
    result = json.loads((OUT / "summary.json").read_text())
    f = pd.read_csv(OUT / "all_sources_audit.csv.gz")
    base = pd.read_csv(ROOT / "data/processed/dataset.csv.gz")
    # Same rounded conditions are potential duplicate observations, not proof of
    # equivalent pH, solid form, pressure or original experimental provenance.
    base["temperature_key"] = base.temperature.round(2)
    reference = base.groupby(["solute_smiles", "solvent_smiles", "temperature_key"]).logS.median()
    conditions = []
    for row in f.itertuples():
        if row.explicit_row_temperature and pd.notna(row.exact):
            key = (row.exact, row.canonical_solvent, round(row.temperature_K, 2))
            if key in reference:
                conditions.append({"source": row.source, "source_id": row.source_id,
                    "solute_smiles": row.exact, "solvent_smiles": row.canonical_solvent,
                    "temperature_K": row.temperature_K, "external_logS": row.logS,
                    "existing_median_logS": float(reference[key]),
                    "absolute_logS_difference": abs(row.logS - reference[key])})
    matches = pd.DataFrame(conditions)
    matches.to_csv(OUT / "potential_existing_condition_matches.csv", index=False)
    result["potential_condition_matches"] = {} if matches.empty else {
        source: {"rows": len(group), "median_absolute_logS_difference": float(group.absolute_logS_difference.median()),
                 "rows_above_0_5_logS_difference": int(group.absolute_logS_difference.gt(.5).sum())}
        for source, group in matches.groupby("source")}
    result["condition_match_policy"] = "Exact canonical solute and solvent, temperature rounded to 0.01 K; compare with existing median logS, without assuming identical pH, solid form, pressure or provenance."
    (OUT / "summary.json").write_text(json.dumps(result, indent=2))
    datasets, union = result["datasets"], result["union"]
    text = ["# Additional solubility data audit", "",
        "This audit measures potential new chemical coverage from AqSolDB and the experimental solubility tables in SolProp. "
        "The existing BigSolDB split, labels, preprocessing and model checkpoints are unchanged. No additional training was started.", "",
        "## Potential new chemical coverage", "",
        "Counts below use conservative parent identities after fragment selection, neutralization, removal of stereochemistry and tautomer canonicalization. "
        "These keys screen overlap only; they do not justify assigning a salt's measured solubility to its neutral parent.", "",
        "| Collection | Rows | New parent solutes before screening | New parent solutes after screening | New candidate rows | Explicit row temperatures in new candidates |",
        "|---|---:|---:|---:|---:|---:|"]
    for name, d in datasets.items():
        text.append(f"| {name} | {d['rows']:,} | {d['new_parent_solutes']:,} | {d['candidate_new_parent_solutes']:,} | {d['candidate_new_parent_rows']:,} | {d['candidate_new_rows_with_explicit_temperature']:,} |")
    text += ["", f"The union of screened new parent solutes across the primary collections is **{union['primary_sources_new_candidate_parent_solutes']:,}**. "
             f"AqSolDB and SolProp AqueousSolu share **{union['AqSolDB_SolProp_AqueousSolu_candidate_parent_intersection']:,}** of their screened new parent solutes; their counts must not be added. "
             f"Across all audited collections, **{union['nonwater_new_candidate_parent_solutes']:,}** screened new parent solutes have nonwater measurements. "
             f"Only **{union['new_candidate_parent_solutes_with_explicit_row_temperature']:,}** have new candidate records with explicit per-row temperatures.", "",
        "A candidate passes structural, label, overlap and selected quality checks; it is not an approved thermodynamic-solubility label. "
        "The screen requires a single-component carbon-containing solute without formal atomic charges or radicals and elements restricted to H, C, N, O, F, P, S, Cl, Br and I. "
        "This deliberately excludes some chemistry that the current implementation could technically encode.", "",
        "## Overlap with the frozen benchmark", "",
        "| Collection | Exact training overlaps | Exact validation overlaps | Exact test overlaps | Rows excluded by validation or test parent overlap |",
        "|---|---:|---:|---:|---:|"]
    for name, d in datasets.items():
        overlap = d["exact_overlap_solutes"]
        text.append(f"| {name} | {overlap['train']:,} | {overlap['validation']:,} | {overlap['test']:,} | {d['protected_parent_rows']:,} |")
    text += ["", "Exact overlap counts are unique canonical solutes. Parent screening is more conservative and also catches many alternate salts, charge states, stereoisomers and tautomers. "
        "All validation/test parent matches are excluded from candidates, including any that also resemble training structures. "
        "Parent standardization is an operational matching rule and is not a complete chemical-equivalence guarantee.", "",
        "## Label compatibility and data quality", "",
        "**AqSolDB:** 9,982 curated aqueous entries with no per-row temperature, pH or solid-form fields in the downloaded table. "
        "The Solubility column is used as the target; calculated descriptors are not mistaken for measurements. "
        "G2 and G4 indicate disagreement among reported values and are excluded by this screen. G1 is a single observation, not evidence of high reliability. "
        "The curation code uses a prediction to choose between some competing observations, so group labels should not be interpreted as independent experimental validation. "
        "Do not silently assign all rows 298 K or treat apparent aqueous solubility as uniformly intrinsic solubility.", "",
        "**SolProp AqueousSolu:** 11,804 rows. The collection README describes aqueous solubility at 298 K, but the file aggregates sources and does not supply a measurement temperature or pH per row. "
        "The 298 K value is retained as source-level metadata, explicitly marked as such. Screening requires aggregate SD ≤0.5 log units; singleton SD=0 does not establish zero uncertainty. "
        "Source strings show substantial reuse of AqSolDB/OChem and other collections; these are not 11,804 independent new measurements.", "",
        "**SolProp CombiSolu:** the main table contains 4,953 rows and the HighT table 1,306. "
        "The experimental_logS [mol/L] field supplies experimental labels; model-prediction files and computed free energies are excluded. "
        "Rows with missing temperature units remain unknown. High-mole-fraction conversion warnings and density warnings fail the quality screen. "
        "Known pressures more than 20 kPa from 101.325 kPa, or unrecognized units on known pressures, are sent to review because the current model has no pressure input. "
        "This is an audit threshold, not a universal thermodynamic compatibility criterion. Even remaining molar conversions can differ from BigSolDB because of density and concentration conventions, especially outside dilute solution.", "",
        "**AqSolDBc comparison:** a downstream FASTPROP benchmark mirror was also inspected as a quality reference. "
        "It uses curated structures and contains flags such as composition and identified errors, but is not treated as a new independent source or a verified copy of every field in the original 2024 release. "
        "Original provenance and ionization assumptions should be checked before using it for training.", "",
        "## Potential repeated observations", ""]
    for source, stats in result["potential_condition_matches"].items():
        text.append(f"- {source}: {stats['rows']:,} rows match an existing solute, solvent and temperature rounded to 0.01 K; "
                    f"median absolute label difference {stats['median_absolute_logS_difference']:.3f} log units; "
                    f"{stats['rows_above_0_5_logS_difference']:,} differ by more than 0.5 log units.")
    text += ["", "Condition matches are duplicate candidates, not necessarily the same experiment. Differences may reflect pH, solid form, pressure, conversion methods or original source data. "
        "They should not be automatically relabeled or averaged. Records from overlapping papers must also be checked by provenance before a final training merge.", "",
        "## Recommendation", "",
        "The strongest additional experimental coverage is aqueous chemistry. It can support a separate aqueous auxiliary task or a carefully filtered pretraining stage while BigSolDB remains the target for general solvent and temperature prediction. "
        "Preserve missing-condition flags and remove protected solutes before training. Do not interpret a large union of aqueous molecules as an equivalent expansion of general multi-solvent coverage. "
        "Prioritize a small compatibility-controlled comparison before a large ensemble retraining. If the multi-solvent increment is small, CombiSolv-QM is a separate task-relevant transfer-learning option, not extra measured logS labels.", "",
        "## Provenance and reproducibility", "",
        "AqSolDB was downloaded from the authors' repository at the commit in aqsoldb_provenance.json because the Harvard Dataverse API returned HTTP 403. "
        "The full SolProp v1.2 archive was downloaded from Zenodo and its MD5 verified as 677d6f107df6fbd0e6d3963e32f06bdb. "
        "Selected experimental tables were independently read through ZIP members, which verifies member CRCs. Raw files, checksums, per-row exclusion flags and summaries are saved under data/external_audit.", "",
        "- [AqSolDB authors repository](https://github.com/mcsorkun/AqSolDB)",
        "- [SolProp primary dataset and documentation](https://zenodo.org/records/5970538)",
        "- [Later aqueous solubility curation study](https://doi.org/10.1038/s41597-024-03105-6)",
        "- [AqSolDBc benchmark mirror](https://github.com/JacksonBurns/fastprop_llompart)", "",
        f"[Machine readable summary]({OUT / 'summary.json'}) · [Per-row audit flags]({OUT / 'all_sources_audit.csv.gz'})", ""]
    (ROOT / "report/external_data_audit.md").write_text("\n".join(text))
    print("Audit report written", flush=True)


if __name__ == "__main__":
    audit()
    finish_report()
