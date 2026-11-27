"""Prepare an auxiliary aqueous task; do not mix it into the BigSolDB target."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors


def prepare(root):
    audit = root / "data/external_audit"
    source_path = audit / "raw/solprop/SolProp_v1.2__Data__AqueousSolu.csv"
    source = pd.read_csv(source_path).reset_index().rename(columns={"index": "source_id"})
    frame = pd.read_csv(audit / "SolProp_AqueousSolu_audit.csv.gz")
    frame = frame.loc[frame.new_candidate].copy()
    frame = frame.merge(source[["source_id", "count", "logS_aq_std", "general data source"]],
                        on="source_id", validate="one_to_one")
    aq = pd.read_csv(audit / "AqSolDB_audit.csv.gz")
    aq = aq.loc[aq.new_candidate, ["exact", "logS"]]
    matched = frame[["source_id", "exact", "logS"]].merge(aq, on="exact", suffixes=("_solprop", "_aq"))
    matched["difference"] = (matched.logS_solprop - matched.logS_aq).abs()
    disagreements = set(matched.loc[matched.difference.gt(.5), "source_id"])
    frame["cross_source_disagreement"] = frame.source_id.isin(disagreements)
    frame["molecular_weight"] = frame.exact.map(lambda s: Descriptors.MolWt(Chem.MolFromSmiles(s)))
    frame["implied_g_per_L"] = np.power(10., frame.logS) * frame.molecular_weight
    # A deliberately conservative review threshold, not a universal density bound.
    frame["mass_concentration_review"] = frame.implied_g_per_L.gt(3000.)
    review = frame.loc[frame.cross_source_disagreement | frame.mass_concentration_review].copy()
    clean = frame.loc[~frame.cross_source_disagreement & ~frame.mass_concentration_review].copy()
    # Select an actual measured structure/label; never average across states.
    clean = clean.sort_values(["parent", "count", "logS_aq_std", "source_id"],
                              ascending=[True, False, True, True])
    representatives = clean.drop_duplicates("parent", keep="first").copy()
    parents = np.array(sorted(representatives.parent))
    rng = np.random.default_rng(42)
    rng.shuffle(parents)
    n_validation = round(.1 * len(parents))
    validation = set(parents[:n_validation])
    representatives["auxiliary_split"] = np.where(representatives.parent.isin(validation), "validation", "train")
    representatives["solute_smiles"] = representatives.exact
    representatives["aqueous_logS"] = representatives.logS
    representatives["nominal_temperature_K"] = 298.
    representatives["row_temperature_known"] = False
    representatives["pH_known"] = False
    assert not representatives.protected_parent.any()
    assert representatives.parent.is_unique
    assert not set(representatives.loc[representatives.auxiliary_split.eq("train"), "parent"]) & validation
    out = root / "data/pretraining/aqueous_pilot"
    out.mkdir(parents=True, exist_ok=True)
    representatives.to_csv(out / "dataset.csv.gz", index=False)
    review.to_csv(out / "quarantined_records.csv", index=False)
    metadata = {"source": "SolProp v1.2 AqueousSolu", "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
                "candidate_records_before_extra_review": len(frame),
                "candidate_parent_solutes_before_extra_review": int(frame.parent.nunique()),
                "quarantined_records": len(review),
                "cross_source_disagreement_records": int(frame.cross_source_disagreement.sum()),
                "mass_concentration_review_records": int(frame.mass_concentration_review.sum()),
                "selected_actual_source_records": len(representatives),
                "split_counts": representatives.auxiliary_split.value_counts().to_dict(),
                "selected_records_with_multiple_distinct_reported_values": int(representatives['count'].ge(2).sum()),
                "representative_policy": "Prefer more distinct reported values, then lower aggregate SD, then source ID; preserve the actual exact structure and its label, never assign a parent-averaged label.",
                "protection": "Only candidates whose parent is absent from every BigSolDB split; external train/validation split grouped by parent.",
                "conditions": "Nominal 298 K comes from the collection description; no per-row temperature or pH. An auxiliary task without temperature input, not additional BigSolDB rows.",
                "note": "Counts of distinct values are not counts of independent experimental replicates. Cross-source agreement is not independent confirmation when collections reuse records.",
                "training_started": False}
    (out / "manifest.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))
    return metadata


if __name__ == "__main__":
    prepare(Path(__file__).resolve().parents[1])
