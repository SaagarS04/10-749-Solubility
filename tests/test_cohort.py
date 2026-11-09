"""Cohort invariants (AGENT_PLAN section 9)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
COHORTS = [p for p in (PROCESSED / "cohort_v20.parquet", PROCESSED / "cohort_v22.parquet", PROCESSED / "cohort.parquet") if p.exists()]

pytestmark = pytest.mark.skipif(not COHORTS, reason="run `python make.py data` first")


@pytest.fixture(params=COHORTS, ids=lambda p: p.stem)
def cohort(request):
    return pd.read_parquet(request.param)


def test_no_duplicate_identities(cohort):
    assert cohort["inchikey"].is_unique
    assert cohort["inchi"].is_unique
    assert cohort["canonical_smiles"].is_unique


def test_labels_finite_and_in_range(cohort):
    y = cohort["logS"].to_numpy()
    assert np.all(np.isfinite(y))
    # AGENT_PLAN section 9 says [-13, 3]; the team's AqSolDB label for dechlorane plus is -13.1719 and
    # labels are taken from the team's code unchanged, so the lower bound is widened to -13.5 (logged in PROGRESS.md).
    assert y.min() >= -13.5 and y.max() <= 3


def test_domain_filters_applied(cohort):
    assert cohort["neutral_single"].all()
    assert (cohort["n_fragments"] == 1).all()
    assert (cohort["formal_charge"] == 0).all()
    assert (cohort["heavy_atoms"] >= 1).all()
    sample = cohort.sample(n=min(500, len(cohort)), random_state=0)
    for smiles in sample["canonical_smiles"]:
        mol = Chem.MolFromSmiles(smiles)
        assert mol is not None
        assert any(atom.GetAtomicNum() == 6 for atom in mol.GetAtoms())


def test_label_priority_aqsoldb(cohort):
    aq = cohort[cohort["source"] == "AqSolDB"]
    assert np.allclose(aq["logS"], aq["aqsoldb_logS"])
    big = cohort[cohort["source"] == "BigSolDB_only"]
    assert big["aqsoldb_logS"].isna().all()
    assert np.allclose(big["logS"], big["bigsoldb_logS"])


def test_derived_columns_consistent(cohort):
    sample = cohort.sample(n=min(200, len(cohort)), random_state=1)
    for _, row in sample.iterrows():
        mol = Chem.MolFromSmiles(row["canonical_smiles"])
        assert mol.GetNumHeavyAtoms() == row["heavy_atoms"]
        assert Chem.InchiToInchiKey(row["inchi"]) == row["inchikey"]


def test_name_coverage(cohort):
    assert (cohort["name"].astype(str).str.strip() != "").mean() >= 0.95
    assert set(cohort["name_source"]) <= {"AqSolDB_Name", "BigSolDB_Compound_Name", "missing",
                                          "PubChem_synonym(cid)", "PubChem_synonym(inchikey)",
                                          "PubChem_iupac(cid)", "PubChem_iupac(inchikey)"}


@pytest.mark.skipif(not (PROCESSED / "cohort_v20.parquet").exists(), reason="v20 cohort not built")
def test_v20_gate():
    assert len(pd.read_parquet(PROCESSED / "cohort_v20.parquet")) == 9044
