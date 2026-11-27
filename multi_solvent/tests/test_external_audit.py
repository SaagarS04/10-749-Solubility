from baseline.audit_external import identity
from rdkit.Chem.MolStandardize import rdMolStandardize


def test_conservative_overlap_key_protects_charge_salt_and_stereo_variants():
    assert identity("CC(=O)O")["parent"] == identity("CC(=O)[O-].[Na+]")["parent"]
    assert identity("C[C@H](O)C(=O)O")["parent"] == identity("C[C@@H](O)C(=O)O")["parent"]
    assert identity("CC(=O)O")["exact"] != identity("CC(=O)[O-].[Na+]")["exact"]
    assert not identity("CC(=O)[O-].[Na+]")["single_component"]
    assert not identity("[NH4+]")["uncharged"]
    assert identity("CCO")["supported_elements"]
    assert not identity("C[Si](C)(C)C")["supported_elements"]


def test_standardization_failure_is_flagged_instead_of_treated_as_new(monkeypatch):
    identity.cache_clear()
    def fail():
        raise ValueError("Unsupported normalization")
    monkeypatch.setattr(rdMolStandardize, "TautomerEnumerator", fail)
    row = identity("CCCCO")
    assert row["exact"] is not None
    assert row["parent"] is None
    assert row["normalization_error"] == "ValueError"
    identity.cache_clear()
