"""Graph featurisation checks (AGENT_PLAN Stage 3.5): agreement with torch_geometric.utils.from_smiles on
atom/edge counts, plus hand-checked molecules."""
import pytest
import torch
from torch_geometric.utils import from_smiles

from solu.baselines.graphs import N_ATOM_FEATURES, N_BOND_FEATURES, smiles_to_data


@pytest.mark.parametrize("smiles", ["c1ccccc1", "CCO", "CC(=O)O", "C1CC1", "O=C(O)c1ccccc1O", "C[C@H](N)C(=O)O", "ClC(Cl)(Cl)Cl", "C"])
def test_matches_from_smiles_counts(smiles):
    ours, ref = smiles_to_data(smiles), from_smiles(smiles)
    assert ours.num_nodes == ref.num_nodes
    assert ours.edge_index.shape == ref.edge_index.shape
    assert ours.x.shape == (ours.num_nodes, N_ATOM_FEATURES)
    assert ours.edge_attr.shape == (ours.edge_index.shape[1], N_BOND_FEATURES)


def test_benzene():
    d = smiles_to_data("c1ccccc1")
    assert d.num_nodes == 6 and d.edge_index.shape[1] == 12  # 6 bonds, bidirectional
    aromatic_col = 13 + 6 + 8 + 7  # after element, degree, charge, hybridisation one-hots
    assert torch.all(d.x[:, aromatic_col] == 1)  # all atoms aromatic
    assert torch.all(d.edge_attr[:, 3] == 1)  # all bonds aromatic (4th bond-type slot)


def test_ethanol():
    d = smiles_to_data("CCO")
    assert d.num_nodes == 3 and d.edge_index.shape[1] == 4
    assert torch.all(d.edge_attr[:, 0] == 1)  # single bonds
    assert d.x[2, 2] == 1  # third atom is oxygen (element slot 2)


def test_acetic_acid():
    d = smiles_to_data("CC(=O)O")
    assert d.num_nodes == 4 and d.edge_index.shape[1] == 6
    assert int(d.edge_attr[:, 1].sum()) == 2  # one double bond, both directions
    assert int(d.edge_attr[:, 0].sum()) == 4  # two single bonds, both directions


def test_edges_are_bidirectional_and_target_attached():
    d = smiles_to_data("CCO", y=-1.5)
    pairs = set(map(tuple, d.edge_index.t().tolist()))
    assert all((j, i) in pairs for i, j in pairs)
    assert float(d.y) == -1.5


def test_deterministic():
    a, b = smiles_to_data("O=C(O)c1ccccc1O"), smiles_to_data("O=C(O)c1ccccc1O")
    assert torch.equal(a.x, b.x) and torch.equal(a.edge_index, b.edge_index) and torch.equal(a.edge_attr, b.edge_attr)
