from __future__ import annotations

from rdkit import Chem
from rdkit.Chem import rdchem
import torch
from torch_geometric.data import Data


# The official EnSol featurizer uses these compact lookup tables.
ELECTRONEGATIVITY = {
    1: 2.20,
    6: 2.55,
    7: 3.04,
    8: 3.44,
    9: 3.98,
    15: 2.19,
    16: 2.58,
    17: 3.16,
    35: 2.96,
    53: 2.66,
}

VDW_RADIUS = {
    1: 1.20,
    6: 1.70,
    7: 1.55,
    8: 1.52,
    9: 1.47,
    15: 1.80,
    16: 1.80,
    17: 1.75,
    35: 1.85,
    53: 1.98,
}


def smiles_to_graph(smiles: str) -> Data:
    """Convert a SMILES string to the 12-node/6-edge feature graph used by EnSol."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles!r}")
    mol = Chem.AddHs(mol)

    atom_features: list[list[float]] = []
    for atom in mol.GetAtoms():
        atomic_number = atom.GetAtomicNum()
        hybridization = atom.GetHybridization()
        atom_features.append(
            [
                float(atomic_number),
                ELECTRONEGATIVITY.get(atomic_number, 0.0),
                VDW_RADIUS.get(atomic_number, 1.5),
                float(atom.GetFormalCharge()),
                float(atom.GetIsAromatic()),
                float(atom.GetTotalNumHs()),
                float(atom.GetTotalValence()),
                float(atomic_number in (7, 8) and atom.GetTotalNumHs() > 0),
                float(atomic_number in (7, 8)),
                float(hybridization == rdchem.HybridizationType.SP),
                float(hybridization == rdchem.HybridizationType.SP2),
                float(hybridization == rdchem.HybridizationType.SP3),
            ]
        )

    edges: list[list[int]] = []
    edge_features: list[list[float]] = []
    for bond in mol.GetBonds():
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bond_type = bond.GetBondType()
        features = [
            float(bond_type == rdchem.BondType.SINGLE),
            float(bond_type == rdchem.BondType.DOUBLE),
            float(bond_type == rdchem.BondType.TRIPLE),
            float(bond_type == rdchem.BondType.AROMATIC),
            float(bond.GetIsConjugated()),
            float(bond.IsInRing()),
        ]
        edges.extend(([begin, end], [end, begin]))
        edge_features.extend((features, features))

    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_features, dtype=torch.float32)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 6), dtype=torch.float32)

    graph = Data(
        x=torch.tensor(atom_features, dtype=torch.float32),
        edge_index=edge_index,
        edge_attr=edge_attr,
    )
    graph.smiles = smiles
    return graph
