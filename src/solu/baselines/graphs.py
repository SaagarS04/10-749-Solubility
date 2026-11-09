"""SMILES -> torch_geometric.data.Data, following the Oxford Protein Informatics Group (blopig) post
"How to turn a SMILES string into a molecular graph for PyTorch Geometric" (2022).

Atom features (one-hot unless noted): element {C,N,O,S,F,Cl,Br,I,P,B,Si,Se,other}, heavy-atom degree
{0..4, >4}, formal charge {-3..3, extreme}, hybridisation {S,SP,SP2,SP3,SP3D,SP3D2,other}, aromatic (1),
in ring (1), total H count {0..4, >4}, chirality tag {unspecified, CW, CCW, other}, plus scaled atomic
mass and scaled van der Waals radius. Bond features: type {single,double,triple,aromatic}, conjugated,
in ring, stereo {Z, E, any, none}. Edges are bidirectional.
"""
from __future__ import annotations

import numpy as np
import torch
from rdkit import Chem
from torch_geometric.data import Data

ELEMENTS = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Si", "Se", "Unknown"]
DEGREES = [0, 1, 2, 3, 4, "MoreThanFour"]
CHARGES = [-3, -2, -1, 0, 1, 2, 3, "Extreme"]
HYBRIDISATIONS = ["S", "SP", "SP2", "SP3", "SP3D", "SP3D2", "OTHER"]
HYDROGENS = [0, 1, 2, 3, 4, "MoreThanFour"]
CHIRALITY = ["CHI_UNSPECIFIED", "CHI_TETRAHEDRAL_CW", "CHI_TETRAHEDRAL_CCW", "CHI_OTHER"]
BOND_TYPES = [Chem.rdchem.BondType.SINGLE, Chem.rdchem.BondType.DOUBLE, Chem.rdchem.BondType.TRIPLE, Chem.rdchem.BondType.AROMATIC]
STEREO = ["STEREOZ", "STEREOE", "STEREOANY", "STEREONONE"]
_PT = Chem.GetPeriodicTable()


def one_hot(value, choices, fallback=None) -> list[float]:
    if value not in choices:
        value = fallback if fallback is not None else choices[-1]
    return [float(value == c) for c in choices]


def atom_features(atom: Chem.Atom) -> list[float]:
    symbol = atom.GetSymbol() if atom.GetSymbol() in ELEMENTS else "Unknown"
    degree = atom.GetDegree() if atom.GetDegree() <= 4 else "MoreThanFour"
    charge = atom.GetFormalCharge() if -3 <= atom.GetFormalCharge() <= 3 else "Extreme"
    hybrid = str(atom.GetHybridization()) if str(atom.GetHybridization()) in HYBRIDISATIONS else "OTHER"
    n_h = atom.GetTotalNumHs() if atom.GetTotalNumHs() <= 4 else "MoreThanFour"
    chirality = str(atom.GetChiralTag()) if str(atom.GetChiralTag()) in CHIRALITY else "CHI_OTHER"
    mass_scaled = (atom.GetMass() - 10.812) / 116.092
    vdw_scaled = (_PT.GetRvdw(atom.GetAtomicNum()) - 1.5) / 0.6
    return (one_hot(symbol, ELEMENTS) + one_hot(degree, DEGREES) + one_hot(charge, CHARGES) + one_hot(hybrid, HYBRIDISATIONS)
            + [float(atom.GetIsAromatic()), float(atom.IsInRing())] + one_hot(n_h, HYDROGENS) + one_hot(chirality, CHIRALITY)
            + [mass_scaled, vdw_scaled])


def bond_features(bond: Chem.Bond) -> list[float]:
    stereo = str(bond.GetStereo()) if str(bond.GetStereo()) in STEREO else "STEREONONE"
    return one_hot(bond.GetBondType(), BOND_TYPES) + [float(bond.GetIsConjugated()), float(bond.IsInRing())] + one_hot(stereo, STEREO)


N_ATOM_FEATURES = len(atom_features(Chem.MolFromSmiles("C").GetAtomWithIdx(0)))
N_BOND_FEATURES = len(bond_features(Chem.MolFromSmiles("CC").GetBondWithIdx(0)))


def smiles_to_data(smiles: str, y: float | None = None) -> Data:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse {smiles!r}")
    x = torch.tensor(np.array([atom_features(a) for a in mol.GetAtoms()], dtype=np.float32))
    src, dst, attrs = [], [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        feats = bond_features(bond)
        src += [i, j]
        dst += [j, i]
        attrs += [feats, feats]
    edge_index = torch.tensor([src, dst], dtype=torch.long) if src else torch.zeros((2, 0), dtype=torch.long)
    edge_attr = torch.tensor(np.array(attrs, dtype=np.float32)) if attrs else torch.zeros((0, N_BOND_FEATURES), dtype=torch.float32)
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    if y is not None:
        data.y = torch.tensor([float(y)], dtype=torch.float32)
    return data
