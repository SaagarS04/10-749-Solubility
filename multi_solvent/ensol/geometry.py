"""Cached RDKit conformers and distance-augmented molecular graphs."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
import torch

from ensol.features import smiles_to_graph
from ensol.model import EnSolModel


def spatial_graph(smiles, positions, cutoff=4.5):
    graph = smiles_to_graph(smiles)
    valid = positions is not None
    if valid:
        positions = torch.as_tensor(positions, dtype=torch.float32)
        if positions.shape != (len(graph.x), 3):
            raise ValueError("Conformer and graph atom order/size differ")
        distance_matrix = torch.cdist(positions, positions)
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        fragment_ids = torch.empty(len(graph.x), dtype=torch.long)
        for fragment_id, atoms in enumerate(Chem.GetMolFrags(mol)):
            fragment_ids[list(atoms)] = fragment_id
        same_fragment = fragment_ids[:, None] == fragment_ids[None, :]
        spatial = torch.nonzero((distance_matrix < cutoff) & (distance_matrix > 1.e-5) & same_fragment).t()
        bond_map = {(int(a), int(b)): feature for (a, b), feature in
                    zip(graph.edge_index.t(), graph.edge_attr)}
        pairs = sorted(set(bond_map).union(map(tuple, spatial.t().tolist())))
        edges = torch.tensor(pairs, dtype=torch.long).t().contiguous()
        bonds = torch.stack([bond_map.get(pair, torch.zeros(6)) for pair in pairs])
        distances = torch.linalg.vector_norm(positions[edges[0]] - positions[edges[1]], dim=-1)
        centers = torch.linspace(0, cutoff, 16)
        rbf = torch.exp(-0.5 * ((distances[:, None] - centers) / (cutoff / 15)) ** 2)
        graph.edge_index = edges
        graph.edge_attr = torch.cat((bonds, rbf, torch.ones(len(pairs), 1)), dim=1)
        graph.pos = positions
    else:
        # Explicit topology-only fallback: no fabricated distances.
        graph.edge_attr = torch.cat((graph.edge_attr, torch.zeros(len(graph.edge_attr), 17)), dim=1)
        graph.pos = torch.zeros(len(graph.x), 3)
    graph.geometry_valid = torch.tensor([valid])
    return graph


def bonded_geometry_graph(smiles, cached):
    """Preserve chemical edge order/connectivity and append only bond distances."""
    graph = smiles_to_graph(smiles)
    valid = bool(cached.geometry_valid.item())
    graph.pos = cached.pos.clone()
    graph.geometry_valid = cached.geometry_valid.clone()
    distances = torch.zeros(len(graph.edge_attr), 16)
    if valid:
        lengths = torch.linalg.vector_norm(graph.pos[graph.edge_index[0]] - graph.pos[graph.edge_index[1]], dim=-1)
        centers = torch.linspace(0, 4.5, 16)
        distances = torch.exp(-0.5 * ((lengths[:, None] - centers) / 0.3) ** 2)
    graph.edge_attr = torch.cat((graph.edge_attr, distances,
        torch.full((len(graph.edge_attr), 1), float(valid))), dim=1)
    return graph


def expand_baseline_weights(model, source_state):
    """Copy baseline weights, padding only new edge-feature columns with zeros."""
    target = model.state_dict()
    expanded = []
    for name, value in target.items():
        original = source_state[name]
        if value.shape == original.shape:
            target[name] = original.clone()
        elif name in ("solute_encoder.gate_conv.lin1.weight", "solvent_encoder.gate_conv.lin1.weight"):
            if original.shape[1] + 17 != value.shape[1] or original.shape[0] != value.shape[0]:
                raise ValueError(f"Unexpected expansion for {name}")
            padded = torch.zeros_like(value)
            padded[:, :original.shape[1]] = original
            target[name] = padded
            expanded.append(name)
        else:
            raise ValueError(f"Unexpected changed tensor: {name}")
    model.load_state_dict(target)
    return expanded


def generate_one(smiles):
    started = time.monotonic()
    seed = int(hashlib.sha256(smiles.encode()).hexdigest()[:7], 16)
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    info = {"seed": seed, "method": "ETKDGv3 + MMFF94", "requested_conformers": 10}
    positions = None
    try:
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        params.numThreads = 1
        params.pruneRmsThresh = 0.5
        params.maxIterations = 200
        ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=10, params=params))
        if not ids:
            params.useRandomCoords = True
            ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=10, params=params))
        info["embedded_conformers"] = len(ids)
        if not ids:
            info["method"] = "topology-only fallback: embedding failed"
        elif AllChem.MMFFHasAllMoleculeParams(mol):
            energies = AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=500)
            successful = [(float(energy), cid) for cid, (status, energy) in zip(ids, energies)
                          if status == 0 and np.isfinite(energy)]
            info["converged_conformers"] = len(successful)
            if successful:
                energy, selected = min(successful)
                info.update(selected_id=selected, energy_kcal_mol=energy)
                positions = mol.GetConformer(selected).GetPositions().copy()
            else:
                info["method"] = "ETKDG fallback: no converged MMFF conformer"
                positions = mol.GetConformer(ids[0]).GetPositions().copy()
        else:
            info["method"] = "ETKDG fallback: MMFF unsupported"
            positions = mol.GetConformer(ids[0]).GetPositions().copy()
    except Exception as error:
        info["method"] = "topology-only fallback: exception"
        info["error"] = str(error)
    info["seconds"] = time.monotonic() - started
    return smiles, spatial_graph(smiles, positions), info


class GeometryEnSol(EnSolModel):
    """Same encoders/readout with distance edges; vary only attention placement."""
    def __init__(self, training_temperatures, hidden_dim=256, order="early"):
        super().__init__(training_temperatures, hidden_dim=hidden_dim, bond_features=23)
        if order not in ("early", "late"):
            raise ValueError(order)
        self.geometry_order = order

    @staticmethod
    def encode(encoder, nodes, graph):
        nodes = EnSolModel._local_update(encoder, nodes, graph)
        for conv, gru in zip(encoder.atom_convs, encoder.atom_grus):
            nodes = gru(torch.nn.functional.elu(conv(nodes, graph.edge_index)), nodes).relu()
        return nodes

    def forward(self, solute_graphs, solvent_graphs, temperature):
        solute = self.solute_embedding(solute_graphs.x)
        solvent = self.solvent_embedding(solvent_graphs.x)
        if self.geometry_order == "early":
            solute, solvent = self._cross_attention(solute, solute_graphs.batch, solvent, solvent_graphs.batch)
        solute = self.encode(self.solute_encoder, solute, solute_graphs)
        solvent = self.encode(self.solvent_encoder, solvent, solvent_graphs)
        if self.geometry_order == "late":
            solute, solvent = self._cross_attention(solute, solute_graphs.batch, solvent, solvent_graphs.batch)
        solute = self._pool(self.solute_encoder, solute, solute_graphs.batch)
        solvent = self._pool(self.solvent_encoder, solvent, solvent_graphs.batch)
        return self.mixture_head(torch.cat((solute, self.temperature_film(solvent, temperature)), dim=-1))


def prepare():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    frame = pd.read_csv("data/processed/dataset.csv.gz")
    smiles = sorted(set(frame.solute_smiles).union(frame.solvent_smiles))
    cache, audit = {}, {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, (value, graph, info) in enumerate(pool.map(generate_one, smiles), 1):
            cache[value], audit[value] = graph, info
            print(f"conformers {index}/{len(smiles)}: {info['method']} ({info['seconds']:.1f}s)", flush=True)
    output = Path("data/processed/geometry")
    output.mkdir(parents=True, exist_ok=True)
    torch.save(cache, output / "graphs.pt")
    (output / "audit.json").write_text(json.dumps(audit, indent=2))
    print(f"saved {len(cache)} graphs; geometry valid: {sum(bool(g.geometry_valid.item()) for g in cache.values())}", flush=True)


if __name__ == "__main__":
    prepare()
