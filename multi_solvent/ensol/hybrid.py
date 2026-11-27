"""Original EnSol with two compressed FASTSOLV descriptor branches."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from baseline.train import weighted_standardize
from ensol.model import EnSolModel, MixtureDensityHead


def attach_descriptors(frame, graph_cache, descriptor_path: Path, scaler_path: Path):
    table = pd.read_csv(descriptor_path)
    if table.smiles.duplicated().any():
        raise ValueError("Duplicate SMILES in descriptor table")
    names = table.columns[1:].tolist()
    if len(names) != 1613:
        raise ValueError(f"Expected 1613 FASTSOLV descriptors, got {len(names)}")
    lookup = {smiles: index for index, smiles in enumerate(table.smiles)}
    missing = set(graph_cache).difference(lookup)
    if missing:
        raise ValueError(f"Descriptors missing for {len(missing)} molecules")
    raw = table[names].to_numpy(dtype=np.float64)
    train = frame.loc[frame.split.eq("train")]
    scalers = {"descriptor_names": np.asarray(names)}
    for role in ("solute", "solvent"):
        indices = train[f"{role}_smiles"].map(lookup).to_numpy(dtype=np.int64)
        scaled, means, variances = weighted_standardize(raw, indices)
        if not np.isfinite(scaled).all():
            raise ValueError("Nonfinite scaled descriptors")
        scalers[f"{role}_feature_means"] = means
        scalers[f"{role}_feature_variances"] = variances
        for smiles, graph in graph_cache.items():
            setattr(graph, f"{role}_descriptors", torch.from_numpy(scaled[lookup[smiles]].copy()).unsqueeze(0))
    # Refuse to silently change preprocessing when resuming an existing run.
    if scaler_path.exists():
        with np.load(scaler_path) as saved:
            if set(saved.files) != set(scalers) or any(
                not np.array_equal(saved[key], value) for key, value in scalers.items()
            ):
                raise ValueError("Descriptor scalers differ from this run's saved preprocessing")
    else:
        np.savez_compressed(scaler_path, **scalers)
    return len(names)


class DescriptorEnSol(EnSolModel):
    def __init__(self, training_temperatures, hidden_dim=256, descriptor_count=1613, descriptor_dim=64):
        super().__init__(training_temperatures, hidden_dim=hidden_dim)
        def branch():
            return nn.Sequential(nn.Linear(descriptor_count, 128), nn.ReLU(),
                                 nn.Linear(128, descriptor_dim), nn.ReLU())
        self.solute_descriptor_encoder = branch()
        self.solvent_descriptor_encoder = branch()
        self.mixture_head = MixtureDensityHead(2 * hidden_dim + 2 * descriptor_dim)

    def forward(self, solute_graphs, solvent_graphs, temperature):
        graphs = self.encode_pair(solute_graphs, solvent_graphs, temperature)
        solute = self.solute_descriptor_encoder(solute_graphs.solute_descriptors)
        solvent = self.solvent_descriptor_encoder(solvent_graphs.solvent_descriptors)
        return self.mixture_head(torch.cat((graphs, solute, solvent), dim=-1))
