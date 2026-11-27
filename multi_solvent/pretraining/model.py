from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn.models import AttentiveFP


ATOM_TYPES = (6, 7, 8, 9, 15, 16, 17, 35, 53)
ATOM_TO_CLASS = {atomic_number: index for index, atomic_number in enumerate(ATOM_TYPES)}


class MaskedAttentiveFP(nn.Module):
    """EnSol-compatible solute message passing with atom and bond reconstruction heads."""

    def __init__(self, hidden_dim: int = 256):
        super().__init__()
        self.embedding = nn.Linear(12, hidden_dim)
        self.encoder = AttentiveFP(
            in_channels=hidden_dim,
            hidden_channels=hidden_dim,
            out_channels=hidden_dim,
            edge_dim=6,
            num_layers=2,
            num_timesteps=2,
        )
        self.atom_head = nn.Linear(hidden_dim, len(ATOM_TYPES))
        self.bond_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 4),
        )

    def encode_nodes(self, graphs) -> torch.Tensor:
        """Run the atom-level portion of PyG AttentiveFP before graph pooling."""
        nodes = self.embedding(graphs.x)
        nodes = F.leaky_relu(self.encoder.lin1(nodes))
        hidden = F.elu(self.encoder.gate_conv(nodes, graphs.edge_index, graphs.edge_attr))
        hidden = F.dropout(hidden, p=self.encoder.dropout, training=self.training)
        nodes = self.encoder.gru(hidden, nodes).relu()
        for convolution, gru in zip(self.encoder.atom_convs, self.encoder.atom_grus):
            hidden = F.elu(convolution(nodes, graphs.edge_index))
            hidden = F.dropout(hidden, p=self.encoder.dropout, training=self.training)
            nodes = gru(hidden, nodes).relu()
        return nodes

    def forward(
        self,
        graphs,
        atom_indices: torch.Tensor,
        bond_edge_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        nodes = self.encode_nodes(graphs)
        atom_logits = self.atom_head(nodes[atom_indices])
        sources = graphs.edge_index[0, bond_edge_indices]
        targets = graphs.edge_index[1, bond_edge_indices]
        source_nodes, target_nodes = nodes[sources], nodes[targets]
        symmetric_edge = torch.cat(
            (source_nodes + target_nodes, torch.abs(source_nodes - target_nodes)), dim=-1
        )
        bond_logits = self.bond_head(symmetric_edge)
        return atom_logits, bond_logits

    def transferable_state(self) -> dict:
        message_prefixes = ("lin1.", "gate_conv.", "gru.", "atom_convs.", "atom_grus.")
        message_state = {
            key: value.detach().cpu()
            for key, value in self.encoder.state_dict().items()
            if key.startswith(message_prefixes)
        }
        return {
            "solute_embedding_state": {
                key: value.detach().cpu() for key, value in self.embedding.state_dict().items()
            },
            "solute_message_passing_state": message_state,
            "atom_types": ATOM_TYPES,
        }


def mask_graph_batch(batch, mask_rate: float, generator: torch.Generator):
    """Mask heavy atoms and unique heavy-atom bonds, returning reconstruction targets."""
    masked = batch.clone()
    atom_indices: list[torch.Tensor] = []
    bond_indices: list[torch.Tensor] = []
    graph_count = int(batch.num_graphs)

    for graph_index in range(graph_count):
        candidates = torch.nonzero(
            (batch.batch == graph_index) & (batch.x[:, 0].long() != 1), as_tuple=False
        ).flatten()
        if len(candidates):
            count = max(1, round(mask_rate * len(candidates)))
            chosen = candidates[torch.randperm(len(candidates), generator=generator)[:count]]
            atom_indices.append(chosen)

    unique_edges = torch.arange(0, batch.edge_index.shape[1], 2)
    sources = batch.edge_index[0, unique_edges]
    targets = batch.edge_index[1, unique_edges]
    heavy_bonds = (batch.x[sources, 0].long() != 1) & (batch.x[targets, 0].long() != 1)
    for graph_index in range(graph_count):
        candidates = unique_edges[heavy_bonds & (batch.batch[sources] == graph_index)]
        if len(candidates):
            count = max(1, round(mask_rate * len(candidates)))
            chosen = candidates[torch.randperm(len(candidates), generator=generator)[:count]]
            bond_indices.append(chosen)

    atom_indices_tensor = torch.cat(atom_indices)
    bond_indices_tensor = torch.cat(bond_indices)
    atom_numbers = batch.x[atom_indices_tensor, 0].long().tolist()
    try:
        atom_targets = torch.tensor([ATOM_TO_CLASS[value] for value in atom_numbers], dtype=torch.long)
    except KeyError as error:
        raise ValueError(f"Unsupported GDB-17 atom type: {error.args[0]}") from error
    bond_targets = batch.edge_attr[bond_indices_tensor, :4].argmax(dim=-1).long()

    masked.x[atom_indices_tensor] = 0.0
    masked.edge_attr[bond_indices_tensor] = 0.0
    masked.edge_attr[bond_indices_tensor + 1] = 0.0
    return masked, atom_indices_tensor, atom_targets, bond_indices_tensor, bond_targets

