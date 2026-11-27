"""Independent full atom-message-passing blocks around cross-attention."""
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn.models import AttentiveFP

from ensol.model import EnSolModel


class AtomBlock(nn.Module):
    """All AttentiveFP atom updates, retaining atoms rather than pooling."""
    def __init__(self, hidden_dim, layers):
        super().__init__()
        encoder = AttentiveFP(hidden_dim, hidden_dim, hidden_dim, edge_dim=6,
                             num_layers=layers, num_timesteps=1)
        # Retain only trained atom modules; graph readout belongs after attention.
        self.lin1 = encoder.lin1
        self.gate_conv = encoder.gate_conv
        self.gru = encoder.gru
        self.atom_convs = encoder.atom_convs
        self.atom_grus = encoder.atom_grus

    def forward(self, nodes, graph):
        nodes = EnSolModel._local_update(self, nodes, graph)
        for conv, gru in zip(self.atom_convs, self.atom_grus):
            nodes = gru(F.elu(conv(nodes, graph.edge_index)), nodes).relu()
        return nodes


class StackedEnSol(EnSolModel):
    def __init__(self, training_temperatures, hidden_dim=256, order="sandwich"):
        super().__init__(training_temperatures, hidden_dim=hidden_dim)
        if order not in ("sandwich", "early"):
            raise ValueError(order)
        self.stacked_order = order
        self.solute_first = AtomBlock(hidden_dim, 2)
        self.solvent_first = AtomBlock(hidden_dim, 1)

    @staticmethod
    def second_block(encoder, nodes, graph):
        nodes = EnSolModel._local_update(encoder, nodes, graph)
        for conv, gru in zip(encoder.atom_convs, encoder.atom_grus):
            nodes = gru(F.elu(conv(nodes, graph.edge_index)), nodes).relu()
        return nodes

    def forward(self, solute_graphs, solvent_graphs, temperature):
        solute = self.solute_embedding(solute_graphs.x)
        solvent = self.solvent_embedding(solvent_graphs.x)
        if self.stacked_order == "early":
            solute, solvent = self._cross_attention(solute, solute_graphs.batch, solvent, solvent_graphs.batch)
        solute = self.solute_first(solute, solute_graphs)
        solvent = self.solvent_first(solvent, solvent_graphs)
        if self.stacked_order == "sandwich":
            solute, solvent = self._cross_attention(solute, solute_graphs.batch, solvent, solvent_graphs.batch)
        solute = self.second_block(self.solute_encoder, solute, solute_graphs)
        solvent = self.second_block(self.solvent_encoder, solvent, solvent_graphs)
        solute = self._pool(self.solute_encoder, solute, solute_graphs.batch)
        solvent = self._pool(self.solvent_encoder, solvent, solvent_graphs.batch)
        return self.mixture_head(torch.cat((solute, self.temperature_film(solvent, temperature)), dim=-1))
