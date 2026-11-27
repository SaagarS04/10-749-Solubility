from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn.models import AttentiveFP
from torch_geometric.nn import global_add_pool


class CrossAttentionLayer(nn.Module):
    """Four-head node-level attention from one molecule to the other."""

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        if dim % num_heads:
            raise ValueError("Attention dimension must be divisible by the number of heads")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query_nodes: torch.Tensor, context_nodes: torch.Tensor) -> torch.Tensor:
        if query_nodes.numel() == 0 or context_nodes.numel() == 0:
            return torch.zeros_like(query_nodes)
        nq, dim = query_nodes.shape
        nk = context_nodes.shape[0]
        heads, head_dim = self.num_heads, self.head_dim
        query = self.q_proj(query_nodes).view(nq, heads, head_dim).permute(1, 0, 2)
        key = self.k_proj(context_nodes).view(nk, heads, head_dim).permute(1, 2, 0)
        value = self.v_proj(context_nodes).view(nk, heads, head_dim).permute(1, 0, 2)
        weights = F.softmax(torch.matmul(query, key) / math.sqrt(head_dim), dim=-1)
        attended = torch.matmul(self.dropout(weights), value)
        attended = attended.permute(1, 0, 2).contiguous().view(nq, dim)
        return self.out_proj(attended)


class TemperatureFiLM(nn.Module):
    """EnSol's quantile-RBF temperature encoding and affine FiLM modulation."""

    def __init__(self, embedding_dim: int, training_temperatures: np.ndarray, n_rbf: int = 10):
        super().__init__()
        temperatures = np.asarray(training_temperatures, dtype=np.float32)
        if temperatures.ndim != 1 or not np.isfinite(temperatures).all():
            raise ValueError("Training temperatures must be a finite one-dimensional array")
        mean = float(temperatures.mean())
        std = float(temperatures.std(ddof=0))
        if std <= 0:
            raise ValueError("Training temperatures must have nonzero variance")
        z_scores = (temperatures - mean) / std
        centers = np.quantile(z_scores, np.linspace(0.05, 0.95, n_rbf)).astype(np.float32)
        positive_spacings = np.diff(np.sort(np.unique(centers)))
        spacing = float(np.median(positive_spacings)) if len(positive_spacings) else 1.0

        self.register_buffer("temperature_mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("temperature_std", torch.tensor(std, dtype=torch.float32))
        self.register_buffer("rbf_centers", torch.tensor(centers, dtype=torch.float32))
        self.gamma = 1.0 / (2.0 * max(spacing, 1.0e-8) ** 2)
        self.overflow_boundary = float(centers.max())
        self.underflow_boundary = float(centers.min())
        self.network = nn.Sequential(
            nn.Linear(n_rbf + 2, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim * 2),
        )

    def encode(self, temperature: torch.Tensor) -> torch.Tensor:
        normalized = (temperature - self.temperature_mean) / (self.temperature_std + 1.0e-8)
        diff = normalized.unsqueeze(-1) - self.rbf_centers
        rbf = torch.exp(-self.gamma * diff.square())
        overflow = torch.log1p(F.relu(normalized - self.overflow_boundary))
        underflow = torch.log1p(F.relu(self.underflow_boundary - normalized))
        return torch.cat((rbf, overflow.unsqueeze(-1), underflow.unsqueeze(-1)), dim=-1)

    def forward(self, solvent_embedding: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:
        film = self.network(self.encode(temperature).to(solvent_embedding.device))
        gamma_raw, beta = film.chunk(2, dim=-1)
        gamma = 1.0 + torch.tanh(gamma_raw)
        return solvent_embedding * gamma + beta


class MixtureDensityHead(nn.Module):
    def __init__(self, input_dim: int, components: int = 3):
        super().__init__()
        self.components = components
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.ReLU(),
            nn.Linear(input_dim // 2, input_dim // 4),
        )
        self.mu = nn.Linear(input_dim // 4, components)
        self.log_sigma = nn.Linear(input_dim // 4, components)
        self.pi_logits = nn.Linear(input_dim // 4, components)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.trunk(inputs)
        mu = self.mu(hidden)
        # Exp matches the paper; clamping avoids numerical overflow without changing the usual range.
        sigma = torch.exp(self.log_sigma(hidden).clamp(-7.0, 7.0))
        pi = F.softmax(self.pi_logits(hidden), dim=-1)
        return mu, sigma, pi


def mixture_nll(
    target: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor, pi: torch.Tensor
) -> torch.Tensor:
    """Stable negative log likelihood for the Gaussian mixture."""
    target = target.unsqueeze(-1)
    log_prob = -0.5 * ((target - mu) / sigma).square() - torch.log(sigma) - 0.5 * math.log(2.0 * math.pi)
    return -torch.logsumexp(torch.log(pi.clamp_min(1.0e-12)) + log_prob, dim=-1).mean()


class EnSolModel(nn.Module):
    """Adopted EnSol architecture from Nguyen et al. (2026)."""

    def __init__(
        self,
        training_temperatures: np.ndarray,
        atom_features: int = 12,
        bond_features: int = 6,
        hidden_dim: int = 256,
        components: int = 3,
        attention_heads: int = 4,
        interaction_order: str = "early",
    ):
        super().__init__()
        if interaction_order not in ("early", "contextual"):
            raise ValueError("Unknown interaction ordering")
        self.interaction_order = interaction_order
        self.solute_embedding = nn.Linear(atom_features, hidden_dim)
        self.solvent_embedding = nn.Linear(atom_features, hidden_dim)
        self.solute_to_solvent = CrossAttentionLayer(hidden_dim, attention_heads)
        self.solvent_to_solute = CrossAttentionLayer(hidden_dim, attention_heads)
        self.solute_encoder = AttentiveFP(
            in_channels=hidden_dim,
            hidden_channels=hidden_dim,
            out_channels=hidden_dim,
            edge_dim=bond_features,
            num_layers=2,
            num_timesteps=2,
        )
        self.solvent_encoder = AttentiveFP(
            in_channels=hidden_dim,
            hidden_channels=hidden_dim,
            out_channels=hidden_dim,
            edge_dim=bond_features,
            num_layers=1,
            num_timesteps=1,
        )
        self.temperature_film = TemperatureFiLM(hidden_dim, training_temperatures)
        self.mixture_head = MixtureDensityHead(hidden_dim * 2, components)

    def _cross_attention(
        self,
        solute_nodes: torch.Tensor,
        solute_batch: torch.Tensor,
        solvent_nodes: torch.Tensor,
        solvent_batch: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        graphs = int(solute_batch.max().item()) + 1
        if graphs != int(solvent_batch.max().item()) + 1:
            raise ValueError("Solute and solvent batches must contain the same number of graphs")
        solute_output = torch.zeros_like(solute_nodes)
        solvent_output = torch.zeros_like(solvent_nodes)
        for graph_idx in range(graphs):
            solute_indices = torch.nonzero(solute_batch == graph_idx).squeeze(-1)
            solvent_indices = torch.nonzero(solvent_batch == graph_idx).squeeze(-1)
            solute_sample = solute_nodes[solute_indices]
            solvent_sample = solvent_nodes[solvent_indices]
            solute_output[solute_indices] = solute_sample + self.solvent_to_solute(solute_sample, solvent_sample)
            solvent_output[solvent_indices] = solvent_sample + self.solute_to_solvent(solvent_sample, solute_sample)
        return solute_output, solvent_output

    def forward(self, solute_graphs, solvent_graphs, temperature: torch.Tensor):
        return self.mixture_head(self.encode_pair(solute_graphs, solvent_graphs, temperature))

    def encode_pair(self, solute_graphs, solvent_graphs, temperature: torch.Tensor):
        solute, solvent = self.encode_graph_pair(solute_graphs, solvent_graphs)
        environment = self.temperature_film(solvent, temperature)
        return torch.cat((solute, environment), dim=-1)

    def encode_graph_pair(self, solute_graphs, solvent_graphs):
        solute_nodes = self.solute_embedding(solute_graphs.x)
        solvent_nodes = self.solvent_embedding(solvent_graphs.x)
        if self.interaction_order == "contextual":
            solute_nodes = self._local_update(self.solute_encoder, solute_nodes, solute_graphs)
            solvent_nodes = self._local_update(self.solvent_encoder, solvent_nodes, solvent_graphs)
        solute_nodes, solvent_nodes = self._cross_attention(
            solute_nodes, solute_graphs.batch, solvent_nodes, solvent_graphs.batch
        )
        if self.interaction_order == "contextual":
            # Use the solute's existing second layer after the interaction.
            for conv, gru in zip(self.solute_encoder.atom_convs, self.solute_encoder.atom_grus):
                hidden = F.elu(conv(solute_nodes, solute_graphs.edge_index))
                solute_nodes = gru(hidden, solute_nodes).relu()
            # The baseline solvent has only one layer. Reuse its weights to
            # propagate interaction context without adding model parameters.
            solvent_nodes = self._local_update(
                self.solvent_encoder, solvent_nodes, solvent_graphs, project=False
            )
            solute = self._pool(self.solute_encoder, solute_nodes, solute_graphs.batch)
            solvent = self._pool(self.solvent_encoder, solvent_nodes, solvent_graphs.batch)
            return solute, solvent
        solute = self.solute_encoder(
            solute_nodes,
            solute_graphs.edge_index,
            solute_graphs.edge_attr,
            batch=solute_graphs.batch,
        )
        solvent = self.solvent_encoder(
            solvent_nodes,
            solvent_graphs.edge_index,
            solvent_graphs.edge_attr,
            batch=solvent_graphs.batch,
        )
        return solute, solvent

    @staticmethod
    def _local_update(encoder, nodes, graphs, project=True):
        if project:
            nodes = F.leaky_relu(encoder.lin1(nodes))
        hidden = F.elu(encoder.gate_conv(nodes, graphs.edge_index, graphs.edge_attr))
        return encoder.gru(hidden, nodes).relu()

    @staticmethod
    def _pool(encoder, nodes, batch):
        rows = torch.arange(batch.size(0), device=batch.device)
        edges = torch.stack((rows, batch))
        pooled = global_add_pool(nodes, batch).relu()
        for _ in range(encoder.num_timesteps):
            hidden = F.elu(encoder.mol_conv((nodes, pooled), edges))
            pooled = encoder.mol_gru(hidden, pooled).relu()
        return encoder.lin2(pooled)

    @staticmethod
    def predictive_moments(
        mu: torch.Tensor, sigma: torch.Tensor, pi: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mean = (pi * mu).sum(dim=-1)
        variance = (pi * (sigma.square() + mu.square())).sum(dim=-1) - mean.square()
        return mean, variance.clamp_min(0.0)
