from __future__ import annotations

import torch


class FastSolvMLP(torch.nn.Module):
    """FASTSOLV's optimized fixed-descriptor MLP."""

    def __init__(self, descriptor_count: int = 1613, hidden_size: int = 3000, hidden_layers: int = 2):
        super().__init__()
        input_size = 2 * descriptor_count + 1
        layers: list[torch.nn.Module] = []
        for layer_idx in range(hidden_layers):
            layers.append(torch.nn.Linear(input_size if layer_idx == 0 else hidden_size, hidden_size))
            layers.append(torch.nn.LeakyReLU())
        layers.append(torch.nn.Linear(hidden_size if hidden_layers else input_size, 1))
        self.network = torch.nn.Sequential(*layers)

    def forward(self, solute: torch.Tensor, solvent: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:
        features = torch.cat((solute, solvent, temperature), dim=1).clamp(-3.0, 3.0)
        return self.network(features)

