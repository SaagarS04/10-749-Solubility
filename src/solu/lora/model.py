"""Truncated encoder + masked-mean pooling + regression head, with optional PEFT LoRA."""
from __future__ import annotations

import torch
import torch.nn as nn

from solu.latents.pooling import masked_mean


def find_layer_list(model: nn.Module, n_layers: int) -> tuple[str, nn.ModuleList]:
    """The ModuleList holding the transformer blocks (Qwen3: ``layers``; MolFormer: ``encoder.layer``)."""
    for name, module in model.named_modules():
        if isinstance(module, nn.ModuleList) and len(module) == n_layers:
            return name, module
    raise ValueError("could not find the transformer layer list")


def truncate_encoder(model: nn.Module, keep_layers: int) -> nn.Module:
    """Keep the first ``keep_layers`` blocks so hidden_states[keep_layers] is the final output.

    The final norm (Qwen3 ``norm``) is left in place; pooling uses hidden_states[-1], which is the output of
    the last kept block *before* the final norm, matching the probes' layer indexing.
    """
    name, layers = find_layer_list(model, model.config.num_hidden_layers)
    parent = model
    for part in name.split(".")[:-1]:
        parent = getattr(parent, part)
    setattr(parent, name.split(".")[-1], nn.ModuleList(list(layers)[:keep_layers]))
    model.config.num_hidden_layers = keep_layers
    return model


class EncoderRegressor(nn.Module):
    def __init__(self, encoder: nn.Module, hidden_size: int, head: str = "mlp", head_hidden: int = 256, y_mean: float = 0.0, y_std: float = 1.0):
        super().__init__()
        self.encoder = encoder
        if head == "linear":
            self.head = nn.Linear(hidden_size, 1)
        else:
            self.head = nn.Sequential(nn.Linear(hidden_size, head_hidden), nn.GELU(), nn.Linear(head_hidden, 1))
        self.register_buffer("y_mean", torch.tensor(float(y_mean)))
        self.register_buffer("y_std", torch.tensor(float(y_std)))

    def forward(self, input_ids, attention_mask, pool_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        hidden = out.hidden_states[-1]  # output of the last kept block (pre final-norm), same as the probe layer
        pooled = masked_mean(hidden.float(), pool_mask)
        return self.head(pooled.to(self.head[0].weight.dtype if isinstance(self.head, nn.Sequential) else self.head.weight.dtype)).squeeze(-1)

    def predict_logS(self, *args):
        return self.forward(*args).float() * self.y_std + self.y_mean


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
