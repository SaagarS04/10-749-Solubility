import numpy as np
import torch
from torch_geometric.data import Batch

from ensol.features import smiles_to_graph
from ensol.model import mixture_nll
from ensol.stacked import StackedEnSol


def test_independent_blocks_and_attention_order():
    torch.set_num_threads(2)
    temps = np.array([280, 300, 320])
    torch.manual_seed(42)
    sandwich = StackedEnSol(temps, hidden_dim=32, order="sandwich")
    torch.manual_seed(42)
    early = StackedEnSol(temps, hidden_dim=32, order="early")
    assert all(torch.equal(a, b) for a, b in zip(sandwich.parameters(), early.parameters()))
    assert sandwich.solute_first.gate_conv.lin1.weight is not sandwich.solute_encoder.gate_conv.lin1.weight
    assert sandwich.solvent_first.gru.weight_ih is not sandwich.solvent_encoder.gru.weight_ih
    assert len(sandwich.solute_first.atom_convs) == len(sandwich.solute_encoder.atom_convs) == 1
    assert len(sandwich.solvent_first.atom_convs) == len(sandwich.solvent_encoder.atom_convs) == 0
    graphs = Batch.from_data_list([smiles_to_graph("CCO"), smiles_to_graph("CCN")])
    for model, expected_order in ((sandwich, ["first", "cross", "second"]), (early, ["cross", "first", "second"])):
        seen = []
        handles = [module.register_forward_hook(lambda m, a, o, name=name: seen.append(name))
                   for name, module in (("first", model.solute_first),
                                        ("cross", model.solvent_to_solute),
                                        ("second", model.solute_encoder.gate_conv))]
        output = model(graphs, graphs, torch.tensor([298., 310.]))
        # Cross-attention is evaluated separately for every molecule.
        unique_sequence = [name for i, name in enumerate(seen) if i == 0 or name != seen[i-1]]
        assert unique_sequence == expected_order
        for handle in handles: handle.remove()
        loss = mixture_nll(torch.tensor([-1., -2.]), *output)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
