import numpy as np
import torch
from torch_geometric.data import Batch

from ensol.features import smiles_to_graph
from ensol.model import EnSolModel, TemperatureFiLM, mixture_nll


def test_ensol_graph_feature_dimensions():
    graph = smiles_to_graph("CCO")
    assert graph.x.shape[1] == 12
    assert graph.edge_index.shape[0] == 2
    assert graph.edge_attr.shape[1] == 6
    assert graph.edge_index.shape[1] == graph.edge_attr.shape[0]


def test_temperature_film_shape_and_tail_signal():
    module = TemperatureFiLM(embedding_dim=8, training_temperatures=np.array([280, 290, 300, 310, 320]))
    embedding = torch.ones(3, 8)
    temperatures = torch.tensor([250.0, 300.0, 400.0])
    output = module(embedding, temperatures)
    encoded = module.encode(temperatures)
    assert output.shape == (3, 8)
    assert encoded.shape == (3, 12)
    assert not torch.allclose(encoded[0], encoded[2])


def test_ensol_forward_and_mixture_loss():
    solutes = Batch.from_data_list([smiles_to_graph("CCO"), smiles_to_graph("c1ccccc1")])
    solvents = Batch.from_data_list([smiles_to_graph("O"), smiles_to_graph("CCO")])
    model = EnSolModel(np.array([280, 290, 300, 310, 320]), hidden_dim=32)
    mu, sigma, pi = model(solutes, solvents, torch.tensor([298.15, 310.0]))
    assert mu.shape == sigma.shape == pi.shape == (2, 3)
    assert torch.all(sigma > 0)
    assert torch.allclose(pi.sum(dim=-1), torch.ones(2), atol=1.0e-6)
    loss = mixture_nll(torch.tensor([-1.0, -2.0]), mu, sigma, pi)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_contextual_attention_gradients_and_parameter_match():
    temperatures = np.array([280, 290, 300, 310, 320])
    early = EnSolModel(temperatures, hidden_dim=32)
    contextual = EnSolModel(temperatures, hidden_dim=32, interaction_order="contextual")
    assert sum(p.numel() for p in early.parameters()) == sum(p.numel() for p in contextual.parameters())
    solutes = Batch.from_data_list([smiles_to_graph("CCO"), smiles_to_graph("CCN")])
    solvents = Batch.from_data_list([smiles_to_graph("O"), smiles_to_graph("CO")])
    mu, sigma, pi = contextual(solutes, solvents, torch.tensor([298., 310.]))
    loss = mixture_nll(torch.tensor([-1., -2.]), mu, sigma, pi)
    assert torch.isfinite(loss)
    loss.backward()
    for module in (contextual.solute_encoder.gate_conv,
                   contextual.solute_encoder.atom_convs[0],
                   contextual.solvent_encoder.gate_conv,
                   contextual.solute_to_solvent, contextual.solvent_to_solute):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
