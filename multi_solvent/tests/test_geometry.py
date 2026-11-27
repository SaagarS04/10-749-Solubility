import numpy as np
import torch
from torch_geometric.data import Batch

from ensol.geometry import GeometryEnSol, generate_one, spatial_graph, bonded_geometry_graph, expand_baseline_weights
from ensol.model import EnSolModel
from ensol.features import smiles_to_graph
from ensol.model import mixture_nll


def test_geometry_orderings_and_invariance():
    torch.set_num_threads(2)
    _, graph, _ = generate_one("CCO")
    assert graph.geometry_valid.item()
    # Orthogonal rotation plus translation must preserve all distances/features.
    rotation = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    rotated = spatial_graph("CCO", graph.pos @ rotation + 7)
    assert torch.equal(graph.edge_index, rotated.edge_index)
    assert torch.allclose(graph.edge_attr, rotated.edge_attr, atol=1e-5)
    first = Batch.from_data_list([graph, graph])
    second = Batch.from_data_list([rotated, rotated])
    assert torch.equal(first.batch[first.edge_index[0]], first.batch[first.edge_index[1]])
    models = [GeometryEnSol(np.array([280, 300, 320]), hidden_dim=32, order=order)
              for order in ("early", "late")]
    assert sum(p.numel() for p in models[0].parameters()) == sum(p.numel() for p in models[1].parameters())
    temperature = torch.tensor([298., 310.])
    for model in models:
        model.eval()
        output = model(first, first, temperature)
        rotated_output = model(second, second, temperature)
        assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(output, rotated_output))
        loss = mixture_nll(torch.tensor([-1., -2.]), *output)
        assert torch.isfinite(loss)
        loss.backward()
        assert model.solute_encoder.gate_conv.lin1.weight.grad is not None


def test_topological_fallback_has_explicit_missing_geometry():
    graph = spatial_graph("O", None)
    assert not graph.geometry_valid.item()
    assert graph.edge_attr.shape[1] == 23
    assert not graph.edge_attr[:, 6:].any()


def test_disconnected_fragments_have_no_spatial_contacts():
    graph = spatial_graph("O.O", np.arange(18).reshape(6, 3) * 0.01)
    # RDKit atom order after AddHs: two oxygens, two hydrogens per oxygen.
    fragments = torch.tensor([0, 1, 0, 0, 1, 1])
    assert torch.equal(fragments[graph.edge_index[0]], fragments[graph.edge_index[1]])


def test_bond_only_geometry_preserves_baseline_graph():
    _, cached, _ = generate_one("CCO")
    original = smiles_to_graph("CCO")
    graph = bonded_geometry_graph("CCO", cached)
    assert torch.equal(graph.x, original.x)
    assert torch.equal(graph.edge_index, original.edge_index)
    assert torch.equal(graph.edge_attr[:, :6], original.edge_attr)
    assert graph.edge_attr[:, 6:22].sum() > 0
    assert len(graph.edge_attr) < len(cached.edge_attr)


def test_warm_start_initial_predictions_and_new_weights():
    torch.set_num_threads(2)
    temps = np.array([280, 300, 320])
    baseline = EnSolModel(temps, hidden_dim=32).eval()
    expanded = GeometryEnSol(temps, hidden_dim=32, order="early").eval()
    assert len(expand_baseline_weights(expanded, baseline.state_dict())) == 2
    _, cached, _ = generate_one("CCO")
    original = Batch.from_data_list([smiles_to_graph("CCO")])
    real = Batch.from_data_list([bonded_geometry_graph("CCO", cached)])
    zero = real.clone()
    zero.edge_attr[:, 6:] = 0
    t = torch.tensor([298.])
    reference = baseline(original, original, t)
    for batch in (zero, real):
        actual = expanded(batch, batch, t)
        assert all(torch.allclose(a, b, atol=1e-6, rtol=1e-5) for a, b in zip(reference, actual))
    for batch, expect_nonzero in ((zero, False), (real, True)):
        expanded.zero_grad()
        loss = mixture_nll(torch.tensor([-1.]), *expanded(batch, batch, t))
        loss.backward()
        gradient = expanded.solute_encoder.gate_conv.lin1.weight.grad[:, -17:]
        assert bool(gradient.abs().sum() > 0) == expect_nonzero
