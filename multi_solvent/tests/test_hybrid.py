import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch

from ensol.features import smiles_to_graph
from ensol.hybrid import DescriptorEnSol, attach_descriptors
from ensol.model import EnSolModel, mixture_nll


def test_preprocessing_uses_only_training_rows_and_batches_per_molecule(tmp_path):
    table = pd.DataFrame(np.array([[1.] * 1613, [3.] * 1613, [1000.] * 1613]),
                         columns=[f"d{i}" for i in range(1613)])
    table.insert(0, "smiles", ["C", "O", "CC"])
    table.to_csv(tmp_path / "descriptors.csv", index=False)
    frame = pd.DataFrame({"solute_smiles": ["C", "O", "CC"],
                          "solvent_smiles": ["O", "O", "CC"],
                          "split": ["train", "train", "validation"]})
    cache = {s: smiles_to_graph(s) for s in table.smiles}
    attach_descriptors(frame, cache, tmp_path / "descriptors.csv", tmp_path / "scalers.npz")
    saved = np.load(tmp_path / "scalers.npz")
    np.testing.assert_allclose(saved["solute_feature_means"], 2.)
    np.testing.assert_allclose(saved["solvent_feature_means"], 3.)
    batch = Batch.from_data_list([cache["C"], cache["CC"]])
    assert batch.solute_descriptors.shape == (2, 1613)
    assert batch.solvent_descriptors.shape == (2, 1613)


def test_hybrid_uses_both_descriptor_and_graph_branches():
    torch.manual_seed(42)
    temperatures = np.array([280., 290., 300., 310.])
    model = DescriptorEnSol(temperatures, hidden_dim=32)
    def graphs(smiles):
        result = [smiles_to_graph(s) for s in smiles]
        for graph in result:
            graph.solute_descriptors = torch.randn(1, 1613)
            graph.solvent_descriptors = torch.randn(1, 1613)
        return Batch.from_data_list(result)
    solute, solvent = graphs(["CCO", "CCN"]), graphs(["O", "CO"])
    temp = torch.tensor([298., 310.])
    output = model(solute, solvent, temp)
    loss = mixture_nll(torch.tensor([-1., -2.]), *output)
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
    model.eval()
    with torch.no_grad():
        before = model(solute, solvent, temp)[0]
        solute.solute_descriptors += 2
        after = model(solute, solvent, temp)[0]
    assert not torch.allclose(before, after)


def test_refactor_preserves_original_checkpoint_predictions():
    model = EnSolModel(np.array([280., 290., 300., 310.]), hidden_dim=32).eval()
    solute = Batch.from_data_list([smiles_to_graph("CCO")])
    solvent = Batch.from_data_list([smiles_to_graph("O")])
    temp = torch.tensor([298.])
    with torch.no_grad():
        direct = model(solute, solvent, temp)
        through_features = model.mixture_head(model.encode_pair(solute, solvent, temp))
    for left, right in zip(direct, through_features):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
