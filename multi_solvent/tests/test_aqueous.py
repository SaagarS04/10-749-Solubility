import numpy as np
import torch
from torch_geometric.data import Batch

from ensol.features import smiles_to_graph
from ensol.hybrid import DescriptorEnSol
from pretraining.aqueous import AqueousSoluteRegressor, auxiliary_loss, load_aqueous_encoder, non_solute_digest


def test_aqueous_task_transfers_full_solute_encoder_only(tmp_path):
    torch.manual_seed(42)
    downstream = DescriptorEnSol(np.array([280., 290., 300., 310.]), hidden_dim=32)
    before = {key: value.clone() for key, value in downstream.state_dict().items()}
    auxiliary = AqueousSoluteRegressor(downstream)
    graphs = Batch.from_data_list([smiles_to_graph("CCO"), smiles_to_graph("CCN")])
    optimizer = torch.optim.Adam(auxiliary.parameters(), lr=1e-4)
    loss = auxiliary_loss(auxiliary(graphs), torch.tensor([-1., -2.]))
    loss.backward()
    assert all(p.grad is not None for p in auxiliary.parameters())
    optimizer.step()
    export = {"format": "aqueous_solute_v1", "seed": 42, "best_epoch": 1,
              "validation": {"rmse": 1.}, "dataset_sha256": "test",
              "original_non_solute_digest": non_solute_digest(downstream),
              "solute_embedding_state": auxiliary.solute_embedding.state_dict(),
              "solute_encoder_state": auxiliary.solute_encoder.state_dict()}
    path = tmp_path / "export.pt"
    torch.save(export, path)
    info = load_aqueous_encoder(downstream, path)
    assert info["rng_unchanged_by_transfer"]
    assert info["non_solute_weights_unchanged"]
    after = downstream.state_dict()
    transferred = [key for key in before if key.startswith(("solute_embedding.", "solute_encoder."))]
    assert any(not torch.equal(before[key], after[key]) for key in transferred)
    for key in before:
        if key not in transferred:
            torch.testing.assert_close(before[key], after[key], rtol=0, atol=0)
