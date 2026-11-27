import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.data import Batch

from ensol.features import smiles_to_graph
from ensol.model import EnSolModel
from ensol.train import load_pretrained_solute
from pretraining.model import MaskedAttentiveFP, mask_graph_batch


def test_masked_pretraining_forward_and_transfer(tmp_path):
    batch = Batch.from_data_list(
        [smiles_to_graph("CCO"), smiles_to_graph("CC(=O)N"), smiles_to_graph("c1ccccc1")]
    )
    masked, atom_indices, atom_targets, bond_indices, bond_targets = mask_graph_batch(
        batch, mask_rate=0.25, generator=torch.Generator().manual_seed(7)
    )
    assert len(atom_indices) >= 3
    assert len(bond_indices) >= 3
    assert torch.all(masked.x[atom_indices] == 0)
    assert torch.all(masked.edge_attr[bond_indices] == 0)
    assert atom_targets.min() >= 0 and atom_targets.max() < 9
    assert bond_targets.min() >= 0 and bond_targets.max() < 4

    model = MaskedAttentiveFP(hidden_dim=32)
    atom_logits, bond_logits = model(masked, atom_indices, bond_indices)
    assert atom_logits.shape == (len(atom_targets), 9)
    assert bond_logits.shape == (len(bond_targets), 4)
    loss = F.cross_entropy(atom_logits, atom_targets) + F.cross_entropy(bond_logits, bond_targets)
    loss.backward()
    assert model.embedding.weight.grad is not None
    assert model.encoder.lin1.weight.grad is not None

    target = EnSolModel(np.array([280, 290, 300, 310, 320]), hidden_dim=32)
    transferable = model.transferable_state()
    target.solute_embedding.load_state_dict(transferable["solute_embedding_state"])
    incompatible = target.solute_encoder.load_state_dict(
        transferable["solute_message_passing_state"], strict=False
    )
    assert not incompatible.unexpected_keys
    assert torch.allclose(target.solute_embedding.weight, model.embedding.weight)
    assert torch.allclose(target.solute_encoder.lin1.weight, model.encoder.lin1.weight)

    checkpoint = {
        **transferable,
        "best_epoch": 2,
        "validation": {"loss": 0.5},
    }
    checkpoint_path = tmp_path / "pretrained.pt"
    torch.save(checkpoint, checkpoint_path)
    reloaded = EnSolModel(np.array([280, 290, 300, 310, 320]), hidden_dim=32)
    information = load_pretrained_solute(reloaded, checkpoint_path)
    assert information["pretraining_best_epoch"] == 2
    assert information["loaded_message_passing_tensors"] > 0
    assert torch.allclose(reloaded.solute_embedding.weight, model.embedding.weight)
