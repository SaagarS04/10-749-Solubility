import numpy as np
import torch
from torch_geometric.data import Batch

from ensol.features import smiles_to_graph
from ensol.hybrid import DescriptorEnSol
from pretraining.solvation import SolvationPairRegressor, load_solvation_pair, remaining_digest, PAIRED_MODULES


def test_pair_pretraining_updates_both_roles_and_preserves_other_initialization(tmp_path):
    torch.manual_seed(42)
    downstream = DescriptorEnSol(np.array([280.,290.,300.,310.]), hidden_dim=32)
    before = {name: value.clone() for name,value in downstream.state_dict().items()}
    model = SolvationPairRegressor(downstream)
    solute = Batch.from_data_list([smiles_to_graph("CCO"), smiles_to_graph("CCN")])
    solvent = Batch.from_data_list([smiles_to_graph("O"), smiles_to_graph("CC#N")])
    optimizer = torch.optim.Adam(model.parameters(),lr=1e-4)
    loss = torch.nn.functional.mse_loss(model(solute,solvent),torch.tensor([-1.,-2.]))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    payload = {"format":"solvation_pair_v1","best_epoch":1,"validation":{},"dataset_sha256":"test",
               "original_remaining_digest":remaining_digest(downstream),
               "paired_module_states":{name:getattr(model,name).state_dict() for name in PAIRED_MODULES}}
    path=tmp_path/'pair.pt';torch.save(payload,path)
    info=load_solvation_pair(downstream,path)
    assert info['remaining_weights_unchanged'] and info['rng_unchanged_by_transfer']
    for name in PAIRED_MODULES:
        assert any(not torch.equal(before[key],value) for key,value in downstream.state_dict().items() if key.startswith(name+'.'))
    for key,value in downstream.state_dict().items():
        if key.split('.')[0] not in PAIRED_MODULES:torch.testing.assert_close(before[key],value,rtol=0,atol=0)
