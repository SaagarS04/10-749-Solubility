import copy
import numpy as np
import torch
from torch_geometric.data import Batch

from ensol.features import smiles_to_graph
from ensol.hybrid import DescriptorEnSol
from pretraining.aqueous import AqueousSoluteRegressor, auxiliary_loss, combined_pair_export
from pretraining.solvation import PAIRED_MODULES, load_solvation_pair, remaining_digest


def test_sequential_export_preserves_solvent_attention_and_fresh_heads(tmp_path):
    torch.manual_seed(42)
    downstream = DescriptorEnSol(np.array([280., 300., 310.]), hidden_dim=32)
    initial = copy.deepcopy(downstream.state_dict())
    source = {'format': 'solvation_pair_v1', 'seed': 42, 'best_epoch': 4, 'validation': {},
              'dataset_sha256': 'solvation', 'original_remaining_digest': remaining_digest(downstream),
              'paired_module_states': {n: copy.deepcopy(getattr(downstream, n).state_dict()) for n in PAIRED_MODULES}}
    # Stand in for learned solvation weights, then adapt the solute modules.
    for state in source['paired_module_states'].values():
        for value in state.values():
            if value.is_floating_point(): value.add_(0.01)
    path = tmp_path/'solvation.pt'; torch.save(source, path)
    load_solvation_pair(downstream, path)
    auxiliary = AqueousSoluteRegressor(downstream)
    graphs = Batch.from_data_list([smiles_to_graph('CCO'), smiles_to_graph('CCN')])
    optimizer = torch.optim.Adam(auxiliary.parameters(), lr=1e-3)
    auxiliary_loss(auxiliary(graphs), torch.tensor([-1., -2.])).backward(); optimizer.step()
    merged = combined_pair_export(source, auxiliary, seed=42, best_epoch=2, validation={}, dataset_sha256='aqueous')
    for name in ('solvent_embedding', 'solvent_encoder', 'solute_to_solvent', 'solvent_to_solute'):
        for key, value in source['paired_module_states'][name].items():
            assert torch.equal(value, merged['paired_module_states'][name][key])
    for name in ('solute_embedding', 'solute_encoder'):
        assert any(not torch.equal(v, merged['paired_module_states'][name][k]) for k, v in source['paired_module_states'][name].items())
    downstream.load_state_dict(initial)
    torch.save(merged, path)
    audit = load_solvation_pair(downstream, path)
    assert audit['remaining_weights_unchanged'] and audit['rng_unchanged_by_transfer']
    assert audit['sequential_aqueous']['dataset_sha256'] == 'aqueous'
    for key, value in initial.items():
        if key.split('.')[0] not in PAIRED_MODULES:
            assert torch.equal(value, downstream.state_dict()[key])
