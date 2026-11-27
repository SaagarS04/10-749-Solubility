import numpy as np
import pandas as pd
import torch
import pytest
from torch_geometric.data import Batch

from ensol.features import smiles_to_graph
from ensol.frozen import FrozenDescriptorEnSol,build_pair_features,paired_digest,FrozenPairs
from ensol.hybrid import DescriptorEnSol
from ensol.model import mixture_nll


@pytest.mark.parametrize('adapters',[False,True])
def test_frozen_cache_matches_direct_predictions_and_preserves_backbone(tmp_path,adapters):
    torch.manual_seed(42)
    model=FrozenDescriptorEnSol(np.array([280.,290.,300.,310.]),hidden_dim=32)
    model.freeze_pair()
    if adapters:model.add_residual_adapters(bottleneck=4,seed=42)
    frame=pd.DataFrame({'solute_smiles':['CCO','CCO','CCN'], 'solvent_smiles':['O','O','CO'],
                        'temperature':[298.,310.,298.], 'logS':[-1.,-1.2,-2.],
                        'raw_row_id':[0,1,2], 'split':['train','validation','test']})
    cache={s:smiles_to_graph(s) for s in set(frame.solute_smiles)|set(frame.solvent_smiles)}
    for graph in cache.values():
        graph.solute_descriptors=torch.randn(1,1613)
        graph.solvent_descriptors=torch.randn(1,1613)
    features,lookup=build_pair_features(model,frame,cache,tmp_path/'cache.pt')
    assert len(lookup)==1
    assert ('CCN','CO') not in lookup
    rows=FrozenPairs(frame,np.array([0,1]),cache,features,lookup)
    from torch_geometric.loader import DataLoader
    batch=next(iter(DataLoader(rows,batch_size=2)))
    assert batch[0].shape==(2,64) and batch[1].shape==(2,3226)
    x=torch.stack([rows[i][0] for i in range(2)])
    d=torch.stack([rows[i][1] for i in range(2)])
    temp=torch.tensor([298.,310.])
    before=paired_digest(model)
    optimizer=torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=1e-4)
    model.train()
    loss=mixture_nll(torch.tensor([-1.,-1.2]),*model(x,d,temp));loss.backward();optimizer.step()
    assert paired_digest(model)==before
    assert all(p.grad is None for name,p in model.named_parameters() if not p.requires_grad)
    assert any(p.grad is not None for p in model.temperature_film.parameters())
    cached_again,_=build_pair_features(model,frame,cache,tmp_path/'cache.pt')
    torch.testing.assert_close(features,cached_again,rtol=0,atol=0)


def test_frozen_parameter_count():
    model=FrozenDescriptorEnSol(np.array([280.,290.,300.,310.]))
    model.freeze_pair()
    assert sum(p.numel() for p in model.parameters())==4058121
    assert sum(p.numel() for p in model.parameters() if p.requires_grad)==822537


def test_adapters_start_as_identity_preserve_rng_and_can_learn():
    torch.manual_seed(42)
    model=FrozenDescriptorEnSol(np.array([280.,290.,300.,310.]),hidden_dim=32)
    model.freeze_pair()
    pair=torch.randn(4,64);descriptors=torch.randn(4,3226);temp=torch.tensor([290.,298.,310.,300.])
    before=model(pair,descriptors,temp)
    rng=torch.get_rng_state().clone();backbone=paired_digest(model)
    model.add_residual_adapters(bottleneck=4,seed=42)
    assert torch.equal(rng,torch.get_rng_state())
    after=model(pair,descriptors,temp)
    for left,right in zip(before,after):torch.testing.assert_close(left,right,rtol=0,atol=0)
    optimizer=torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=1e-4)
    loss=mixture_nll(torch.tensor([-1.,-2.,-1.5,-2.5]),*after)
    loss.backward();optimizer.step()
    assert model.solute_adapter[-1].weight.abs().sum()>0
    assert model.solvent_adapter[-1].weight.abs().sum()>0
    assert paired_digest(model)==backbone


def test_adapter_parameter_count():
    model=FrozenDescriptorEnSol(np.array([280.,290.,300.,310.]))
    model.freeze_pair();model.add_residual_adapters()
    assert sum(p.numel() for p in model.parameters())==4091465
    assert sum(p.numel() for p in model.parameters() if p.requires_grad)==855881
