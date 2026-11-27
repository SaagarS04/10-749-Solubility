import copy
import numpy as np
import torch

from ensol.hybrid import DescriptorEnSol
from ensol.train import make_optimizer
from pretraining.solvation import PAIRED_MODULES


def test_learning_rate_groups_cover_all_parameters_and_resume_exactly():
    torch.manual_seed(42)
    model=DescriptorEnSol(np.array([280.,300.,310.]),hidden_dim=32)
    rng=torch.get_rng_state().clone()
    optimizer=make_optimizer(model,1e-4,1e-5)
    assert torch.equal(rng,torch.get_rng_state())
    expected={id(p) for n,p in model.named_parameters() if n.split('.')[0] in PAIRED_MODULES}
    assert {id(p) for p in optimizer.param_groups[0]['params']}==expected
    params=[p for g in optimizer.param_groups for p in g['params']]
    assert len(params)==len({id(p) for p in params})==len(list(model.parameters()))
    for p in params:p.grad=torch.ones_like(p)
    before=[p.detach().clone() for p in params];optimizer.step()
    for group,rate in zip(optimizer.param_groups,(1e-5,1e-4)):
        assert group['lr']==rate
        for p in group['params']:
            index=next(i for i,q in enumerate(params) if q is p)
            torch.testing.assert_close(before[index]-p,torch.full_like(p,rate),rtol=.01,atol=1e-7)
    clone=copy.deepcopy(model); resumed=make_optimizer(clone,1e-4,1e-5)
    resumed.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    for p in model.parameters():p.grad=torch.ones_like(p)
    for p in clone.parameters():p.grad=torch.ones_like(p)
    optimizer.step();resumed.step()
    for a,b in zip(model.parameters(),clone.parameters()):torch.testing.assert_close(a,b,rtol=0,atol=0)
