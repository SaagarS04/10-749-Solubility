import copy

import torch
import pytest

from ensol.train import make_optimizer
from ensol.run_gentle_finetuning import verify_float32_decay, decay_suffix


def test_adamw_decays_parameters_without_gradient_signal_and_resumes_exactly():
    model=torch.nn.Linear(2,1,bias=True)
    with torch.no_grad():
        model.weight.fill_(2.);model.bias.fill_(3.)
    before=copy.deepcopy(model.state_dict());rng=torch.get_rng_state().clone()
    optimizer=make_optimizer(model,1e-4,optimizer_name='adamw',weight_decay=1e-2)
    assert isinstance(optimizer,torch.optim.AdamW)
    assert torch.equal(rng,torch.get_rng_state())
    parameters=[p for group in optimizer.param_groups for p in group['params']]
    assert len(parameters)==len({id(p) for p in parameters})==len(list(model.parameters()))
    for p in model.parameters():p.grad=torch.zeros_like(p)
    optimizer.step()
    for name,p in model.named_parameters():
        assert not torch.equal(p,before[name])
        torch.testing.assert_close(p,before[name]*(1-1e-4*1e-2),rtol=0,atol=0)
    clone=copy.deepcopy(model)
    resumed=make_optimizer(clone,1e-4,optimizer_name='adamw',weight_decay=1e-2)
    resumed.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    for candidate in (model,clone):
        for p in candidate.parameters():p.grad=torch.ones_like(p)
    optimizer.step();resumed.step()
    for a,b in zip(model.parameters(),clone.parameters()):torch.testing.assert_close(a,b,rtol=0,atol=0)


def test_default_optimizer_remains_adam_without_decay():
    model=torch.nn.Linear(2,1)
    optimizer=make_optimizer(model,1e-4)
    assert type(optimizer) is torch.optim.Adam
    assert optimizer.param_groups[0]['weight_decay']==0


def test_float32_preflight_rejects_ineffective_setting_and_new_run_is_isolated():
    with pytest.raises(ValueError,match='no effect'):
        verify_float32_decay(1e-4,1e-4)
    audit=verify_float32_decay(1e-4,1e-2)
    assert audit['zero_gradient_weights_changed']
    assert audit['decay_factor_float32']<1.
    assert decay_suffix(1e-4)==''
    assert decay_suffix(1e-2)=='_wd_0p01'
