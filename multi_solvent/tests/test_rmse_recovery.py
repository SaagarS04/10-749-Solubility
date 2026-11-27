import copy

import pytest
import torch

from ensol.run_rmse_recovery import validation_recovery_audit, prepare_retained, sha


def rows():
    return [{'epoch':1,'validation':{'rmse':.9,'mae':.6,'spearman_r':.7}},
            {'epoch':2,'validation':{'rmse':.8,'mae':.5,'spearman_r':.72}},
            {'epoch':3,'validation':{'rmse':.85,'mae':.55,'spearman_r':.73}}]


def test_recovery_requires_matching_complete_prefix_and_fixed_selection():
    original=rows();recovered=copy.deepcopy(original[:2])
    assert validation_recovery_audit(original,recovered,2,2)['passed']
    recovered[0]['validation']['rmse']+=.01
    with pytest.raises(ValueError,match='diverged'):
        validation_recovery_audit(original,recovered,2,2)
    with pytest.raises(ValueError,match='selection'):
        validation_recovery_audit(original,original[:2],1,2)
    with pytest.raises(ValueError,match='prefix'):
        validation_recovery_audit(original,original[1:2],2,2)


def test_retained_checkpoint_is_copied_without_changing_weights_or_source(tmp_path):
    source=tmp_path/'source.pt'
    payload={'epoch':2,'config':{'selection_metric':'spearman_r'},'model_state':{'weight':torch.tensor([1.,2.])},
             'history':rows()[:2],'best_validation_spearman':.72}
    torch.save(payload,source);before=sha(source)
    destination=tmp_path/'recovered';destination.mkdir()
    member={'retained_checkpoint':'source.pt','retained_sha256':before,'seed':42,'target_epoch':2,
            'target_validation':rows()[1]['validation']}
    prepare_retained(tmp_path,destination,member)
    recovered=torch.load(destination/'ensol_seed_42_best.pt',weights_only=False)
    assert recovered['config']['selection_metric']=='rmse'
    assert recovered['best_selection_score']==-.8
    assert torch.equal(recovered['model_state']['weight'],payload['model_state']['weight'])
    assert sha(source)==before
    import json
    history=destination/'ensol_seed_42_history.json'
    assert json.loads(history.read_text())==payload['history']
    history.unlink()
    prepare_retained(tmp_path,destination,member)
    assert json.loads(history.read_text())==payload['history']
