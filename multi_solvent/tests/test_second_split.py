import pandas as pd
import pytest

from pretraining.prepare_second_split import protected_pair_mask
from ensol.run_second_split import validate_prepared_data, fine_command


def fixture():
    base=pd.DataFrame({'split':['train','validation','test'],'solute_parent':['train','val','test']})
    auxiliary=pd.DataFrame({'auxiliary_split':['train','validation'],'solute_parent':['new_train','new_val'],
                            'solvent_parent':['water','water']})
    return base,auxiliary


def test_new_holdout_is_excluded_from_both_auxiliary_roles():
    base,aux=fixture()
    assert validate_prepared_data(base,aux)['passed']
    for role in ('solute_parent','solvent_parent'):
        bad=aux.copy();bad.loc[0,role]='test'
        assert protected_pair_mask(bad.solute_parent,bad.solvent_parent,{'val','test'}).tolist()==[True,False]
        with pytest.raises(ValueError,match='Held-out'):
            validate_prepared_data(base,bad)


def test_parent_split_and_auxiliary_validation_leakage_are_rejected():
    base,aux=fixture()
    bad=base.copy();bad.loc[2,'solute_parent']='train'
    with pytest.raises(ValueError,match='Downstream'):
        validate_prepared_data(bad,aux)
    bad=aux.copy();bad.loc[0,'solvent_parent']='new_val'
    with pytest.raises(ValueError,match='Auxiliary validation'):
        validate_prepared_data(base,bad)


def test_second_split_training_command_is_validation_only_until_final_stage(tmp_path):
    command=fine_command(tmp_path,tmp_path/'run',42)
    assert '--validation-only' in command
    assert command[command.index('--selection-metric')+1]=='rmse'
    assert command[command.index('--dataset')+1]==str(tmp_path/'data/second_split/dataset.csv.gz')
    assert '--validation-only' not in fine_command(tmp_path,tmp_path/'run',42,test=True)
