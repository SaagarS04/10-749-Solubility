import pytest

from ensol.reassess_rmse import select_rmse
from ensol.train import checkpoint_score


def test_rmse_selection_ignores_nonfinite_values_and_breaks_ties_by_earliest_epoch():
    rows=[{'epoch':e,'validation':{'rmse':r}} for e,r in [(3,.8),(1,.8),(2,float('nan')),(4,float('inf'))]]
    assert select_rmse(rows)['epoch']==1
    with pytest.raises(ValueError,match='No finite'):
        select_rmse([rows[-1]])


def test_online_checkpoint_score_prefers_rmse_while_legacy_mode_prefers_ranking():
    good_error={'rmse':.8,'spearman_r':.7}
    good_ranking={'rmse':.9,'spearman_r':.8}
    assert checkpoint_score(good_error,'rmse')>checkpoint_score(good_ranking,'rmse')
    assert checkpoint_score(good_error,'spearman_r')<checkpoint_score(good_ranking,'spearman_r')
