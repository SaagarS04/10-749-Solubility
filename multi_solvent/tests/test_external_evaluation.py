import numpy as np
import pandas as pd

from ensol.evaluate_external import grouped_scores, paired_bootstrap


def test_solute_balancing_does_not_count_repeated_measurements_as_new_solutes():
    frame=pd.DataFrame({'parent':['a','a','a','b'],'logS':[0.,0.,0.,0.]})
    scores=grouped_scores(frame,np.array([1.,1.,1.,3.]))
    assert scores['parent_solutes']==2
    assert np.isclose(scores['rmse'],np.sqrt(3.))
    assert np.isclose(scores['solute_balanced_rmse'],np.sqrt(5.))
    assert scores['solute_balanced_mae']==2.


def test_paired_cluster_bootstrap_is_deterministic_and_uses_shared_solute_resamples():
    frame=pd.DataFrame({'parent':['a','a','b','c'],'logS':[0.,0.,0.,0.]})
    baseline=np.ones(4);solvation=np.full(4,.5)
    first=paired_bootstrap(frame,baseline,solvation,samples=50)
    assert first==paired_bootstrap(frame,baseline,solvation,samples=50)
    np.testing.assert_allclose(first['percentile_95_interval'],[-.5,-.5])
