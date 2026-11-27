import pandas as pd

from ensol.run_aqueous_replication import validation_gate
from ensol.run_hybrid_ensemble import combine_predictions


def test_validation_gate_requires_consistent_paired_improvements():
    def pairs(rmse, mae):
        return [{"delta_transfer_minus_baseline": {"rmse": r, "mae": m}} for r, m in zip(rmse, mae)]
    assert validation_gate(pairs([-.01, -.02, -.01], [-.01, -.01, .005]))
    assert not validation_gate(pairs([-.1, -.1, .01], [-.01, -.01, -.01]))
    assert not validation_gate(pairs([-.01, -.01, -.01], [.01, .01, .01]))
    assert not validation_gate(pairs([-.01, -.02], [-.01, -.01]))


def test_three_member_ensemble_retains_the_prespecified_seeds():
    expected = pd.DataFrame({"raw_row_id": [1, 2], "logS": [-1., -2.]})
    frames = [pd.DataFrame({"raw_row_id": [1, 2], "measured_logS": [-1., -2.],
                           "predicted_logS": [x, x+1], "predictive_variance": [1., 1.]}) for x in (0., 1., 2.)]
    combined = combine_predictions(frames, expected, seeds=(42, 43, 44))
    assert combined.predicted_logS.tolist() == [1., 2.]
    assert "prediction_seed_44" in combined
    assert "prediction_seed_45" not in combined
