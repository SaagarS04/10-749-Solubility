import numpy as np
import pandas as pd
import pytest

from ensol.run_hybrid_ensemble import combine_predictions


def test_ensemble_aligns_rows_and_uses_total_variance():
    expected = pd.DataFrame({"raw_row_id": [8, 3], "logS": [-2., -1.]})
    frames = []
    for offset in [0., 1., 2., 3.]:
        frames.append(pd.DataFrame({"raw_row_id": [3, 8], "measured_logS": [-1., -2.],
                                    "predicted_logS": [offset, offset + 2.],
                                    "predictive_variance": [4., 4.]}))
    frames[1] = frames[1].iloc[::-1]
    result = combine_predictions(frames, expected)
    np.testing.assert_array_equal(result.raw_row_id, [3, 8])
    np.testing.assert_allclose(result.predicted_logS, [1.5, 3.5])
    np.testing.assert_allclose(result.predictive_variance, 5.25)
    np.testing.assert_allclose(result.between_model_std, np.sqrt(1.25))


@pytest.mark.parametrize("error", ["wrong_id", "duplicate", "wrong_target", "nonfinite"])
def test_ensemble_rejects_misaligned_predictions(error):
    expected = pd.DataFrame({"raw_row_id": [3, 8], "logS": [-1., -2.]})
    frame = pd.DataFrame({"raw_row_id": [3, 8], "measured_logS": [-1., -2.],
                          "predicted_logS": [0., 1.], "predictive_variance": [1., 1.]})
    if error == "wrong_id": frame.loc[0, "raw_row_id"] = 4
    if error == "duplicate": frame.loc[0, "raw_row_id"] = 8
    if error == "wrong_target": frame.loc[0, "measured_logS"] = 2.
    if error == "nonfinite": frame.loc[0, "predicted_logS"] = np.nan
    with pytest.raises(ValueError):
        combine_predictions([frame] * 4, expected)
