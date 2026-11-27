import pandas as pd

from ensol.run_data_scaling import nested_solutes, subset_frame


def test_scaling_subsets_are_nested_and_preserve_validation():
    frame = pd.DataFrame({"solute_smiles": [f"s{i}" for i in range(20)] * 2 + ["v", "t"],
                          "split": ["train"] * 40 + ["validation", "test"],
                          "raw_row_id": list(range(42))})
    subsets = nested_solutes(frame)
    assert [len(s) for s in subsets.values()] == [5, 10, 20]
    assert subsets[.25] < subsets[.5] < subsets[1.]
    assert subsets == nested_solutes(frame)
    for fraction, selected in subsets.items():
        subset = subset_frame(frame, selected)
        assert subset.loc[subset.split.eq("train"), "solute_smiles"].value_counts().eq(2).all()
        pd.testing.assert_frame_equal(subset.loc[~subset.split.eq("train")], frame.loc[~frame.split.eq("train")])
