"""Split invariants (AGENT_PLAN section 9)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "splits"
PROCESSED = ROOT / "data" / "processed"
VERSIONS = [v for v in ("v20", "v22") if (SPLITS / f"random_{v}.json").exists()]

pytestmark = pytest.mark.skipif(not VERSIONS, reason="run `python make.py splits` first")


def load(name, version):
    return json.loads((SPLITS / f"{name}_{version}.json").read_text(encoding="utf-8"))


@pytest.fixture(params=VERSIONS)
def version(request):
    return request.param


@pytest.fixture
def cohort(version):
    return pd.read_parquet(PROCESSED / f"cohort_{version}.parquet").set_index("inchikey")


@pytest.mark.parametrize("name", ["random", "scaffold", "size"])
def test_folds_partition_cohort_and_val_subset_of_train(name, version, cohort):
    split = load(name, version)
    keys = set(cohort.index)
    for fold in split["folds"]:
        train, val, test = (set(fold[k]) for k in ("train", "val", "test"))
        assert train | val | test == keys
        assert not (train & test) and not (val & test) and not (train & val)
        assert len(fold["train"]) + len(fold["val"]) + len(fold["test"]) == len(keys)  # no duplicates inside lists
        assert 0.08 <= len(val) / (len(train) + len(val)) <= 0.12  # ~10 % inner validation


def test_random_folds_cover_each_molecule_once_per_repeat(version, cohort):
    split = load("random", version)
    for repeat in range(split["repeats"]):
        tests = [set(f["test"]) for f in split["folds"] if f["repeat"] == repeat]
        assert len(tests) == split["n_folds"]
        assert set().union(*tests) == set(cohort.index)
        assert sum(len(t) for t in tests) == len(cohort)


def test_scaffold_folds_are_scaffold_disjoint(version, cohort):
    split = load("scaffold", version)
    scaffold = cohort["scaffold"]
    for fold in split["folds"]:
        assert not set(scaffold[fold["train"]]) & set(scaffold[fold["test"]])
        assert not set(scaffold[fold["val"]]) & set(scaffold[fold["test"]])
        assert not set(scaffold[fold["train"]]) & set(scaffold[fold["val"]])


def test_size_split_test_is_largest_20_percent(version, cohort):
    split = load("size", version)
    fold = split["folds"][0]
    heavy = cohort["heavy_atoms"]
    assert len(fold["test"]) == round(0.2 * len(cohort))
    assert heavy[fold["test"]].min() >= heavy[fold["train"] + fold["val"]].max() or (
        heavy[fold["test"]].min() == heavy[fold["train"] + fold["val"]].max())  # ties at the boundary allowed


def test_v20_random_folds_match_team():
    if "v20" not in VERSIONS:
        pytest.skip("v20 splits not built")
    split = load("random", "v20")
    assert split["team_fold_verification"]["passed"] is True


def test_split_files_for_main_version_exist():
    for name in ("random", "scaffold", "size"):
        assert (SPLITS / f"{name}.json").exists()
