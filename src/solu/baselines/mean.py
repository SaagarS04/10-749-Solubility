"""Baseline 1: training-fold mean."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from solu.baselines import common  # noqa: E402
from solu.baselines.common import CONFIG, iter_folds, load_cohort, load_split, repeats_for, timed, version_tag, write_preds  # noqa: E402


def run(version=None, splits=None):
    cohort = load_cohort(version)
    y = cohort["logS"].to_numpy()
    keys = cohort["inchikey"].to_numpy()
    for split_name in splits or CONFIG["splits"]:
        split = load_split(split_name, version)
        with timed("mean", split_name, version=common.resolve_version(version)):
            for repeat, fold, train, val, test in iter_folds(split, cohort, repeats_for("cheap") if split_name == "random" else None):
                fit = np.concatenate([train, val])
                write_preds("mean", split_name, fold, repeat, keys[test], y[test], np.full(len(test), y[fit].mean()), version=version_tag(version))
        print(f"[mean] {split_name} done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default=None)
    parser.add_argument("--splits", nargs="+", default=None)
    args = parser.parse_args()
    run(args.version, args.splits)
