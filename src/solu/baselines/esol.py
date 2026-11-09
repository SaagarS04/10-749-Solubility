"""Baseline 2: ESOL.

* ``esol_frozen``    - Pat Walters's RDKit-refitted coefficients, computed with the team's pinned upstream
                       ``ESOLCalculator`` class loaded through the team's own ``reference_calculator`` (AST import;
                       no training or demo code is executed). Main frozen reference, as the team does.
* ``esol_delaney``   - the original Delaney coefficients on RDKit descriptors (labelled sensitivity check).
* ``esol_refit``     - the same four descriptors, ordinary least squares on the training fold (train + inner val).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem
from sklearn.linear_model import LinearRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from solu import pfdsim_bridge as bridge  # noqa: E402
from solu.baselines import common  # noqa: E402
from solu.baselines.common import CONFIG, ROOT, iter_folds, load_cohort, load_split, repeats_for, timed, version_tag, write_preds  # noqa: E402


def calculator():
    bridge.add_team_paths()
    scripts = str(bridge.SOLUBILITY / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import benchmark_esol  # team script; importing it runs no benchmark

    return benchmark_esol.reference_calculator(ROOT / CONFIG["esol"]["reference_dir"] / "esol.py")


def descriptors_and_predictions(smiles_list):
    calc = calculator()
    desc = np.full((len(smiles_list), 4), np.nan)
    frozen = np.full(len(smiles_list), np.nan)
    delaney = np.full(len(smiles_list), np.nan)
    for i, smiles in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        d = calc.calc_esol_descriptors(mol)
        desc[i] = (d.mw, d.logp, d.rotors, d.ap)
        frozen[i] = calc.calc_esol(mol)
        delaney[i] = calc.calc_esol_orig(mol)
    return desc, frozen, delaney


def run(version=None, splits=None):
    cohort = load_cohort(version)
    y = cohort["logS"].to_numpy()
    keys = cohort["inchikey"].to_numpy()
    desc, frozen, delaney = descriptors_and_predictions(cohort["canonical_smiles"].tolist())
    tag = version_tag(version)
    for split_name in splits or CONFIG["splits"]:
        split = load_split(split_name, version)
        repeats = repeats_for("cheap") if split_name == "random" else None
        with timed("esol", split_name, version=common.resolve_version(version)):
            for repeat, fold, train, val, test in iter_folds(split, cohort, repeats):
                write_preds("esol_frozen", split_name, fold, repeat, keys[test], y[test], frozen[test], version=tag)
                write_preds("esol_delaney", split_name, fold, repeat, keys[test], y[test], delaney[test], version=tag)
                fit = np.concatenate([train, val])
                ok = np.all(np.isfinite(desc[fit]), axis=1)
                model = LinearRegression().fit(desc[fit][ok], y[fit][ok])
                pred = np.full(len(test), np.nan)
                ok_test = np.all(np.isfinite(desc[test]), axis=1)
                pred[ok_test] = model.predict(desc[test][ok_test])
                write_preds("esol_refit", split_name, fold, repeat, keys[test], y[test], pred, version=tag)
        print(f"[esol] {split_name} done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default=None)
    parser.add_argument("--splits", nargs="+", default=None)
    args = parser.parse_args()
    run(args.version, args.splits)
