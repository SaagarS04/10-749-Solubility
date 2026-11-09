"""Baseline 4: ECFP ridge. Morgan count fingerprint (radius 2, 2048 bits); ridge alpha from
logspace(-2, 4, 13) chosen on the inner validation set, then refit on train + validation."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from solu.baselines import common  # noqa: E402
from solu.baselines.common import CONFIG, iter_folds, load_cohort, load_split, repeats_for, timed, version_tag, write_preds  # noqa: E402

CFG = CONFIG["ecfp_ridge"]
ALPHAS = np.logspace(*CFG["alphas_log10"])


def fingerprints(smiles_list) -> np.ndarray:
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=CFG["radius"], fpSize=CFG["n_bits"])
    out = np.zeros((len(smiles_list), CFG["n_bits"]), dtype=np.float32)
    for i, smiles in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smiles)
        out[i] = generator.GetCountFingerprintAsNumPy(mol) if CFG["counts"] else generator.GetFingerprintAsNumPy(mol)
    return out


def ridge_select_and_predict(x, y, train, val, test, alphas=ALPHAS):
    """Choose alpha on val MAE, refit on train+val, predict test. Returns (pred, alpha)."""
    best_alpha, best_mae = None, np.inf
    for alpha in alphas:
        model = Ridge(alpha=alpha).fit(x[train], y[train])
        mae = float(np.mean(np.abs(model.predict(x[val]) - y[val])))
        if mae < best_mae:
            best_alpha, best_mae = alpha, mae
    fit = np.concatenate([train, val])
    model = Ridge(alpha=best_alpha).fit(x[fit], y[fit])
    return model.predict(x[test]), float(best_alpha)


def run(version=None, splits=None):
    cohort = load_cohort(version)
    y = cohort["logS"].to_numpy()
    keys = cohort["inchikey"].to_numpy()
    x = fingerprints(cohort["canonical_smiles"].tolist())
    tag = version_tag(version)
    chosen = []
    for split_name in splits or CONFIG["splits"]:
        split = load_split(split_name, version)
        repeats = repeats_for("cheap") if split_name == "random" else None
        with timed("ecfp_ridge", split_name, version=common.resolve_version(version)):
            for repeat, fold, train, val, test in iter_folds(split, cohort, repeats):
                pred, alpha = ridge_select_and_predict(x, y, train, val, test)
                chosen.append(dict(split=split_name, repeat=repeat, fold=fold, alpha=alpha))
                write_preds("ecfp_ridge", split_name, fold, repeat, keys[test], y[test], pred, version=tag)
        print(f"[ecfp_ridge] {split_name} done; alphas {[c['alpha'] for c in chosen if c['split'] == split_name]}", flush=True)
    common.update_manifest("baselines", {f"ecfp_ridge_alphas_{common.resolve_version(version)}": chosen})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default=None)
    parser.add_argument("--splits", nargs="+", default=None)
    args = parser.parse_args()
    run(args.version, args.splits)
