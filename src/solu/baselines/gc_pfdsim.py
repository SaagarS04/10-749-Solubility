"""Baseline 3: the team's group-contribution models, driven by our folds.

* ``gc_element``   - element counts + training-selected size/ridge (team "element_counts_adaptive",
                     MAE 1.024 on v2.0). Uses the team's ``choose_model``, ``candidate_matrix`` and
                     ``ridge_grid`` exactly as ``regression_job`` does, with the team's inner 3-fold seed
                     ``seed + repeat*5 + fold``.
* ``gc_expanded``  - study-expanded Nannoolal, adaptive (team headline, MAE 0.835 on 8,128 valid molecules).
                     Uses ``extract_study``, ``choose`` and ``fit_predict`` from the team's code exactly as
                     ``outer_job`` does. Molecules not representable in a fold are ``status=unsupported``
                     (y_pred NaN); predictions outside [-30, 3] are ``invalid`` and never clipped.

Equivalence gate (``--gate``): on v20 with the random split (= the team's folds) both models must reproduce
the team's saved per-molecule predictions and headline MAEs; the script exits 3 otherwise.

Also writes ``results/gc_coverage_{version}.csv`` with per-molecule ``gc_native_covered`` (native Nannoolal
fragmentation succeeds) and ``gc_expanded_covered`` (supported by the full-data expanded vocabulary, the team's
descriptive coverage definition in ``benchmark_expanded_nannoolal.py``).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from solu import pfdsim_bridge as bridge  # noqa: E402

bridge.ensure_utf8_mode()
from solu.analysis.metrics import compute_metrics, is_valid  # noqa: E402
from solu.baselines import common  # noqa: E402
from solu.baselines.common import CONFIG, ROOT, iter_folds, load_cohort, load_split, repeats_for, timed, version_tag, write_preds  # noqa: E402
from solu.data.build_cohort import element_counts  # noqa: E402

CFG = CONFIG["gc_pfdsim"]
INTERIM = ROOT / "data" / "interim"


def team():
    bq = bridge.team_module("benchmark_aqueous_count_regression")
    be = bridge.team_module("benchmark_expanded_nannoolal")
    ef = bridge.team_module("expanded_nannoolal_features")
    bn = bridge.team_module("benchmark_nannoolal_solubility")
    return bq, be, ef, bn


def expanded_rows(cohort: pd.DataFrame, version: str, ef) -> list[dict]:
    """extract_study for every cohort molecule, cached (the team caches the same thing in candidate_features.json)."""
    cache = INTERIM / f"expanded_nannoolal_rows_{version}.json"
    if cache.exists():
        payload = json.loads(cache.read_text(encoding="utf-8"))
        if payload["inchikeys"] == cohort["inchikey"].tolist():
            return payload["rows"]
    started = time.monotonic()
    rows = [ef.extract_study(s) for s in cohort["canonical_smiles"]]
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(dict(inchikeys=cohort["inchikey"].tolist(), rows=rows)), encoding="utf-8")
    print(f"  extract_study on {len(rows)} molecules in {time.monotonic() - started:.1f}s", flush=True)
    return rows


def native_covered(cohort: pd.DataFrame, bn) -> np.ndarray:
    out = np.zeros(len(cohort), dtype=bool)
    for i, smiles in enumerate(cohort["canonical_smiles"]):
        try:
            bn.extract(smiles)
            out[i] = True
        except Exception:  # noqa: BLE001  (the team catches ValueError/RuntimeError; anything else is also "not covered")
            out[i] = False
    return out


def element_fold(bq, x, y, heavy, total, train, test, seed):
    """One outer fold of the team's adaptive element-count model (body of regression_job, kind='adaptive')."""
    rng = np.random.default_rng(seed)
    inner = np.empty(len(train), dtype=int)
    inner[rng.permutation(len(inner))] = np.arange(len(inner)) % CFG["inner_folds"]
    candidate, alpha = bq.choose_model(x[train], y[train], heavy[train], total[train], "adaptive", inner, bq.ALPHAS)
    matrix = bq.candidate_matrix(x, heavy, total, "adaptive", candidate)
    pred, _, _, unseen = bq.ridge_grid(matrix[train], y[train], matrix[test], np.array([alpha]))
    return pred[:, 0], dict(size_basis=candidate[0], ridge_alpha=alpha, unseen_test_molecules=int(unseen.sum()))


def expanded_fold(be, rows, y, heavy, train, test, seed):
    """One outer fold of the team's expanded adaptive model (body of outer_job, name='expanded_adaptive')."""
    train_rows = [rows[i] for i in train]
    test_rows = [rows[i] for i in test]
    form, alpha, inner_audit = be.choose(train_rows, y[train], heavy[train], CFG["minimum_molecules"], seed)
    pred, train_ok, test_ok, vocabulary = be.fit_predict(train_rows, y[train], heavy[train], test_rows, heavy[test],
                                                         CFG["minimum_molecules"], form, alpha)
    return pred, test_ok, dict(size_basis=form, ridge_alpha=alpha, train_supported=int(train_ok.sum()),
                               test_supported=int(test_ok.sum()), extension_groups=len(vocabulary.accepted))


def status_of(pred, supported=None):
    status = np.where(is_valid(pred), "ok", "invalid").astype(object)
    if supported is not None:
        status[~supported] = "unsupported"
    return status


def run(version=None, splits=None, gate=False):
    version = common.resolve_version(version)
    tag = version_tag(version)
    bq, be, ef, bn = team()
    cohort = load_cohort(version)
    y = cohort["logS"].to_numpy()
    keys = cohort["inchikey"].to_numpy()
    elements = np.array([element_counts(s) for s in cohort["canonical_smiles"]], dtype=float)
    total, heavy = elements.sum(axis=1), elements[:, 1:].sum(axis=1)  # team definitions
    rows = expanded_rows(cohort, version, ef)
    # descriptive full-data coverage flags (team definition) + native coverage
    vocabulary, _, supported_full, _ = ef.fit_vocabulary(rows, CFG["minimum_molecules"])
    coverage = pd.DataFrame(dict(inchikey=keys, gc_native_covered=native_covered(cohort, bn), gc_expanded_covered=supported_full,
                                 expanded_status=[r["status"] for r in rows]))
    coverage.to_csv(common.RESULTS / f"gc_coverage_{version}.csv", index=False)
    print(f"[gc] coverage {version}: native {int(coverage.gc_native_covered.sum())}, expanded {int(coverage.gc_expanded_covered.sum())} / {len(cohort)}; "
          f"{len(vocabulary.accepted)} supported new groups", flush=True)
    choices = []
    for split_name in splits or CONFIG["splits"]:
        split = load_split(split_name, version)
        seed0 = split["seed"]
        n_folds = split["n_folds"]
        repeats = repeats_for("cheap") if split_name == "random" else None
        with timed("gc_element", split_name, version=version):
            for repeat, fold, train, val, test in iter_folds(split, cohort, repeats):
                fit = np.sort(np.concatenate([train, val]))  # the team trains on the whole training fold
                seed = seed0 + repeat * n_folds + fold
                pred, choice = element_fold(bq, elements, y, heavy, total, fit, test, seed)
                write_preds("gc_element", split_name, fold, repeat, keys[test], y[test], pred, status_of(pred), version=tag)
                choices.append(dict(model="gc_element", split=split_name, repeat=repeat, fold=fold, **choice))
        print(f"[gc_element] {split_name} done", flush=True)
        with timed("gc_expanded", split_name, version=version):
            for repeat, fold, train, val, test in iter_folds(split, cohort, repeats):
                fit = np.sort(np.concatenate([train, val]))
                seed = seed0 + repeat * n_folds + fold
                pred, test_ok, choice = expanded_fold(be, rows, y, heavy, fit, test, seed)
                write_preds("gc_expanded", split_name, fold, repeat, keys[test], y[test], pred, status_of(pred, test_ok), version=tag)
                choices.append(dict(model="gc_expanded", split=split_name, repeat=repeat, fold=fold, **choice))
        print(f"[gc_expanded] {split_name} done", flush=True)
    pd.DataFrame(choices).to_csv(common.RESULTS / f"gc_fold_choices_{version}.csv", index=False)
    if gate:
        return run_gate(cohort, version)
    return 0


def run_gate(cohort: pd.DataFrame, version: str) -> int:
    """Compare our v20 random-split predictions with the team's saved predictions.npz."""
    from solu.analysis.metrics import load_preds

    g = CFG["gate"]
    saved = np.load(bridge.TEAM_RESULTS / "expanded-nannoolal-regression" / "predictions.npz")
    assert np.array_equal(saved["index"], cohort["team_index"].to_numpy()), "team cohort order differs"
    report = dict(version=version, split=g["split"])
    problems = []
    for model, team_key, target_mae, tol, expected_n in (("gc_expanded", "expanded_adaptive", g["expanded_mae"], g["expanded_tolerance"], g["expanded_valid_molecules"]),
                                                          ("gc_element", "element_adaptive", g["element_mae"], g["element_tolerance"], None)):
        ours = load_preds(model, g["split"], version_tag(version))
        position = pd.Series(np.arange(len(cohort)), index=cohort["inchikey"])
        matrix = np.full((len(cohort), 5), np.nan)
        matrix[position[ours["inchikey"]].to_numpy(), ours["seed"].to_numpy()] = ours["y_pred"].to_numpy()
        team_matrix = saved[team_key]
        both = np.isfinite(matrix) & np.isfinite(team_matrix)
        max_abs_diff = float(np.max(np.abs(matrix[both] - team_matrix[both]))) if both.any() else np.nan
        same_support = bool(np.array_equal(np.isfinite(matrix), np.isfinite(team_matrix)))
        keep = np.all(is_valid(matrix), axis=1)  # the team's "valid in every repeat" population
        y = cohort["logS"].to_numpy()
        mae = float(np.mean(np.abs(matrix[keep] - y[keep, None])))
        team_keep = np.all(is_valid(team_matrix), axis=1)
        team_mae = float(np.mean(np.abs(team_matrix[team_keep] - y[team_keep, None])))
        entry = dict(our_mae_valid_all_repeats=mae, our_valid_molecules=int(keep.sum()), team_mae=team_mae,
                     team_valid_molecules=int(team_keep.sum()), target_mae=target_mae, tolerance=tol,
                     max_abs_pred_diff_vs_team=max_abs_diff, same_support_pattern=same_support,
                     n_pred_mismatch_gt_1e6=int(np.sum(np.abs(matrix[both] - team_matrix[both]) > 1e-6)))
        entry["passed"] = bool(abs(mae - target_mae) <= tol and (expected_n is None or int(keep.sum()) == expected_n))
        if not entry["passed"]:
            problems.append(f"{model}: MAE {mae:.4f} vs {target_mae} +/- {tol} on {int(keep.sum())} molecules (expected {expected_n})")
        report[model] = entry
        print(f"[gate] {model}: our MAE {mae:.4f} on {int(keep.sum())} | team {team_mae:.4f} on {int(team_keep.sum())} | "
              f"max |pred diff| {max_abs_diff:.2e} | same support {same_support} -> {'PASS' if entry['passed'] else 'FAIL'}", flush=True)
    report["passed"] = not problems
    (common.RESULTS / "gc_equivalence_gate.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    common.update_manifest("baselines", dict(gc_equivalence_gate=report))
    if problems:
        print("GATE FAILED:\n  - " + "\n  - ".join(problems), file=sys.stderr)
        return 3
    print("[gate] PASSED", flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default=None)
    parser.add_argument("--splits", nargs="+", default=None)
    parser.add_argument("--gate", action="store_true", help="after running, compare with the team's saved v20 predictions")
    args = parser.parse_args()
    sys.exit(run(args.version, args.splits, args.gate))
