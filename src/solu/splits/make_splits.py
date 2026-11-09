"""Stage 2 - splits, computed once and saved as InChIKey lists.

* random:   the team's scheme. ``rng = default_rng(seed)``; for each of R repeats
            ``outer[r, rng.permutation(N_full)] = arange(N_full) % K`` on the FULL prepare_water
            population (10,421 / 10,467 rows), then restricted to the cohort. Verified against the
            team's saved ``folds.csv`` and ``folds.json`` on v20.
* scaffold: Bemis-Murcko scaffold groups (acyclic molecules share the empty scaffold), assigned
            greedily largest-first to the currently smallest fold (GroupKFold-style). Folds are
            scaffold-disjoint.
* size:     single split; test = largest 20 % by heavy-atom count (ties broken by cohort order).

Within every training fold a 10 % inner-validation subset of the same split type is held out
(random: random; scaffold: whole scaffold groups; size: random within train) for early stopping and
hyperparameter selection.

File format ``splits/{name}_{version}.json``:
    {"split": ..., "version": ..., "seed": ..., "n_folds": K, "repeats": R,
     "folds": [{"repeat": r, "fold": k, "train": [...], "val": [...], "test": [...]}, ...]}
``splits/{name}.json`` is a copy for the main version.

    python src/solu/splits/make_splits.py [--versions v20 v22]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from solu import pfdsim_bridge as bridge  # noqa: E402

CONFIG = yaml.safe_load((ROOT / "configs" / "splits.yaml").read_text(encoding="utf-8"))
PROCESSED = ROOT / "data" / "processed"
SPLITS = ROOT / "splits"
RESULTS = ROOT / "results"
MAIN_VERSION = yaml.safe_load((ROOT / "configs" / "data.yaml").read_text(encoding="utf-8"))["cohort"]["main_version"]


# ----------------------------------------------------------------------------- helpers
def inner_split(train_idx: np.ndarray, groups: np.ndarray | None, fraction: float, rng: np.random.Generator):
    """Hold out ~fraction of train as validation; whole groups when groups are given."""
    if groups is None:
        perm = rng.permutation(train_idx)
        n_val = int(round(fraction * len(train_idx)))
        return np.sort(perm[n_val:]), np.sort(perm[:n_val])
    by_group = defaultdict(list)
    for i in train_idx:
        by_group[groups[i]].append(i)
    order = sorted(by_group, key=lambda g: (-len(by_group[g]), str(g)))
    order = list(rng.permutation(order)) if CONFIG["scaffold"].get("shuffle_inner_groups", True) else order
    target = fraction * len(train_idx)
    val, count = [], 0
    # whole groups, in shuffled order, but never let a huge group (e.g. all acyclic molecules) blow past the target
    for g in order:
        if count >= target:
            break
        if count + len(by_group[g]) > 1.05 * target:
            continue
        val.extend(by_group[g])
        count += len(by_group[g])
    val = np.array(sorted(val), dtype=int)
    return np.setdiff1d(train_idx, val), val


def team_outer_folds(n_full: int, seed: int, repeats: int, k: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    outer = np.empty((repeats, n_full), dtype=np.int16)
    for repeat in range(repeats):
        outer[repeat, rng.permutation(n_full)] = np.arange(n_full) % k
    return outer


# ----------------------------------------------------------------------------- splits
def random_split(cohort: pd.DataFrame, version: str) -> dict:
    cfg = CONFIG["random"]
    audit = json.loads((RESULTS / f"cohort_audit_{version}.json").read_text(encoding="utf-8"))
    n_full = audit["full_population"]
    outer = team_outer_folds(n_full, cfg["seed"], cfg["repeats"], cfg["n_folds"])[:, cohort["team_index"].to_numpy()]
    folds = []
    rng = np.random.default_rng(cfg["seed"] + 1)  # inner validation only; never changes the outer folds
    for repeat in range(cfg["repeats"]):
        for fold in range(cfg["n_folds"]):
            test = np.flatnonzero(outer[repeat] == fold)
            train_all = np.flatnonzero(outer[repeat] != fold)
            train, val = inner_split(train_all, None, CONFIG["inner_validation_fraction"], rng)
            folds.append(dict(repeat=repeat, fold=fold, train=train, val=val, test=test))
    return dict(split="random", seed=cfg["seed"], n_folds=cfg["n_folds"], repeats=cfg["repeats"], folds=folds, outer=outer)


def scaffold_split(cohort: pd.DataFrame) -> dict:
    cfg = CONFIG["scaffold"]
    k = cfg["n_folds"]
    scaffolds = cohort["scaffold"].to_numpy()
    by_scaffold = defaultdict(list)
    for i, s in enumerate(scaffolds):
        by_scaffold[s].append(i)
    # largest group first; deterministic tie-break on the scaffold string
    order = sorted(by_scaffold, key=lambda s: (-len(by_scaffold[s]), s))
    assignment = np.full(len(cohort), -1, dtype=int)
    sizes = np.zeros(k, dtype=int)
    for s in order:
        fold = int(np.argmin(sizes))  # ties -> lowest fold index
        assignment[by_scaffold[s]] = fold
        sizes[fold] += len(by_scaffold[s])
    rng = np.random.default_rng(cfg["seed"])
    folds = []
    for fold in range(k):
        test = np.flatnonzero(assignment == fold)
        train_all = np.flatnonzero(assignment != fold)
        train, val = inner_split(train_all, scaffolds, CONFIG["inner_validation_fraction"], rng)
        folds.append(dict(repeat=0, fold=fold, train=train, val=val, test=test))
    return dict(split="scaffold", seed=cfg["seed"], n_folds=k, repeats=1, folds=folds, assignment=assignment)


def size_split(cohort: pd.DataFrame) -> dict:
    cfg = CONFIG["size"]
    heavy = cohort["heavy_atoms"].to_numpy()
    order = np.lexsort((np.arange(len(cohort)), heavy))  # ascending heavy atoms, then cohort order
    n_test = int(round(cfg["test_fraction"] * len(cohort)))
    test = np.sort(order[-n_test:])
    train_all = np.sort(order[:-n_test])
    rng = np.random.default_rng(cfg["seed"])
    train, val = inner_split(train_all, None, CONFIG["inner_validation_fraction"], rng)
    return dict(split="size", seed=cfg["seed"], n_folds=1, repeats=1, folds=[dict(repeat=0, fold=0, train=train, val=val, test=test)],
                threshold_heavy_atoms=int(heavy[test].min()))


# ----------------------------------------------------------------------------- checks
def verify_against_team(outer: np.ndarray, cohort: pd.DataFrame) -> dict:
    """v20 only: our outer folds must equal the team's folds.csv (full population) and folds.json (clean subset)."""
    result = {}
    team = pd.read_csv(bridge.TEAM_RESULTS / "aqueous-count-regression" / "folds.csv")
    full = np.full((int(team["repeat"].max()) + 1, int(team["index"].max()) + 1), -1, dtype=int)
    full[team["repeat"], team["index"]] = team["fold"]
    team_subset = full[:, cohort["team_index"].to_numpy()]
    result["folds_csv_identical"] = bool(np.array_equal(team_subset, outer))
    result["folds_csv_disagreements"] = int((team_subset != outer).sum())
    entries = json.loads((bridge.TEAM_RESULTS / "expanded-nannoolal-regression" / "folds.json").read_text(encoding="utf-8"))
    mismatched = 0
    for entry in entries:
        ours_test = np.flatnonzero(outer[entry["repeat"]] == entry["fold"])
        ours_train = np.flatnonzero(outer[entry["repeat"]] != entry["fold"])
        if not (np.array_equal(ours_test, np.array(entry["test_indices"])) and np.array_equal(ours_train, np.array(entry["training_indices"]))):
            mismatched += 1
    result["folds_json_entries"] = len(entries)
    result["folds_json_mismatched_entries"] = mismatched
    result["passed"] = result["folds_csv_identical"] and mismatched == 0
    return result


def check_partition(split: dict, n: int, scaffolds=None):
    for f in split["folds"]:
        parts = [np.asarray(f[k]) for k in ("train", "val", "test")]
        joined = np.concatenate(parts)
        assert len(joined) == n and len(np.unique(joined)) == n, f"{split['split']} fold {f['fold']} is not a partition"
        if scaffolds is not None:
            assert not set(scaffolds[parts[0]]) & set(scaffolds[parts[2]]), "scaffold leak train/test"
            assert not set(scaffolds[parts[1]]) & set(scaffolds[parts[2]]), "scaffold leak val/test"
            assert not set(scaffolds[parts[0]]) & set(scaffolds[parts[1]]), "scaffold leak train/val"


def split_stats(split: dict, cohort: pd.DataFrame) -> list[dict]:
    rows = []
    block = cohort["inchikey"].str[:14].to_numpy()
    y = cohort["logS"].to_numpy()
    heavy = cohort["heavy_atoms"].to_numpy()
    scaff = cohort["scaffold"].to_numpy()
    for f in split["folds"]:
        tr, va, te = (np.asarray(f[k]) for k in ("train", "val", "test"))
        trainval = np.concatenate([tr, va])
        collisions = len(set(block[trainval]) & set(block[te]))
        rows.append(dict(split=split["split"], repeat=f["repeat"], fold=f["fold"], n_train=len(tr), n_val=len(va), n_test=len(te),
                         scaffolds_train=len(set(scaff[tr])), scaffolds_test=len(set(scaff[te])),
                         scaffold_overlap_train_test=len(set(scaff[trainval]) & set(scaff[te])),
                         connectivity_block_collisions_trainval_test=collisions,
                         logS_mean_train=float(y[tr].mean()), logS_std_train=float(y[tr].std()),
                         logS_mean_test=float(y[te].mean()), logS_std_test=float(y[te].std()),
                         heavy_median_train=float(np.median(heavy[tr])), heavy_median_test=float(np.median(heavy[te]))))
    return rows


# ----------------------------------------------------------------------------- io
def to_json(split: dict, cohort: pd.DataFrame, version: str, path: Path, extra: dict):
    keys = cohort["inchikey"].to_numpy()
    payload = dict(split=split["split"], version=version, seed=split["seed"], n_folds=split["n_folds"], repeats=split["repeats"],
                   inner_validation_fraction=CONFIG["inner_validation_fraction"], created=dt.datetime.now().isoformat(timespec="seconds"),
                   **extra,
                   folds=[dict(repeat=f["repeat"], fold=f["fold"], train=keys[f["train"]].tolist(), val=keys[f["val"]].tolist(),
                               test=keys[f["test"]].tolist()) for f in split["folds"]])
    path.write_text(json.dumps(payload), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--versions", nargs="+", default=["v20", "v22"])
    args = parser.parse_args()
    started = time.monotonic()
    SPLITS.mkdir(exist_ok=True)
    stats, verification = [], {}
    for version in args.versions:
        cohort = pd.read_parquet(PROCESSED / f"cohort_{version}.parquet")
        n = len(cohort)
        scaffolds = cohort["scaffold"].to_numpy()
        rnd = random_split(cohort, version)
        check_partition(rnd, n)
        extra = {}
        if version == "v20":
            verification = verify_against_team(rnd["outer"], cohort)
            extra["team_fold_verification"] = verification
            print(f"[v20] random folds vs team: {verification}", flush=True)
            if not verification["passed"]:
                print("GATE FAILED: random folds do not reproduce the team's folds", file=sys.stderr)
                sys.exit(3)
        to_json(rnd, cohort, version, SPLITS / f"random_{version}.json", extra)
        sc = scaffold_split(cohort)
        check_partition(sc, n, scaffolds)
        to_json(sc, cohort, version, SPLITS / f"scaffold_{version}.json", dict(n_scaffolds=int(len(set(scaffolds)))))
        sz = size_split(cohort)
        check_partition(sz, n)
        to_json(sz, cohort, version, SPLITS / f"size_{version}.json", dict(test_fraction=CONFIG["size"]["test_fraction"],
                                                                         threshold_heavy_atoms=sz["threshold_heavy_atoms"]))
        for split in (rnd, sc, sz):
            for row in split_stats(split, cohort):
                stats.append(dict(version=version, **row))
        print(f"[{version}] random {len(rnd['folds'])} folds, scaffold {len(sc['folds'])} folds "
              f"(sizes {[len(f['test']) for f in sc['folds']]}), size split test={len(sz['folds'][0]['test'])} "
              f"(heavy atoms >= {sz['threshold_heavy_atoms']})", flush=True)
    for name in ("random", "scaffold", "size"):
        shutil.copyfile(SPLITS / f"{name}_{MAIN_VERSION}.json", SPLITS / f"{name}.json")
    frame = pd.DataFrame(stats)
    frame.to_csv(RESULTS / "split_stats.csv", index=False)
    manifest_path = RESULTS / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["stages"]["splits"] = dict(timestamp=dt.datetime.now().isoformat(timespec="seconds"), main_version=MAIN_VERSION,
                                         config=CONFIG, team_fold_verification_v20=verification,
                                         wall_clock_seconds=round(time.monotonic() - started, 1))
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {RESULTS / 'split_stats.csv'} ({len(frame)} rows) in {time.monotonic() - started:.1f}s")


if __name__ == "__main__":
    main()
