"""Shared plumbing for every model: cohort, splits, fold iteration, prediction files, costs."""
from __future__ import annotations

import datetime as dt
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from solu.analysis.metrics import write_preds  # noqa: F401  (re-exported)

ROOT = Path(__file__).resolve().parents[3]
CONFIG = yaml.safe_load((ROOT / "configs" / "baselines.yaml").read_text(encoding="utf-8"))
DATA_CONFIG = yaml.safe_load((ROOT / "configs" / "data.yaml").read_text(encoding="utf-8"))
MAIN_VERSION = DATA_CONFIG["cohort"]["main_version"]
PROCESSED = ROOT / "data" / "processed"
SPLITS = ROOT / "splits"
RESULTS = ROOT / "results"
COSTS = RESULTS / "costs_raw.jsonl"


def resolve_version(version: str | None) -> str:
    return version or MAIN_VERSION


def version_tag(version: str | None) -> str | None:
    """None for the main version (plain results/preds), else the version name (results/preds_<v>)."""
    return None if resolve_version(version) == MAIN_VERSION else resolve_version(version)


def load_cohort(version: str | None = None) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / f"cohort_{resolve_version(version)}.parquet")


def load_split(name: str, version: str | None = None) -> dict:
    return json.loads((SPLITS / f"{name}_{resolve_version(version)}.json").read_text(encoding="utf-8"))


def iter_folds(split: dict, cohort: pd.DataFrame, repeats=None):
    """Yield (repeat, fold, train_idx, val_idx, test_idx) as integer positions into ``cohort``."""
    position = pd.Series(np.arange(len(cohort)), index=cohort["inchikey"])
    for fold in split["folds"]:
        if repeats is not None and fold["repeat"] not in repeats:
            continue
        yield (fold["repeat"], fold["fold"], position[fold["train"]].to_numpy(), position[fold["val"]].to_numpy(),
               position[fold["test"]].to_numpy())


def repeats_for(kind: str) -> list[int]:
    return CONFIG["random_repeats_cheap"] if kind == "cheap" else CONFIG["random_repeats_expensive"]


def record_cost(model: str, split: str, seconds: float, device: str = "cpu", **extra):
    RESULTS.mkdir(exist_ok=True)
    entry = dict(model=model, split=split, seconds=round(seconds, 2), device=device,
                 timestamp=dt.datetime.now().isoformat(timespec="seconds"), **extra)
    with COSTS.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry) + "\n")


@contextmanager
def timed(model: str, split: str, device: str = "cpu", **extra):
    started = time.monotonic()
    yield
    record_cost(model, split, time.monotonic() - started, device, **extra)


def update_manifest(stage: str, payload: dict):
    path = RESULTS / "run_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"stages": {}}
    manifest["stages"].setdefault(stage, {}).update(payload)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
