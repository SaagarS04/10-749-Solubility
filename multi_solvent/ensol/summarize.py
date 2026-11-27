from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


METRICS = ("rmse", "mae", "r2", "pearson_r", "spearman_r", "within_0.7", "within_1.0")


def summarize(output_dir: Path, seeds: list[int]) -> dict:
    runs = []
    for seed in seeds:
        path = output_dir / f"ensol_seed_{seed}_metrics.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing completed run: {path}")
        runs.append(json.loads(path.read_text()))

    aggregate = {}
    for partition in ("validation", "test"):
        aggregate[partition] = {}
        for metric in METRICS:
            values = np.asarray([run[partition][metric] for run in runs], dtype=float)
            aggregate[partition][metric] = {
                "mean": float(values.mean()),
                "sample_standard_deviation": float(values.std(ddof=1)),
                "values": {str(seed): float(value) for seed, value in zip(seeds, values)},
            }

    summary = {
        "protocol": "Three independently initialized EnSol runs; best epoch per seed selected by validation Spearman correlation",
        "seeds": seeds,
        "best_epochs": {str(seed): int(run["best_epoch"]) for seed, run in zip(seeds, runs)},
        "split_counts": runs[0]["split_counts"],
        "aggregate": aggregate,
    }
    target = output_dir / "ensol_three_seed_summary.json"
    target.write_text(json.dumps(summary, indent=2))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate completed EnSol seeds as mean and sample standard deviation.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/ensol"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(summarize(**vars(parse_args())), indent=2))
