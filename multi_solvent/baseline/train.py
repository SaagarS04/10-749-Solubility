from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, Dataset

from baseline.model import FastSolvMLP


@dataclass
class TrainConfig:
    descriptor_count: int = 1613
    hidden_size: int = 3000
    hidden_layers: int = 2
    batch_size: int = 256
    learning_rate: float = 1.0e-4
    max_epochs: int = 100
    patience: int = 20
    sobolev_weight: float = 10.0
    seeds: tuple[int, ...] = (3511, 3512, 3513, 3514)


class SolubilityRows(Dataset):
    def __init__(
        self,
        rows: np.ndarray,
        solute_index: torch.Tensor,
        solvent_index: torch.Tensor,
        temperatures: torch.Tensor,
        targets: torch.Tensor,
        gradients: torch.Tensor,
        solute_features: torch.Tensor,
        solvent_features: torch.Tensor,
    ):
        self.rows = torch.as_tensor(rows, dtype=torch.long)
        self.solute_index = solute_index
        self.solvent_index = solvent_index
        self.temperatures = temperatures
        self.targets = targets
        self.gradients = gradients
        self.solute_features = solute_features
        self.solvent_features = solvent_features

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, item: int):
        row = self.rows[item]
        return (
            self.solute_features[self.solute_index[row]],
            self.solvent_features[self.solvent_index[row]],
            self.temperatures[row],
            self.targets[row],
            self.gradients[row],
            row,
        )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def weighted_standardize(features: np.ndarray, row_feature_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    counts = np.bincount(row_feature_indices, minlength=len(features)).astype(np.float64)
    finite = np.isfinite(features)
    weighted_valid = finite * counts[:, None]
    valid_counts = weighted_valid.sum(axis=0)
    sums = np.where(finite, features, 0.0) * counts[:, None]
    means = sums.sum(axis=0) / np.maximum(valid_counts, 1.0)
    centered = np.where(finite, features - means, 0.0)
    total_rows = float(len(row_feature_indices))
    variances = ((centered * centered) * counts[:, None]).sum(axis=0) / max(total_rows - 1.0, 1.0)
    variances[~np.isfinite(variances) | (variances <= 1.0e-12)] = 1.0
    scaled = (np.where(finite, features, means) - means) / np.sqrt(variances)
    scaled = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return scaled, means.astype(np.float32), variances.astype(np.float32)


def calculate_gradients(frame: pd.DataFrame, y_scaled: np.ndarray, t_scaled: np.ndarray) -> np.ndarray:
    work = frame[["Source", "solute_smiles", "solvent_smiles"]].copy()
    work["Source"] = work["Source"].fillna("missing_source").astype(str)
    work["row"] = np.arange(len(frame))
    work["y"] = y_scaled
    work["t"] = t_scaled
    gradients = np.full(len(frame), np.nan, dtype=np.float32)
    for _, group in work.groupby(["Source", "solute_smiles", "solvent_smiles"], sort=False):
        if len(group) < 2:
            continue
        order = np.argsort(group["t"].to_numpy())
        rows = group["row"].to_numpy(dtype=np.int64)[order]
        ts = group["t"].to_numpy(dtype=np.float64)[order]
        ys = group["y"].to_numpy(dtype=np.float64)[order]
        if len(np.unique(ts)) < 2:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            values = np.gradient(ys, ts)
        valid = np.isfinite(values) & (values > 0.0) & (np.abs(values) < 1.0)
        gradients[rows[valid]] = values[valid].astype(np.float32)
    return gradients


def metric_dict(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float | int | None]:
    residual = truth - prediction
    variable = len(truth) > 1 and np.std(truth) > 0 and np.std(prediction) > 0
    pearson = float(pearsonr(truth, prediction).statistic) if variable else None
    spearman = float(spearmanr(truth, prediction).statistic) if variable else None
    return {
        "count": int(len(truth)),
        "rmse": float(np.sqrt(mean_squared_error(truth, prediction))),
        "mae": float(mean_absolute_error(truth, prediction)),
        "r2": float(r2_score(truth, prediction)),
        "pearson_r": pearson,
        "spearman_r": spearman,
        "within_0.7": float(np.mean(np.abs(residual) <= 0.7)),
        "within_1.0": float(np.mean(np.abs(residual) <= 1.0)),
    }


@torch.no_grad()
def predict(model: FastSolvMLP, loader: DataLoader, device: torch.device, y_mean: float, y_std: float) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_predictions: list[np.ndarray] = []
    all_rows: list[np.ndarray] = []
    for solute, solvent, temperature, _, _, rows in loader:
        output = model(solute.to(device), solvent.to(device), temperature.to(device))
        all_predictions.append((output.squeeze(1).cpu().numpy() * y_std + y_mean))
        all_rows.append(rows.numpy())
    return np.concatenate(all_rows), np.concatenate(all_predictions)


def train_member(
    config: TrainConfig,
    seed: int,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    device: torch.device,
    y_mean: float,
    y_std: float,
    checkpoint_path: Path,
) -> dict:
    seed_everything(seed)
    model = FastSolvMLP(config.descriptor_count, config.hidden_size, config.hidden_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    best_state = None
    best_rmse = float("inf")
    best_epoch = -1
    stale_epochs = 0
    history: list[dict] = []
    started = time.time()

    for epoch in range(config.max_epochs):
        model.train()
        running_loss = 0.0
        observed = 0
        for solute, solvent, temperature, target, target_gradient, _ in train_loader:
            solute = solute.to(device)
            solvent = solvent.to(device)
            temperature = temperature.to(device).requires_grad_(config.sobolev_weight > 0)
            target = target.to(device)
            target_gradient = target_gradient.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(solute, solvent, temperature).squeeze(1)
            value_loss = torch.nn.functional.mse_loss(output, target)
            loss = value_loss
            gradient_loss = torch.zeros((), device=device)
            gradient_mask = torch.isfinite(target_gradient)
            if config.sobolev_weight > 0 and gradient_mask.any():
                predicted_gradient = torch.autograd.grad(output.sum(), temperature, create_graph=True)[0].squeeze(1)
                gradient_loss = torch.nn.functional.mse_loss(predicted_gradient[gradient_mask], target_gradient[gradient_mask])
                loss = loss + config.sobolev_weight * gradient_loss
            loss.backward()
            optimizer.step()
            batch_size = len(target)
            running_loss += float(loss.detach()) * batch_size
            observed += batch_size

        rows, validation_prediction = predict(model, validation_loader, device, y_mean, y_std)
        validation_truth = validation_loader.dataset.targets[rows].numpy() * y_std + y_mean
        validation_rmse = float(np.sqrt(mean_squared_error(validation_truth, validation_prediction)))
        epoch_result = {
            "epoch": epoch + 1,
            "train_loss": running_loss / observed,
            "validation_rmse": validation_rmse,
        }
        history.append(epoch_result)
        print(json.dumps({"seed": seed, **epoch_result}), flush=True)
        if validation_rmse < best_rmse - 1.0e-5:
            best_rmse = validation_rmse
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": best_state,
            "seed": seed,
            "config": asdict(config),
            "best_epoch": best_epoch,
            "validation_rmse": best_rmse,
        },
        checkpoint_path,
    )
    return {
        "model": model,
        "history": history,
        "best_epoch": best_epoch,
        "validation_rmse": best_rmse,
        "elapsed_seconds": time.time() - started,
    }


def run(args: argparse.Namespace) -> dict:
    config = TrainConfig(
        hidden_size=args.hidden_size,
        hidden_layers=args.hidden_layers,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        patience=args.patience,
        sobolev_weight=0.0 if args.disable_sobolev else args.sobolev_weight,
        seeds=tuple(args.seeds),
    )
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.dataset)
    descriptor_frame = pd.read_csv(args.descriptors)
    descriptor_names = descriptor_frame.columns[1:].tolist()
    if len(descriptor_names) != config.descriptor_count:
        raise ValueError(f"Expected {config.descriptor_count} descriptors, found {len(descriptor_names)}")
    smiles = descriptor_frame["smiles"].tolist()
    smiles_to_index = {value: idx for idx, value in enumerate(smiles)}
    features = descriptor_frame.iloc[:, 1:].to_numpy(dtype=np.float64)
    solute_index_np = frame["solute_smiles"].map(smiles_to_index).to_numpy(dtype=np.int64)
    solvent_index_np = frame["solvent_smiles"].map(smiles_to_index).to_numpy(dtype=np.int64)
    if np.any(solute_index_np < 0) or np.any(solvent_index_np < 0):
        raise ValueError("Descriptor table does not cover all dataset molecules")

    train_rows = np.flatnonzero(frame["split"].eq("train").to_numpy())
    validation_rows = np.flatnonzero(frame["split"].eq("validation").to_numpy())
    test_rows = np.flatnonzero(frame["split"].eq("test").to_numpy())
    scaled_solute_features, solute_feature_means, solute_feature_variances = weighted_standardize(
        features, solute_index_np[train_rows]
    )
    scaled_solvent_features, solvent_feature_means, solvent_feature_variances = weighted_standardize(
        features, solvent_index_np[train_rows]
    )

    temperature = frame["temperature"].to_numpy(dtype=np.float32)
    target = frame["logS"].to_numpy(dtype=np.float32)
    t_mean = float(temperature[train_rows].mean())
    t_std = float(temperature[train_rows].std(ddof=1))
    y_mean = float(target[train_rows].mean())
    y_std = float(target[train_rows].std(ddof=1))
    t_scaled = ((temperature - t_mean) / t_std).astype(np.float32)
    y_scaled = ((target - y_mean) / y_std).astype(np.float32)
    gradients = calculate_gradients(frame, y_scaled, t_scaled)

    tensors = {
        "solute_index": torch.from_numpy(solute_index_np.copy()),
        "solvent_index": torch.from_numpy(solvent_index_np.copy()),
        "temperatures": torch.from_numpy(t_scaled[:, None]),
        "targets": torch.from_numpy(y_scaled),
        "gradients": torch.from_numpy(gradients),
        "solute_features": torch.from_numpy(scaled_solute_features),
        "solvent_features": torch.from_numpy(scaled_solvent_features),
    }

    def make_loader(rows: np.ndarray, shuffle: bool) -> DataLoader:
        dataset = SolubilityRows(
            rows,
            tensors["solute_index"],
            tensors["solvent_index"],
            tensors["temperatures"],
            tensors["targets"],
            tensors["gradients"],
            tensors["solute_features"],
            tensors["solvent_features"],
        )
        return DataLoader(dataset, batch_size=config.batch_size if shuffle else 4096, shuffle=shuffle, num_workers=0)

    train_loader = make_loader(train_rows, True)
    validation_loader = make_loader(validation_rows, False)
    test_loader = make_loader(test_rows, False)
    device = torch.device(args.device if args.device != "auto" else ("mps" if torch.backends.mps.is_available() else "cpu"))
    if device.type == "cpu":
        torch.set_num_threads(min(os.cpu_count() or 1, args.cpu_threads))
    print(f"device={device}; train={len(train_rows)} validation={len(validation_rows)} test={len(test_rows)}")
    print(f"temperature gradients available={np.isfinite(gradients[train_rows]).sum()}/{len(train_rows)}")

    scaler_path = output_dir / "scalers.npz"
    np.savez_compressed(
        scaler_path,
        descriptor_names=np.asarray(descriptor_names),
        solute_feature_means=solute_feature_means,
        solute_feature_variances=solute_feature_variances,
        solvent_feature_means=solvent_feature_means,
        solvent_feature_variances=solvent_feature_variances,
        temperature_mean=t_mean,
        temperature_std=t_std,
        target_mean=y_mean,
        target_std=y_std,
    )

    member_predictions = []
    member_summaries = []
    for seed in config.seeds:
        checkpoint_path = output_dir / "checkpoints" / f"fastsolv_seed_{seed}.pt"
        if checkpoint_path.exists() and not args.overwrite:
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            model = FastSolvMLP(config.descriptor_count, config.hidden_size, config.hidden_layers).to(device)
            model.load_state_dict(checkpoint["model_state"])
            history_path = output_dir / f"history_seed_{seed}.json"
            history = json.loads(history_path.read_text()) if history_path.exists() else []
            result = {
                "model": model,
                "history": history,
                "best_epoch": checkpoint["best_epoch"],
                "validation_rmse": checkpoint["validation_rmse"],
                "elapsed_seconds": 0.0,
                "resumed_from_checkpoint": True,
            }
            print(f"seed={seed}: loaded completed checkpoint {checkpoint_path}", flush=True)
        else:
            result = train_member(
                config,
                seed,
                train_loader,
                validation_loader,
                device,
                y_mean,
                y_std,
                checkpoint_path,
            )
        rows, test_prediction = predict(result["model"], test_loader, device, y_mean, y_std)
        order = np.argsort(rows)
        member_predictions.append(test_prediction[order])
        test_truth = frame.iloc[np.sort(test_rows)]["logS"].to_numpy()
        member_summary = {key: value for key, value in result.items() if key not in {"model", "history"}}
        member_summary["seed"] = seed
        member_summary["test"] = metric_dict(test_truth, test_prediction[order])
        member_summaries.append(member_summary)
        with (output_dir / f"history_seed_{seed}.json").open("w") as handle:
            json.dump(result["history"], handle, indent=2)
        del result["model"]

    test_frame = frame.iloc[np.sort(test_rows)].copy().reset_index(drop=True)
    stacked = np.vstack(member_predictions)
    ensemble_prediction = stacked.mean(axis=0)
    test_frame["prediction"] = ensemble_prediction
    test_frame["ensemble_std"] = stacked.std(axis=0)
    for member_idx, seed in enumerate(config.seeds):
        test_frame[f"prediction_seed_{seed}"] = stacked[member_idx]
    test_frame.to_csv(output_dir / "test_predictions.csv", index=False)

    truth = test_frame["logS"].to_numpy()
    ensemble_metrics = metric_dict(truth, ensemble_prediction)
    train_mean_prediction = np.full_like(truth, y_mean)
    results = {
        "config": asdict(config),
        "device": str(device),
        "split_counts": {"train": len(train_rows), "validation": len(validation_rows), "test": len(test_rows)},
        "temperature_gradient_train_count": int(np.isfinite(gradients[train_rows]).sum()),
        "members": member_summaries,
        "train_mean_baseline": metric_dict(truth, train_mean_prediction),
        "ensemble": ensemble_metrics,
    }
    with (output_dir / "metrics.json").open("w") as handle:
        json.dump(results, handle, indent=2)

    plt.figure(figsize=(6.5, 6.5))
    plt.scatter(truth, ensemble_prediction, s=8, alpha=0.2)
    lower = min(float(truth.min()), float(ensemble_prediction.min())) - 0.25
    upper = max(float(truth.max()), float(ensemble_prediction.max())) + 0.25
    plt.plot([lower, upper], [lower, upper], color="black", linewidth=1)
    plt.plot([lower, upper], [lower + 1, upper + 1], color="tab:red", linestyle="--", linewidth=0.8)
    plt.plot([lower, upper], [lower - 1, upper - 1], color="tab:red", linestyle="--", linewidth=0.8)
    plt.xlim(lower, upper)
    plt.ylim(lower, upper)
    plt.xlabel("Measured logS (mol/L)")
    plt.ylabel("Predicted logS (mol/L)")
    plt.title(f"FASTSOLV baseline — RMSE {ensemble_metrics['rmse']:.3f}")
    plt.tight_layout()
    plt.savefig(output_dir / "parity.png", dpi=200)
    plt.close()
    print(json.dumps(results["ensemble"], indent=2))
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/dataset.csv.gz"))
    parser.add_argument("--descriptors", type=Path, default=Path("data/processed/mordred_2d.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[3511, 3512, 3513, 3514])
    parser.add_argument("--hidden-size", type=int, default=3000)
    parser.add_argument("--hidden-layers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--sobolev-weight", type=float, default=10.0)
    parser.add_argument("--disable-sobolev", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    parser.add_argument("--cpu-threads", type=int, default=10)
    parser.add_argument("--overwrite", action="store_true", help="Retrain members even when a completed checkpoint exists")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())

