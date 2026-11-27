from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from ensol.features import smiles_to_graph
from ensol.model import EnSolModel, mixture_nll


class SolubilityPairs(Dataset):
    def __init__(self, frame: pd.DataFrame, row_indices: np.ndarray, graph_cache: dict[str, object]):
        self.frame = frame.iloc[row_indices].reset_index(drop=True)
        self.graph_cache = graph_cache

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        return (
            self.graph_cache[row["solute_smiles"]],
            self.graph_cache[row["solvent_smiles"]],
            float(row["temperature"]),
            float(row["logS"]),
            int(row["raw_row_id"]),
        )


def collate(batch):
    solutes, solvents, temperatures, targets, row_ids = zip(*batch)
    return (
        Batch.from_data_list(list(solutes)),
        Batch.from_data_list(list(solvents)),
        torch.tensor(temperatures, dtype=torch.float32),
        torch.tensor(targets, dtype=torch.float32),
        torch.tensor(row_ids, dtype=torch.long),
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def metrics(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float | int]:
    residual = truth - prediction
    return {
        "count": int(len(truth)),
        "rmse": float(np.sqrt(mean_squared_error(truth, prediction))),
        "mae": float(mean_absolute_error(truth, prediction)),
        "r2": float(r2_score(truth, prediction)),
        "pearson_r": float(pearsonr(truth, prediction).statistic),
        "spearman_r": float(spearmanr(truth, prediction).statistic),
        "within_0.7": float(np.mean(np.abs(residual) <= 0.7)),
        "within_1.0": float(np.mean(np.abs(residual) <= 1.0)),
    }


@torch.no_grad()
def evaluate(model: EnSolModel, loader: DataLoader, device: torch.device):
    model.eval()
    truths, predictions, uncertainties, row_ids = [], [], [], []
    nll_sum = 0.0
    observed = 0
    for solute, solvent, temperature, target, rows in loader:
        solute, solvent = solute.to(device), solvent.to(device)
        temperature = temperature.to(device)
        mu, sigma, pi = model(solute, solvent, temperature)
        nll_sum += float(mixture_nll(target.to(device), mu, sigma, pi).cpu()) * len(target)
        observed += len(target)
        prediction, variance = model.predictive_moments(mu, sigma, pi)
        truths.append(target.numpy())
        predictions.append(prediction.cpu().numpy())
        uncertainties.append(variance.cpu().numpy())
        row_ids.append(rows.numpy())
    truth = np.concatenate(truths)
    prediction = np.concatenate(predictions)
    uncertainty = np.concatenate(uncertainties)
    rows = np.concatenate(row_ids)
    scores = metrics(truth, prediction)
    scores["nll"] = nll_sum / observed
    return scores, truth, prediction, uncertainty, rows


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_graph_cache(frame: pd.DataFrame) -> dict[str, object]:
    smiles = sorted(set(frame["solute_smiles"]).union(frame["solvent_smiles"]))
    started = time.time()
    cache = {value: smiles_to_graph(value) for value in smiles}
    print(f"built {len(cache)} molecular graphs in {time.time() - started:.1f}s", flush=True)
    return cache


def load_pretrained_solute(model: EnSolModel, path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model.solute_embedding.load_state_dict(payload["solute_embedding_state"])
    incompatible = model.solute_encoder.load_state_dict(
        payload["solute_message_passing_state"], strict=False
    )
    if incompatible.unexpected_keys:
        raise ValueError(f"Unexpected pretrained EnSol keys: {incompatible.unexpected_keys}")
    return {
        "path": str(path),
        "pretraining_best_epoch": int(payload["best_epoch"]),
        "pretraining_validation": payload["validation"],
        "loaded_message_passing_tensors": len(payload["solute_message_passing_state"]),
        "randomly_initialized_pooling_tensors": incompatible.missing_keys,
    }


def save_checkpoint(path: Path, model, optimizer, epoch, best_score, history, seed, args) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": epoch,
            "best_validation_spearman": best_score if args.selection_metric == 'spearman_r' else
                max((r['validation']['spearman_r'] for r in history), default=-float('inf')),
            "best_selection_score": best_score,
            "history": history,
            "seed": seed,
            "config": vars(args),
            "torch_rng_state": torch.get_rng_state(),
            "numpy_rng_state": np.random.get_state(),
            "python_rng_state": random.getstate(),
        },
        temporary,
    )
    os.replace(temporary, path)


def run(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.dataset)
    required = {"raw_row_id", "solute_smiles", "solvent_smiles", "temperature", "logS", "split"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    train_indices = np.flatnonzero(frame["split"].eq("train").to_numpy())
    validation_indices = np.flatnonzero(frame["split"].eq("validation").to_numpy())
    test_indices = np.flatnonzero(frame["split"].eq("test").to_numpy())
    if args.residual_adapters and not args.freeze_solvation_pair:
        raise ValueError("Residual adapter pilot requires frozen paired encoder")
    if args.freeze_solvation_pair and (args.solvation_pretrained_pair is None or not args.descriptor_hybrid):
        raise ValueError("Frozen control requires the solvation-pretrained descriptor hybrid")
    if args.solvation_pretrained_pair is not None and (
            not args.descriptor_hybrid or args.pretrained_solute is not None or args.aqueous_pretrained_solute is not None):
        raise ValueError("Solvation pilot requires descriptor hybrid and no other pretraining")
    if args.aqueous_pretrained_solute is not None and (
            not args.descriptor_hybrid or args.pretrained_solute is not None):
        raise ValueError("Aqueous transfer pilot requires descriptor hybrid and no other pretraining")
    if args.descriptor_hybrid and (args.stacked_order is not None or args.geometry_order is not None
                                   or args.initialize_baseline is not None or args.pretrained_solute is not None
                                   or args.interaction_order != "early"):
        raise ValueError("Descriptor pilot uses original EnSol with random initialization")
    if args.stacked_order is not None and (args.geometry_order is not None or args.initialize_baseline is not None or args.pretrained_solute is not None):
        raise ValueError("Stacked experiment uses original 2D inputs and random initialization")
    if args.geometry_order is not None:
        from ensol.geometry import GeometryEnSol
        graph_cache = torch.load(args.geometry_cache, weights_only=False)
        if args.geometry_connectivity == "bonds":
            from ensol.geometry import bonded_geometry_graph
            graph_cache = {smiles: bonded_geometry_graph(smiles, graph) for smiles, graph in graph_cache.items()}
        if args.zero_geometry:
            for graph in graph_cache.values():
                graph.edge_attr[:, 6:] = 0.0
        expected = set(frame.solute_smiles).union(frame.solvent_smiles)
        if not expected.issubset(graph_cache):
            raise ValueError("Geometry cache is missing dataset molecules")
    else:
        graph_cache = build_graph_cache(frame)

    if args.descriptor_hybrid:
        from ensol.hybrid import attach_descriptors
        attach_descriptors(frame, graph_cache, args.descriptors, output_dir / "descriptor_scalers.npz")

    def loader(indices: np.ndarray, shuffle: bool) -> DataLoader:
        return DataLoader(
            SolubilityPairs(frame, indices, graph_cache),
            batch_size=args.batch_size,
            shuffle=shuffle,
            collate_fn=collate,
            num_workers=0,
        )

    train_loader = loader(train_indices, True)
    validation_loader = loader(validation_indices, False)
    test_loader = loader(test_indices, False)
    training_evaluation_loader = loader(train_indices, False) if args.log_training_evaluation else None
    device = select_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(os.cpu_count() or 1, args.cpu_threads))

    training_temperatures = frame.iloc[train_indices]["temperature"].to_numpy(dtype=np.float32)
    if args.descriptor_hybrid:
        from ensol.hybrid import DescriptorEnSol
        if args.freeze_solvation_pair:
            from ensol.frozen import FrozenDescriptorEnSol
            model = FrozenDescriptorEnSol(training_temperatures, hidden_dim=args.hidden_dim).to(device)
        else:
            model = DescriptorEnSol(training_temperatures, hidden_dim=args.hidden_dim).to(device)
    elif args.stacked_order is not None:
        from ensol.stacked import StackedEnSol
        model = StackedEnSol(training_temperatures, hidden_dim=args.hidden_dim, order=args.stacked_order).to(device)
    elif args.geometry_order is not None:
        model = GeometryEnSol(training_temperatures, hidden_dim=args.hidden_dim, order=args.geometry_order).to(device)
    else:
        model = EnSolModel(
            training_temperatures, hidden_dim=args.hidden_dim,
            interaction_order=args.interaction_order,
        ).to(device)
    pretraining_info = None
    if args.solvation_pretrained_pair is not None:
        from pretraining.solvation import load_solvation_pair
        pretraining_info = load_solvation_pair(model, args.solvation_pretrained_pair)
        (output_dir / "initialization_audit.json").write_text(json.dumps(pretraining_info, indent=2))
        print(json.dumps({"solvation_pretraining_loaded": pretraining_info}), flush=True)
    if args.aqueous_pretrained_solute is not None:
        from pretraining.aqueous import load_aqueous_encoder
        pretraining_info = load_aqueous_encoder(model, args.aqueous_pretrained_solute)
        (output_dir / "initialization_audit.json").write_text(json.dumps(pretraining_info, indent=2))
        print(json.dumps({"aqueous_pretraining_loaded": pretraining_info}), flush=True)
    if args.initialize_baseline is not None:
        from ensol.geometry import expand_baseline_weights
        initial = torch.load(args.initialize_baseline, map_location=device, weights_only=False)
        expanded = expand_baseline_weights(model, initial["model_state"])
        print(f"loaded baseline epoch {initial['epoch']}; zero-padded {expanded}", flush=True)
    if args.pretrained_solute is not None:
        pretraining_info = load_pretrained_solute(model, args.pretrained_solute)
        print(
            f"loaded pretrained solute message passing from {args.pretrained_solute}",
            flush=True,
        )
    if args.freeze_solvation_pair:
        model.freeze_pair()
    if args.residual_adapters:
        before = {key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
        rng = torch.get_rng_state().clone()
        model.add_residual_adapters(bottleneck=args.adapter_bottleneck,seed=args.seed)
        if not torch.equal(rng,torch.get_rng_state()):
            raise AssertionError("Adapter initialization changed training RNG")
        for key,value in before.items():
            if not torch.equal(value,model.state_dict()[key].detach().cpu()):
                raise AssertionError(f"Adapter initialization changed existing weight {key}")
        adapter_info={"bottleneck":args.adapter_bottleneck,"position":"After paired graph pooling, before FiLM and prediction head",
                      "zero_initialized_output":True,"existing_weights_unchanged":True,"rng_preserved":True,
                      "adapter_parameters":sum(p.numel() for name,p in model.named_parameters() if '_adapter.' in name)}
        (output_dir/'adapter_initialization_audit.json').write_text(json.dumps(adapter_info,indent=2))
        print(json.dumps({"residual_adapters":adapter_info}),flush=True)
        del before
    optimizer = make_optimizer(model, args.learning_rate, args.pretrained_learning_rate,
                               args.optimizer, args.weight_decay)
    if args.pretrained_learning_rate is not None or args.optimizer == 'adamw':
        if args.pretrained_learning_rate is not None and (args.solvation_pretrained_pair is None or args.freeze_solvation_pair):
            raise ValueError('Separate pretrained learning rate requires unfrozen solvation initialization')
        audit = {'optimizer': args.optimizer, 'weight_decay': args.weight_decay,
                 'groups': [{'name': group.get('name', 'all_trainable'), 'learning_rate': group['lr'],
                             'parameter_count': sum(p.numel() for p in group['params'])}
                            for group in optimizer.param_groups]}
        (output_dir/'optimizer_groups.json').write_text(json.dumps(audit, indent=2))
        print(json.dumps({'optimizer_groups': audit}), flush=True)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"device={device}; parameters={parameter_count:,}; train={len(train_indices)}; "
        f"validation={len(validation_indices)}; test={len(test_indices)}",
        flush=True,
    )

    latest_path = output_dir / f"ensol_seed_{args.seed}_latest.pt"
    best_path = output_dir / f"ensol_seed_{args.seed}_best.pt"
    history: list[dict] = []
    best_spearman = -float("inf")
    start_epoch = 1
    if latest_path.exists() and not args.overwrite:
        checkpoint = torch.load(latest_path, map_location=device, weights_only=False)
        if checkpoint['config'].get('selection_metric', 'spearman_r') != args.selection_metric:
            raise ValueError('Checkpoint selection metric changed on resume; use a separate run directory')
        if (checkpoint['config'].get('optimizer', 'adam') != args.optimizer or
                checkpoint['config'].get('weight_decay', 0.) != args.weight_decay):
            raise ValueError('Optimizer or weight decay changed on resume')
        if checkpoint['config'].get('pretrained_learning_rate') != args.pretrained_learning_rate:
            raise ValueError('Pretrained learning rate changed on resume')
        if args.pretrained_learning_rate is not None and checkpoint['config']['learning_rate'] != args.learning_rate:
            raise ValueError('Head learning rate changed on resume')
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        history = checkpoint["history"]
        best_spearman = checkpoint.get('best_selection_score', checkpoint["best_validation_spearman"])
        start_epoch = checkpoint["epoch"] + 1
        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
            np.random.set_state(checkpoint["numpy_rng_state"])
            random.setstate(checkpoint["python_rng_state"])
        print(f"resuming after epoch {checkpoint['epoch']}", flush=True)

    frozen_digest = None
    if args.freeze_solvation_pair:
        from ensol.frozen import build_pair_features, paired_digest, FrozenPairs
        features, lookup = build_pair_features(model, frame, graph_cache, output_dir / "frozen_pairs.pt",
                                              include_test=not args.validation_only)
        frozen_digest = paired_digest(model)
        def frozen_loader(indices,shuffle):
            return DataLoader(FrozenPairs(frame,indices,graph_cache,features,lookup),
                              batch_size=args.batch_size,shuffle=shuffle,num_workers=0)
        train_loader = frozen_loader(train_indices, True)
        validation_loader = frozen_loader(validation_indices, False)
        if not args.validation_only:
            test_loader = frozen_loader(test_indices, False)
        training_evaluation_loader = frozen_loader(train_indices, False) if args.log_training_evaluation else None
        print(f"Frozen paired encoder; trainable parameters={trainable_parameter_count:,}",flush=True)

    if args.log_training_evaluation and history and "train_evaluation" not in history[-1]:
        # Recover matching metrics for the saved endpoint (epoch 10), without
        # inventing NLL values for older epochs whose checkpoints were not kept.
        rng = torch.get_rng_state()
        train_scores, *_ = evaluate(model, training_evaluation_loader, device)
        validation_scores, *_ = evaluate(model, validation_loader, device)
        torch.set_rng_state(rng)
        history[-1]["train_evaluation"] = train_scores
        history[-1]["validation"]["nll"] = validation_scores["nll"]
        history[-1]["endpoint_metrics_reconstructed"] = True
        (output_dir / f"ensol_seed_{args.seed}_history.json").write_text(json.dumps(history, indent=2))
        print(json.dumps({"reconstructed_endpoint_epoch": history[-1]["epoch"], "train_evaluation": train_scores,
                          "validation": validation_scores}), flush=True)

    started = time.time()
    if args.initialize_baseline is not None and start_epoch == 1:
        initial_validation, *_ = evaluate(model, validation_loader, device)
        best_spearman = checkpoint_score(initial_validation, args.selection_metric)
        save_checkpoint(best_path, model, optimizer, 0, best_spearman, history, args.seed, args)
        print(json.dumps({"epoch": 0, "validation": initial_validation}), flush=True)
    for epoch in range(start_epoch, args.epochs + 1):
        if args.initialize_baseline is not None or args.stacked_order is not None:
            # Same architecture and epoch seed yield identical shuffled batches
            # in the zero-distance and real-distance arms, including on resume.
            set_seed(args.seed + epoch)
        model.train()
        total_loss = 0.0
        observed = 0
        epoch_started = time.time()
        for solute, solvent, temperature, target, _ in train_loader:
            solute, solvent = solute.to(device), solvent.to(device)
            temperature, target = temperature.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            mu, sigma, pi = model(solute, solvent, temperature)
            loss = mixture_nll(target, mu, sigma, pi)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite EnSol mixture loss")
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(target)
            observed += len(target)

        validation_metrics, *_ = evaluate(model, validation_loader, device)
        training_metrics = None
        if args.log_training_evaluation:
            rng = torch.get_rng_state()
            training_metrics, *_ = evaluate(model, training_evaluation_loader, device)
            torch.set_rng_state(rng)
        epoch_result = {
            "epoch": epoch,
            "train_nll": total_loss / observed,
            "validation": validation_metrics,
            "elapsed_seconds": time.time() - epoch_started,
        }
        if training_metrics is not None:
            epoch_result["train_evaluation"] = training_metrics
        history.append(epoch_result)
        print(json.dumps(epoch_result), flush=True)
        if checkpoint_score(validation_metrics, args.selection_metric) > best_spearman:
            best_spearman = checkpoint_score(validation_metrics, args.selection_metric)
            save_checkpoint(best_path, model, optimizer, epoch, best_spearman, history, args.seed, args)
        save_checkpoint(latest_path, model, optimizer, epoch, best_spearman, history, args.seed, args)
        (output_dir / f"ensol_seed_{args.seed}_history.json").write_text(json.dumps(history, indent=2))

    if not best_path.exists():
        raise FileNotFoundError("No best EnSol checkpoint was produced")
    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model_state"])
    if frozen_digest is not None:
        from ensol.frozen import paired_digest
        if paired_digest(model) != frozen_digest:
            raise AssertionError("Frozen graph weights changed during training")
        (output_dir / "frozen_weight_audit.json").write_text(json.dumps(
            {"paired_digest":frozen_digest,"unchanged_after_training":True,
             "trainable_parameters":trainable_parameter_count,"total_parameters":parameter_count},indent=2))
    validation_metrics, *_ = evaluate(model, validation_loader, device)
    if args.validation_only:
        result = {"architecture": "Descriptor-EnSol hybrid" if args.descriptor_hybrid else "EnSol",
                  "config": {**vars(args), "parameter_count": parameter_count,
                             "trainable_parameter_count": trainable_parameter_count},
                  "pretraining": pretraining_info,
                  "best_epoch": int(best["epoch"]), "validation": validation_metrics,
                  "test_evaluated": False, "elapsed_seconds_this_run": time.time() - started}
        (output_dir / f"ensol_seed_{args.seed}_metrics.json").write_text(json.dumps(result, indent=2, default=str))
        print(json.dumps(result, indent=2, default=str), flush=True)
        return result
    test_metrics, truth, prediction, uncertainty, row_ids = evaluate(model, test_loader, device)

    predictions = pd.DataFrame(
        {
            "raw_row_id": row_ids,
            "measured_logS": truth,
            "predicted_logS": prediction,
            "predictive_variance": uncertainty,
        }
    ).sort_values("raw_row_id")
    predictions.to_csv(output_dir / f"ensol_seed_{args.seed}_test_predictions.csv", index=False)

    result = {
        "architecture": (
            "Original EnSol + two FASTSOLV descriptor branches" if args.descriptor_hybrid else
            f"Two independent AttentiveFP atom blocks: {args.stacked_order} attention"
            if args.stacked_order is not None else
            f"Geometry EnSol: {args.geometry_order} attention, {args.geometry_connectivity} connectivity with distances"
            if args.geometry_order is not None else
            "EnSol adopted model: AttentiveFP + cross-attention + quantile-RBF FiLM + 3-Gaussian MDN"
        ),
        "source": "Nguyen et al., arXiv:2609.21151; official code commit 946a2addbd98b9f30f02bf494a0059c2e5c284e5c",
        "pretraining": pretraining_info,
        "config": {
            "stacked_order": args.stacked_order,
            "geometry_order": args.geometry_order,
            "geometry_connectivity": args.geometry_connectivity,
            "zero_geometry": args.zero_geometry,
            "initialize_baseline": str(args.initialize_baseline) if args.initialize_baseline else None,
            "interaction_order": args.interaction_order,
            "seed": args.seed,
            "hidden_dim": args.hidden_dim,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "pretrained_learning_rate": args.pretrained_learning_rate,
            "optimizer": args.optimizer,
            "weight_decay": args.weight_decay,
            "selection_metric": args.selection_metric,
            "epochs": args.epochs,
            "device": str(device),
            "parameter_count": parameter_count,
        },
        "split_counts": {
            "train": int(len(train_indices)),
            "validation": int(len(validation_indices)),
            "test": int(len(test_indices)),
        },
        "best_epoch": int(best["epoch"]),
        "validation": validation_metrics,
        "test": test_metrics,
        "mean_predictive_variance": float(uncertainty.mean()),
        "elapsed_seconds_this_run": time.time() - started,
    }
    (output_dir / f"ensol_seed_{args.seed}_metrics.json").write_text(json.dumps(result, indent=2))

    plt.figure(figsize=(6.5, 6.5))
    plt.scatter(truth, prediction, s=8, alpha=0.2)
    lower = min(float(truth.min()), float(prediction.min())) - 0.25
    upper = max(float(truth.max()), float(prediction.max())) + 0.25
    plt.plot([lower, upper], [lower, upper], color="black", linewidth=1)
    plt.plot([lower, upper], [lower + 1, upper + 1], color="tab:red", linestyle="--", linewidth=0.8)
    plt.plot([lower, upper], [lower - 1, upper - 1], color="tab:red", linestyle="--", linewidth=0.8)
    plt.xlim(lower, upper)
    plt.ylim(lower, upper)
    plt.xlabel("Measured logS (mol/L)")
    plt.ylabel("Predicted logS (mol/L)")
    plt.title(f"EnSol baseline — RMSE {test_metrics['rmse']:.3f}")
    plt.tight_layout()
    plt.savefig(output_dir / f"ensol_seed_{args.seed}_parity.png", dpi=200)
    plt.close()
    print(json.dumps(result, indent=2))
    return result


def checkpoint_score(metrics, selection_metric):
    if selection_metric == 'rmse':
        return -metrics['rmse']
    if selection_metric == 'spearman_r':
        return metrics['spearman_r']
    raise ValueError('Unknown checkpoint selection metric')


def make_optimizer(model, learning_rate, pretrained_learning_rate=None, optimizer_name='adam', weight_decay=0.):
    """Keep default Adam unchanged; optionally slow all six transferred modules."""
    if optimizer_name not in ('adam', 'adamw') or weight_decay < 0:
        raise ValueError('Invalid optimizer or negative weight decay')
    if optimizer_name == 'adam' and weight_decay != 0:
        raise ValueError('Nonzero weight decay in this experiment requires AdamW')
    optimizer_class = torch.optim.AdamW if optimizer_name == 'adamw' else torch.optim.Adam
    if pretrained_learning_rate is None:
        return optimizer_class((p for p in model.parameters() if p.requires_grad),
                               lr=learning_rate, weight_decay=weight_decay)
    if not 0 < pretrained_learning_rate <= learning_rate:
        raise ValueError('Pretrained learning rate must be positive and no larger than head rate')
    from pretraining.solvation import PAIRED_MODULES
    pretrained, fresh = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (pretrained if name.split('.')[0] in PAIRED_MODULES else fresh).append(parameter)
    if not pretrained or not fresh:
        raise ValueError('Both trainable pretrained modules and fresh modules are required')
    return optimizer_class([{'params': pretrained, 'lr': pretrained_learning_rate, 'name': 'pretrained_pair'},
                             {'params': fresh, 'lr': learning_rate, 'name': 'fresh_modules'}],
                            lr=learning_rate, weight_decay=weight_decay)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/dataset.csv.gz"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/ensol"))
    parser.add_argument("--pretrained-solute", type=Path)
    parser.add_argument("--aqueous-pretrained-solute", type=Path)
    parser.add_argument("--solvation-pretrained-pair", type=Path)
    parser.add_argument("--freeze-solvation-pair", action="store_true")
    parser.add_argument("--residual-adapters", action="store_true")
    parser.add_argument("--adapter-bottleneck", type=int, default=32)
    parser.add_argument("--descriptor-hybrid", action="store_true")
    parser.add_argument("--descriptors", type=Path, default=Path("data/processed/mordred_2d.csv"))
    parser.add_argument("--validation-only", action="store_true", help="Leave held-out test predictions unevaluated")
    parser.add_argument("--interaction-order", choices=("early", "contextual"), default="early")
    parser.add_argument("--stacked-order", choices=("early", "sandwich"))
    parser.add_argument("--geometry-order", choices=("early", "late"))
    parser.add_argument("--geometry-cache", type=Path, default=Path("data/processed/geometry/graphs.pt"))
    parser.add_argument("--geometry-connectivity", choices=("spatial", "bonds"), default="spatial")
    parser.add_argument("--zero-geometry", action="store_true")
    parser.add_argument("--initialize-baseline", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--pretrained-learning-rate", type=float)
    parser.add_argument("--optimizer", choices=('adam', 'adamw'), default='adam')
    parser.add_argument("--weight-decay", type=float, default=0.)
    parser.add_argument("--selection-metric", choices=('rmse', 'spearman_r'), default='spearman_r',
                        help='Use rmse for the new evaluation protocol; spearman_r preserves historical runners')
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--cpu-threads", type=int, default=10)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log-training-evaluation", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
