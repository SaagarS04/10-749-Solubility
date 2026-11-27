"""Generate the project report from completed experiment artifacts."""
import argparse
import datetime
import json
import re
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np


EXPERIMENTS = [
    ("Original EnSol", "ensol", "10 epochs, seed 42"),
    ("GDB-17 pretrained EnSol", "ensol_pretrained", "10 epochs, seed 42"),
    ("Existing layers moved around attention", "ensol_contextual", "10 epochs, seed 42"),
    ("Spatial geometry after attention", "ensol_geometry/early", "10 epochs, seed 42"),
    ("Spatial geometry before attention", "ensol_geometry/late", "10 epochs, seed 42"),
    ("Bond distances only", "ensol_geometry/bond_only", "10 epochs, seed 42"),
    ("Warm start with zero distance inputs", "ensol_distance_control/zero", "10 extra epochs; starting checkpoint retained"),
    ("Warm start with real distance inputs", "ensol_distance_control/real", "10 extra epochs; starting checkpoint retained"),
    ("Full GNN before and after attention", "ensol_stacked/sandwich", "10 epochs, seed 42"),
    ("Equal depth after attention", "ensol_stacked/early", "10 epochs, seed 42"),
    ("Original EnSol extended", "ensol_long/original", "30 total epochs, seed 42"),
    ("Full GNN around attention extended", "ensol_long/sandwich", "30 total epochs, seed 42"),
    ("Equal depth after attention extended", "ensol_long/early", "30 total epochs, seed 42"),
    ("Descriptors plus EnSol", "ensol_hybrid", "30 epochs, seed 42"),
]


def load(root, path):
    return json.loads((root / path).read_text())


def build_report(root, scaling=None):
    if scaling is None:
        state = load(root, "artifacts/ensol_data_scaling/experiment_status.json")
        if state["stage"] != "complete":
            raise ValueError("The report requires completed data-scaling experiments")
        scaling = load(root, "artifacts/ensol_data_scaling/results.json")
    arms = sorted(scaling["arms"], key=lambda arm: arm["fraction"])
    if [a["fraction"] for a in arms] != [.25, .5, 1.]:
        raise ValueError("Expected all three data fractions")
    fast = load(root, "outputs/fastsolv_baseline_metrics.json")
    ensemble = load(root, "artifacts/ensol_hybrid_ensemble/metrics.json")
    hybrid = load(root, "artifacts/ensol_hybrid/ensol_seed_42_metrics.json")
    original = load(root, "artifacts/ensol_long/original/ensol_seed_42_metrics.json")
    fullhistory = load(root, "artifacts/ensol_hybrid/ensol_seed_42_history.json")
    records = [(label, directory, budget, load(root, f"artifacts/{directory}/ensol_seed_42_metrics.json"))
               for label, directory, budget in EXPERIMENTS]
    date = datetime.datetime.now(ZoneInfo("America/New_York")).strftime("%B %d, %Y")
    f, e = fast["ensemble"], ensemble["ensemble"]
    parts = ["# Solubility modeling experiments and results\n",
             f"Completed experiment summary as of {date}.\n",
             f"The four-model descriptor–EnSol ensemble achieved test RMSE **{e['rmse']:.4f}** and MAE **{e['mae']:.4f}**, "
             f"compared with FASTSOLV's four-model RMSE **{f['rmse']:.4f}** and MAE **{f['mae']:.4f}**. "
             "Descriptors and ensembling improved point predictions; larger graph architectures and the tested geometry inputs did not consistently improve validation performance. "
             "The results show a substantial generalization gap, while the data-scaling experiment below tests whether increasing solute diversity helps.\n",
             "## Dataset and evaluation\n",
             "The prepared BigSolDB 2.2 dataset uses a fixed 80/10/10 split by solute: "
             "98,294 training measurements from 1,300 solutes, 12,650 validation measurements from 162 solutes, "
             "and 11,305 test measurements from 162 solutes. Training contains 72 solvents. "
             "The target is log10 molar solubility. Models receive both solute and solvent identity and temperature. "
             "All reported comparisons use this split, not the external datasets or splits in the original papers.\n",
             "EnSol checkpoints are selected by validation Spearman correlation. FASTSOLV uses validation RMSE and a different training budget and objective. "
             "Several earlier pilots repeatedly examined the same test set, so comparisons are exploratory rather than a pristine final assessment. "
             "Most architecture pilots use one seed. The data-scaling runs use validation only and do not introduce another test evaluation.\n",
             "## Baseline architectures\n",
             "FASTSOLV uses 1,613 calculated 2D descriptors for each molecule and temperature as input to a multilayer perceptron. "
             "Our baseline uses four random seeds and includes the implemented temperature-gradient training objective. "
             "The descriptors provide chemical information without learned graph message passing.\n",
             "The adopted EnSol implementation parses SMILES into graphs with explicit hydrogen atoms, 12 features per atom, and six per bond. "
             "Separate linear layers embed atoms into 256 dimensions. Four-head bidirectional cross-attention acts on those atom embeddings, "
             "followed by AttentiveFP with two atom-message layers for the solute and one for the solvent, and respective graph-readout timesteps of two and one. "
             "Temperature is encoded with quantile-based radial basis functions and conditions the solvent embedding through FiLM. "
             "A head predicts weights, means, and scales for a three-component Gaussian mixture. Training minimizes negative log likelihood (NLL); "
             "point predictions use the weighted mixture mean, not random samples. Adam uses learning rate 1e-4 and batch size 32.\n",
             "These ordering details describe the released implementation adopted locally. They should not be confused with the paper's higher-level description of GNN embeddings preceding attention.\n",
             "## Experiment results\n",
             "Lower RMSE and MAE are better; higher Spearman is better. The best epoch is the checkpoint selected by validation Spearman.\n",
             "| Experiment | Budget | Best epoch | Validation RMSE | Test RMSE | Test MAE | Test Spearman |\n"
             "|---|---|---:|---:|---:|---:|---:|\n"]
    for label, directory, budget, result in records:
        v, t = result["validation"], result["test"]
        parts.append(f"| {label} | {budget} | {result['best_epoch']} | {v['rmse']:.4f} | {t['rmse']:.4f} | {t['mae']:.4f} | {t['spearman_r']:.4f} |\n")
    parts += ["\n### Variation across seeds\n",
              "| Model | Seeds | Mean test RMSE | Sample standard deviation |\n|---|---|---:|---:|\n"]
    for label, directory in (("Original EnSol at 10 epochs", "ensol"), ("GDB-17 pretrained at 10 epochs", "ensol_pretrained")):
        values = [load(root, f"artifacts/{directory}/ensol_seed_{seed}_metrics.json")["test"]["rmse"] for seed in (42, 43, 44)]
        parts.append(f"| {label} | 42, 43, 44 | {np.mean(values):.4f} | {np.std(values, ddof=1):.4f} |\n")
    variation = ensemble["member_variation"]["rmse"]
    parts += [f"| Descriptor–EnSol at 30 epochs | 42, 43, 44, 45 | {variation['mean']:.4f} | {variation['sample_std']:.4f} |\n",
              "\n## What each modification tested\n",
              "### Self supervised pretraining\n",
              "We sampled two million molecules from the GDB-17 lead-like subset, excluded BigSolDB overlap, and used 1.98 million for training and 20,000 for validation. "
              "Five epochs of masked heavy-atom and bond reconstruction pretrained the solute embedding and atom-message modules; graph pooling and cross-attention remained randomly initialized for fine-tuning. "
              "The three-seed solubility comparison did not show a benefit. Explicit hydrogens and remaining correlated features offer reconstruction shortcuts, "
              "so high reconstruction accuracy does not demonstrate that solvation-relevant information was learned. This result does not rule out task-relevant transfer learning.\n",
              "### Message passing and attention order\n",
              "The first reordering experiment moved the original solute's first atom-message layer before attention and retained its second layer afterward; "
              "the solvent reused its single layer. It was not two complete independent encoders. "
              "The later sandwich architecture used independent full atom-message blocks before and after attention, with graph pooling only after the final block. "
              "An equal-depth control placed both blocks after attention. The two deeper variants have matched parameter counts. "
              "Ten-epoch validation results did not beat the original baseline. At 30 epochs the sandwich's test RMSE improved, "
              "but its selected validation performance remained weaker and the comparison used one seed.\n",
              "### Geometry inputs\n",
              "RDKit ETKDGv3 generated candidate conformers, with MMFF optimization where supported and a single conformer retained per molecule. "
              "The spatial-graph variants combined chemical bonds with intrafragment neighbors within 4.5 angstrom, adding 16 distance radial-basis values and a validity flag to edge features. "
              "A bond-only variant retained chemical connectivity and appended distance features. These were distance-augmented AttentiveFP models, not pretrained equivariant or angle-aware encoders.\n",
              "The geometry audit checked atom correspondence, preserved bonds and bond features, finite coordinates, fragment boundaries, and specified tetrahedral stereochemistry. "
              "The spatial graph had a median of approximately 6.94 times as many directed edges as the original graph. "
              "Fallback geometries did not explain all of the degradation. The experiments did not show improved validation performance, "
              "but they do not establish that geometry or conformer ensembles are unhelpful.\n",
              "The warm-start distance control copied the original checkpoint and initialized new distance weights to zero. "
              "Initial validation predictions matched the original exactly. Both zero-distance and real-distance arms trained for ten extra epochs, "
              "with the unchanged starting checkpoint retained as a candidate. Both selected that starting checkpoint, "
              "so their identical reported results do not mean the trained models remained identical.\n",
              "### Longer training and descriptor fusion\n",
              "The 30-epoch histories include the initial ten epochs; they are not 40-epoch runs. Online training NLL is available throughout, "
              "while fixed-model end-of-epoch training metrics were introduced at epoch ten. Missing early metrics were not fabricated. "
              "Training loss continued decreasing without sustained validation gains.\n",
              "The descriptor hybrid preserves the original graph path and appends separate 1,613→128→64 descriptor MLPs for solute and solvent. "
              "Their outputs join the 512-dimensional graph pair representation before the mixture head. "
              "Missing-value imputation and scaling use training rows only, separately by role. "
              "The hybrid has 4,058,121 parameters; changes to both inputs and head capacity mean this is not a capacity-controlled feature ablation.\n",
              f"At epoch 30, hybrid seed 42 had training RMSE {fullhistory[-1]['train_evaluation']['rmse']:.4f} and validation RMSE {fullhistory[-1]['validation']['rmse']:.4f}. "
              f"Its selected checkpoint's test NLL was {hybrid['test']['nll']:.2f}, versus original EnSol's {original['test']['nll']:.2f}. "
              "Point prediction improved while predictive distributions became much less well matched to held-out outcomes. "
              "Uncertainty calibration remains a separate problem.\n",
              "## Four model ensemble\n",
              "Seeds 42, 43, 44, and 45 use the same architecture, fixed split, optimizer, and 30-epoch budget. "
              "Each member uses its validation-selected checkpoint. Test predictions are joined by observation ID and averaged with equal weights; "
              "no weights or members are chosen using test performance.\n",
              "| Model | Test RMSE | Test MAE | Test Spearman | Test R2 |\n|---|---:|---:|---:|---:|\n",
              f"| Hybrid four-model ensemble | {e['rmse']:.4f} | {e['mae']:.4f} | {e['spearman_r']:.4f} | {e['r2']:.4f} |\n",
              f"| FASTSOLV four-model ensemble | {f['rmse']:.4f} | {f['mae']:.4f} | {f['spearman_r']:.4f} | {f['r2']:.4f} |\n",
              "\nThe reported ensemble variance includes average within-model variance and variation between model means. "
              "This does not demonstrate calibrated intervals. Ensemble NLL was not computed.\n",
              "## Training data scaling\n",
              "Nested samples contain 25%, 50%, and 100% of the 1,300 training solutes. All measurements for each selected solute remain together. "
              "Validation membership stays fixed, and all descriptor statistics are refitted on the selected training rows. "
              "Each run uses seed 42, 30 epochs, and validation-Spearman checkpoint selection; the completed full-data run is reused.\n",
              "| Training fraction | Solutes | Measurements | Selected epoch | Validation RMSE | Validation Spearman |\n|---|---:|---:|---:|---:|---:|\n"]
    for arm in arms:
        parts.append(f"| {arm['fraction']:.0%} | {arm['training_solutes']} | {arm['training_measurements']} | {arm['best_epoch']} | {arm['validation']['rmse']:.4f} | {arm['validation']['spearman_r']:.4f} |\n")
    first, middle, last = [a["validation"]["rmse"] for a in arms]
    if first > middle > last:
        interpretation = "Validation RMSE decreases at both increases in training-solute count. This supports limited chemical coverage as a contributor within the tested range."
    elif last < first:
        interpretation = "The full-data model has lower validation RMSE than the quarter-data model, but the curve is not monotonic. More chemical diversity may help, although subset composition and optimization variation remain plausible contributors."
    else:
        interpretation = "The full-data model does not improve validation RMSE over the quarter-data model in this diagnostic. This does not support a simple monotonic data-scaling explanation for the present model."
    parts += ["\n" + interpretation + " This is one random subset ordering and one seed. "
              "Equal epochs also mean fewer optimizer updates at smaller fractions, and temperature measurements per molecule are unequal. "
              "The curve therefore cannot prove that more data is the sole bottleneck, estimate an irreducible error floor, or quantify the benefit of a new external dataset.\n",
              "## Interpretation and next steps\n",
              "The strong training fit and substantially weaker validation fit identify generalization as the immediate issue. "
              "Descriptors and averaging help, while additional depth and the tested distance inputs have not consistently helped validation. "
              "The likelihood gap motivates checking regularization and distribution calibration separately from point-prediction accuracy. "
              "The data-scaling results should guide whether to prioritize new chemical coverage; any strong conclusion warrants more subset draws or seeds.\n",
              "Potential next experiments are task-relevant transfer from solvation-property datasets, frozen pretrained molecular encoders with small adapters, "
              "and targeted capacity or regularization changes. MACE-OFF, AIMNet2, UMA, LoQI-generated conformer ensembles, "
              "FNO field encoders, and physics-guided temperature heads have been discussed but were not implemented in these completed experiments. "
              "No result here establishes that an FNO or a more elaborate 3D model will improve solubility prediction.\n",
              "## Figures and reproducibility\n"]
    for title, path in (("Full 30 epoch training curves", "outputs/ensol_full_training_curves.png"),
                        ("Four model hybrid training curves", "outputs/ensol_hybrid_ensemble_learning_curves.png"),
                        ("Hybrid ensemble parity plot", "artifacts/ensol_hybrid_ensemble/parity.png"),
                        ("Training data scaling", "outputs/ensol_data_scaling.png")):
        parts.append(f"\n![{title}]({root / path})\n")
    parts += ["\nThe project folder contains the dataset, split manifest, descriptor table, preprocessing statistics, histories, checkpoints, and per-observation test predictions. "
              "Epoch checkpoints preserve optimizer and RNG states for resuming. Disk-full interruptions occurred during local training; the ensemble resumed from an intact epoch checkpoint. "
              "The earlier legacy checkpoints did not all store RNG state, so some old resumed runs are not exact uninterrupted-training replicas.\n",
              f"\n[Ensemble results]({root / 'artifacts/ensol_hybrid_ensemble/metrics.json'}) · "
              f"[Data scaling results]({root / 'artifacts/ensol_data_scaling/results.json'}) · "
              f"[Data scaling protocol]({root / 'artifacts/ensol_data_scaling/protocol.json'})\n",
              "\n### Individual experiment artifacts\n"]
    for label, directory, _, result in records:
        parts.append(f"\n- [{label}]({root / 'artifacts' / directory / 'ensol_seed_42_metrics.json'})")
    report = "\n".join(parts) + "\n"
    return re.sub(r"(?m)(^\|[^\n]*\n)\n(?=\|)", r"\1", report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.validate_only:
        # Exercise formatting and source loading without publishing incomplete results.
        scaling = {"arms": [{"fraction": f, "training_solutes": int(1300*f), "training_measurements": 1,
                             "best_epoch": 1, "validation": {"rmse": value, "spearman_r": .7}}
                            for f, value in ((.25, 1.), (.5, .9), (1., .84))]}
        report = build_report(root, scaling)
        assert "0.7895" in report and "25%" in report and "Warm start" in report
        print("Report source loading and rendering checks passed; no report published.")
        return
    report = build_report(root)
    path = root / "report/complete_experiment_report.md"
    temporary = path.with_suffix(".tmp.md")
    temporary.write_text(report)
    temporary.replace(path)
    assert path.read_text() == report
    print(path)


if __name__ == "__main__":
    main()
