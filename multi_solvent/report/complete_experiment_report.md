# Solubility modeling experiments and results

Completed experiment summary as of November 23, 2026.

The four-model descriptor–EnSol ensemble achieved test RMSE **0.7895** and MAE **0.6080**, compared with FASTSOLV's four-model RMSE **0.7805** and MAE **0.6178**. Descriptors and ensembling improved point predictions; larger graph architectures and the tested geometry inputs did not consistently improve validation performance. The results show a substantial generalization gap, while the data-scaling experiment below tests whether increasing solute diversity helps.

## Dataset and evaluation

The prepared BigSolDB 2.2 dataset uses a fixed 80/10/10 split by solute: 98,294 training measurements from 1,300 solutes, 12,650 validation measurements from 162 solutes, and 11,305 test measurements from 162 solutes. Training contains 72 solvents. The target is log10 molar solubility. Models receive both solute and solvent identity and temperature. All reported comparisons use this split, not the external datasets or splits in the original papers.

EnSol checkpoints are selected by validation Spearman correlation. FASTSOLV uses validation RMSE and a different training budget and objective. Several earlier pilots repeatedly examined the same test set, so comparisons are exploratory rather than a pristine final assessment. Most architecture pilots use one seed. The data-scaling runs use validation only and do not introduce another test evaluation.

## Baseline architectures

FASTSOLV uses 1,613 calculated 2D descriptors for each molecule and temperature as input to a multilayer perceptron. Our baseline uses four random seeds and includes the implemented temperature-gradient training objective. The descriptors provide chemical information without learned graph message passing.

The adopted EnSol implementation parses SMILES into graphs with explicit hydrogen atoms, 12 features per atom, and six per bond. Separate linear layers embed atoms into 256 dimensions. Four-head bidirectional cross-attention acts on those atom embeddings, followed by AttentiveFP with two atom-message layers for the solute and one for the solvent, and respective graph-readout timesteps of two and one. Temperature is encoded with quantile-based radial basis functions and conditions the solvent embedding through FiLM. A head predicts weights, means, and scales for a three-component Gaussian mixture. Training minimizes negative log likelihood (NLL); point predictions use the weighted mixture mean, not random samples. Adam uses learning rate 1e-4 and batch size 32.

These ordering details describe the released implementation adopted locally. They should not be confused with the paper's higher-level description of GNN embeddings preceding attention.

## Experiment results

Lower RMSE and MAE are better; higher Spearman is better. The best epoch is the checkpoint selected by validation Spearman.

| Experiment | Budget | Best epoch | Validation RMSE | Test RMSE | Test MAE | Test Spearman |
|---|---|---:|---:|---:|---:|---:|
| Original EnSol | 10 epochs, seed 42 | 8 | 0.8447 | 0.8374 | 0.6429 | 0.7311 |
| GDB-17 pretrained EnSol | 10 epochs, seed 42 | 6 | 0.8915 | 0.8790 | 0.6883 | 0.7137 |
| Existing layers moved around attention | 10 epochs, seed 42 | 7 | 0.8690 | 0.8562 | 0.6561 | 0.7096 |
| Spatial geometry after attention | 10 epochs, seed 42 | 3 | 0.8953 | 0.9006 | 0.6876 | 0.6603 |
| Spatial geometry before attention | 10 epochs, seed 42 | 3 | 0.8894 | 0.8780 | 0.6680 | 0.6685 |
| Bond distances only | 10 epochs, seed 42 | 3 | 0.8902 | 0.8680 | 0.6595 | 0.7091 |
| Warm start with zero distance inputs | 10 extra epochs; starting checkpoint retained | 0 | 0.8447 | 0.8374 | 0.6429 | 0.7311 |
| Warm start with real distance inputs | 10 extra epochs; starting checkpoint retained | 0 | 0.8447 | 0.8374 | 0.6429 | 0.7311 |
| Full GNN before and after attention | 10 epochs, seed 42 | 6 | 0.8794 | 0.8658 | 0.6611 | 0.7177 |
| Equal depth after attention | 10 epochs, seed 42 | 10 | 0.8935 | 0.8922 | 0.6818 | 0.7136 |
| Original EnSol extended | 30 total epochs, seed 42 | 8 | 0.8447 | 0.8374 | 0.6429 | 0.7311 |
| Full GNN around attention extended | 30 total epochs, seed 42 | 19 | 0.8639 | 0.8114 | 0.6284 | 0.7434 |
| Equal depth after attention extended | 30 total epochs, seed 42 | 10 | 0.8935 | 0.8922 | 0.6818 | 0.7136 |
| Descriptors plus EnSol | 30 epochs, seed 42 | 30 | 0.8392 | 0.8112 | 0.6333 | 0.7512 |


### Variation across seeds

| Model | Seeds | Mean test RMSE | Sample standard deviation |
|---|---|---:|---:|
| Original EnSol at 10 epochs | 42, 43, 44 | 0.8827 | 0.0422 |
| GDB-17 pretrained at 10 epochs | 42, 43, 44 | 0.8944 | 0.0184 |
| Descriptor–EnSol at 30 epochs | 42, 43, 44, 45 | 0.8222 | 0.0146 |


## What each modification tested

### Self supervised pretraining

We sampled two million molecules from the GDB-17 lead-like subset, excluded BigSolDB overlap, and used 1.98 million for training and 20,000 for validation. Five epochs of masked heavy-atom and bond reconstruction pretrained the solute embedding and atom-message modules; graph pooling and cross-attention remained randomly initialized for fine-tuning. The three-seed solubility comparison did not show a benefit. Explicit hydrogens and remaining correlated features offer reconstruction shortcuts, so high reconstruction accuracy does not demonstrate that solvation-relevant information was learned. This result does not rule out task-relevant transfer learning.

### Message passing and attention order

The first reordering experiment moved the original solute's first atom-message layer before attention and retained its second layer afterward; the solvent reused its single layer. It was not two complete independent encoders. The later sandwich architecture used independent full atom-message blocks before and after attention, with graph pooling only after the final block. An equal-depth control placed both blocks after attention. The two deeper variants have matched parameter counts. Ten-epoch validation results did not beat the original baseline. At 30 epochs the sandwich's test RMSE improved, but its selected validation performance remained weaker and the comparison used one seed.

### Geometry inputs

RDKit ETKDGv3 generated candidate conformers, with MMFF optimization where supported and a single conformer retained per molecule. The spatial-graph variants combined chemical bonds with intrafragment neighbors within 4.5 angstrom, adding 16 distance radial-basis values and a validity flag to edge features. A bond-only variant retained chemical connectivity and appended distance features. These were distance-augmented AttentiveFP models, not pretrained equivariant or angle-aware encoders.

The geometry audit checked atom correspondence, preserved bonds and bond features, finite coordinates, fragment boundaries, and specified tetrahedral stereochemistry. The spatial graph had a median of approximately 6.94 times as many directed edges as the original graph. Fallback geometries did not explain all of the degradation. The experiments did not show improved validation performance, but they do not establish that geometry or conformer ensembles are unhelpful.

The warm-start distance control copied the original checkpoint and initialized new distance weights to zero. Initial validation predictions matched the original exactly. Both zero-distance and real-distance arms trained for ten extra epochs, with the unchanged starting checkpoint retained as a candidate. Both selected that starting checkpoint, so their identical reported results do not mean the trained models remained identical.

### Longer training and descriptor fusion

The 30-epoch histories include the initial ten epochs; they are not 40-epoch runs. Online training NLL is available throughout, while fixed-model end-of-epoch training metrics were introduced at epoch ten. Missing early metrics were not fabricated. Training loss continued decreasing without sustained validation gains.

The descriptor hybrid preserves the original graph path and appends separate 1,613→128→64 descriptor MLPs for solute and solvent. Their outputs join the 512-dimensional graph pair representation before the mixture head. Missing-value imputation and scaling use training rows only, separately by role. The hybrid has 4,058,121 parameters; changes to both inputs and head capacity mean this is not a capacity-controlled feature ablation.

At epoch 30, hybrid seed 42 had training RMSE 0.1758 and validation RMSE 0.8392. Its selected checkpoint's test NLL was 23.08, versus original EnSol's 3.58. Point prediction improved while predictive distributions became much less well matched to held-out outcomes. Uncertainty calibration remains a separate problem.

## Four model ensemble

Seeds 42, 43, 44, and 45 use the same architecture, fixed split, optimizer, and 30-epoch budget. Each member uses its validation-selected checkpoint. Test predictions are joined by observation ID and averaged with equal weights; no weights or members are chosen using test performance.

| Model | Test RMSE | Test MAE | Test Spearman | Test R2 |
|---|---:|---:|---:|---:|
| Hybrid four-model ensemble | 0.7895 | 0.6080 | 0.7589 | 0.5629 |
| FASTSOLV four-model ensemble | 0.7805 | 0.6178 | 0.7637 | 0.5728 |


The reported ensemble variance includes average within-model variance and variation between model means. This does not demonstrate calibrated intervals. Ensemble NLL was not computed.

## Training data scaling

Nested samples contain 25%, 50%, and 100% of the 1,300 training solutes. All measurements for each selected solute remain together. Validation membership stays fixed, and all descriptor statistics are refitted on the selected training rows. Each run uses seed 42, 30 epochs, and validation-Spearman checkpoint selection; the completed full-data run is reused.

| Training fraction | Solutes | Measurements | Selected epoch | Validation RMSE | Validation Spearman |
|---|---:|---:|---:|---:|---:|
| 25% | 325 | 26627 | 3 | 0.9628 | 0.6805 |
| 50% | 650 | 51203 | 5 | 0.8948 | 0.7291 |
| 100% | 1300 | 98294 | 30 | 0.8392 | 0.7797 |


Validation RMSE decreases at both increases in training-solute count. This supports limited chemical coverage as a contributor within the tested range. This is one random subset ordering and one seed. Equal epochs also mean fewer optimizer updates at smaller fractions, and temperature measurements per molecule are unequal. The curve therefore cannot prove that more data is the sole bottleneck, estimate an irreducible error floor, or quantify the benefit of a new external dataset.

## Interpretation and next steps

The strong training fit and substantially weaker validation fit identify generalization as the immediate issue. Descriptors and averaging help, while additional depth and the tested distance inputs have not consistently helped validation. The likelihood gap motivates checking regularization and distribution calibration separately from point-prediction accuracy. The data-scaling results should guide whether to prioritize new chemical coverage; any strong conclusion warrants more subset draws or seeds.

Potential next experiments are task-relevant transfer from solvation-property datasets, frozen pretrained molecular encoders with small adapters, and targeted capacity or regularization changes. MACE-OFF, AIMNet2, UMA, LoQI-generated conformer ensembles, FNO field encoders, and physics-guided temperature heads have been discussed but were not implemented in these completed experiments. No result here establishes that an FNO or a more elaborate 3D model will improve solubility prediction.

## Figures and reproducibility


![Full 30 epoch training curves](../figures/ensol_full_training_curves.png)


![Four model hybrid training curves](../figures/ensol_hybrid_ensemble_learning_curves.png)


![Hybrid ensemble parity plot](../evidence/artifacts/ensol_hybrid_ensemble/parity.png)


![Training data scaling](../figures/ensol_data_scaling.png)


The project folder contains the dataset, split manifest, descriptor table, preprocessing statistics, histories, checkpoints, and per-observation test predictions. Epoch checkpoints preserve optimizer and RNG states for resuming. Disk-full interruptions occurred during local training; the ensemble resumed from an intact epoch checkpoint. The earlier legacy checkpoints did not all store RNG state, so some old resumed runs are not exact uninterrupted-training replicas.


[Ensemble results](../evidence/artifacts/ensol_hybrid_ensemble/metrics.json) · [Data scaling results](../evidence/artifacts/ensol_data_scaling/results.json) · [Data scaling protocol](../evidence/artifacts/ensol_data_scaling/protocol.json)


### Individual experiment artifacts


- [Original EnSol](../evidence/artifacts/ensol/ensol_seed_42_metrics.json)

- [GDB-17 pretrained EnSol](../evidence/artifacts/ensol_pretrained/ensol_seed_42_metrics.json)

- [Existing layers moved around attention](../evidence/artifacts/ensol_contextual/ensol_seed_42_metrics.json)

- [Spatial geometry after attention](../evidence/artifacts/ensol_geometry/early/ensol_seed_42_metrics.json)

- [Spatial geometry before attention](../evidence/artifacts/ensol_geometry/late/ensol_seed_42_metrics.json)

- [Bond distances only](../evidence/artifacts/ensol_geometry/bond_only/ensol_seed_42_metrics.json)

- [Warm start with zero distance inputs](../evidence/artifacts/ensol_distance_control/zero/ensol_seed_42_metrics.json)

- [Warm start with real distance inputs](../evidence/artifacts/ensol_distance_control/real/ensol_seed_42_metrics.json)

- [Full GNN before and after attention](../evidence/artifacts/ensol_stacked/sandwich/ensol_seed_42_metrics.json)

- [Equal depth after attention](../evidence/artifacts/ensol_stacked/early/ensol_seed_42_metrics.json)

- [Original EnSol extended](../evidence/artifacts/ensol_long/original/ensol_seed_42_metrics.json)

- [Full GNN around attention extended](../evidence/artifacts/ensol_long/sandwich/ensol_seed_42_metrics.json)

- [Equal depth after attention extended](../evidence/artifacts/ensol_long/early/ensol_seed_42_metrics.json)

- [Descriptors plus EnSol](../evidence/artifacts/ensol_hybrid/ensol_seed_42_metrics.json)
