# Multi-solvent solubility and transfer learning (Michael)

This component preserves the FastSolv/EnSol experiments alongside the existing aqueous representation-learning project. Run commands **from this directory**; it has separate packages and dependencies and does not replace the root pipeline.

Start with the [reproduction guide](REPRODUCING.md) for dataset setup, training commands, and a map from the paper's results to the saved predictions and figure data.

## What is included

- `baseline/`: FASTSOLV-style descriptor model, preparation, training and external-data audits.
- `ensol/`: local EnSol implementation, descriptor hybrid, geometry and attention-order ablations, training/evaluation and experiment runners.
- `pretraining/`: GDB-17 masked-feature, aqueous and solvation transfer preparation/training.
- `tests/`: small fixture-based checks of model behavior, splits, transfer, metrics and checkpoint selection.
- `report/`: 16 historical reports. Read `complete_experiment_report.md`, then `rmse_selection_reassessment.md`, `rmse_selected_ensemble_comparison.md` and `external_solubility_validation.md`; later reports qualify earlier conclusions.
- `figures/`: archived figures, not live updating plots.
- `evidence/`: configurations, histories, audits, provenance, split membership and compact prediction CSVs. `integration_manifest.json` records original/exported SHA-256 digests. Absolute workstation paths in JSON/report links were made relative during export.

## Completed comparison

The fixed BigSolDB 2.2 benchmark contains 122,249 rows, 1,624 solutes and 72 solvents; train/validation/test have 98,294/12,650/11,305 rows, with disjoint exact canonical solutes. This differs from the root project's aqueous near-room-temperature cohort and scaffold evaluation.

All three arms below use the descriptor-hybrid architecture and seeds 42/43/44. Each checkpoint was recovered at its lowest validation RMSE within its original 30 epochs; ensembles average the three predictions.

| Initialization | Test RMSE | Test MAE |
|---|---:|---:|
| No auxiliary pretraining | 0.782744 | 0.602246 |
| Aqueous auxiliary pretraining | 0.782760 | 0.598121 |
| Calculated solvation-free-energy pretraining | **0.703545** | **0.530002** |

Errors are in log10 molar-solubility units. This is an exploratory, repeatedly inspected benchmark, not an untouched final holdout. Validation-RMSE selection was a retrospective uniform reassessment. These are our local hybrid results, not published EnSol numbers or an exact paper reproduction.

A separately audited external Leeds subset (629 rows, 509 new parent solutes) gives RMSE 0.948735 without auxiliary pretraining versus 0.892831 with solvation pretraining. SolProp contributes only 41 eligible rows from two parents and does not show the same improvement. External predictions were frozen; parent-overlap exclusions cover BigSolDB and both auxiliary stages. See the external report for conditions, conversion and uncertainty limitations.

Other trials include GDB-17 masked pretraining, 3D descriptors/distances, deeper pre/post-attention GNNs, scalar versus mixture heads, data-size curves, optimizer changes and frozen/adapted transfer. Not every trial was replicated across seeds. The optional second solute split was stopped by user request; its partial records are not completed results. No training starts automatically on checkout.

## Verify saved results without retraining

Use Python 3.11 in a dedicated environment:

```sh
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python verify_results.py
.venv/bin/python -m pytest tests/ -q
```

The verifier checks exported file hashes and recomputes ensemble metrics directly from the committed predictions. It does not need raw datasets or model weights.

## Training and data

Large raw datasets, GDB molecules, virtual environments, checkpoints and downloaded model dependencies remain on Michael's original machine and are deliberately excluded from Git. Archived evidence alone cannot resume training or regenerate predictions. Runner scripts retain original relative paths; they expect data/checkpoints under this directory when run here. Consult each runner and its archived configuration before starting a costly experiment.

Start preparation with `python -m baseline.prepare --skip-descriptors` after obtaining the licensed/source BigSolDB CSV at `data/raw/BigSolDBv2.2.csv`; inspect `--help` on preparation/training modules. Source URLs, hashes, exclusions and record counts are retained in `evidence/data/` manifests and audit reports. No claim is made that the root GPU environment can run this component unchanged.

**Descriptor compatibility matters:** graph training used RDKit 2025.3.6, but the existing 1,613-dimensional descriptors were generated in a separate fastprop 1.2.2 / mordredcommunity 2.0.7 / RDKit 2026.9.1 runtime. External descriptors were regenerated in that same runtime and compatibility checked. Recomputing with a different RDKit version silently changes inputs; keep the descriptor environment separate. `requirements-fastsolv-original.txt` is the historical FASTSOLV environment snapshot, not a replacement for the graph requirements above.

For how this connects to the presentation and the teammate's code, see [implementation comparison](../docs/implementation_comparison.md).
