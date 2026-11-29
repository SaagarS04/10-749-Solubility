# Multi-solvent report evidence

This snapshot supplements the archived `multi_solvent/evidence/` directory. Run `python report/make_multi_solvent_figures.py` from the repository root with NumPy, pandas and Matplotlib installed. The command renders the eight appendix figures and the main-text MolFormer figure without training or network access. The latter also reads the aqueous probe's `results/h1_layers.csv`.

| File | Origin and scope |
|---|---|
| `internal_predictions.csv.gz` | One-to-one join on BigSolDB v2.2 test row ID. The FastSolv prediction export and the three RMSE-selected EnSol ensemble exports agree on 11,305 measured labels. |
| `fastsolv_scaling.csv` | Saved four-seed experiment-count outputs. The full-data ensemble is reused at 11,313 series. |
| `ensol_scaling.csv` | Minimum validation RMSE across 30 epochs in the existing one-seed nested training-solute experiment. |
| `external.csv` | Shared-row predictions from the expanded external evaluation, summarized under five solute exposure rules. The original strict rows use the previously frozen external subset. |
| `solprop_by_solvent.csv` | SolProp aqueous and nonaqueous RMSE on common evaluation rows, including the saved aqueous-pretraining control. |
| `matching_rules.json` | Attia-style first-pair vs all-pairs disagreement audit on BigSolDB v2.2, SolProp CombiSolu-Exp, and organic Leeds, with literal and canonical SMILES. |
| `repeat_coverage.json` | Within-BigSolDB repeats and model error coverage under exact and within-1-K temperature matching. |
| `joint_curves.csv` and `joint_finetuning.csv` | Completed ten-epoch seed-42 auxiliary histories and downstream validation comparison. Solvation auxiliary RMSE uses kcal/mol. BigSolDB metrics use log molar solubility. |
| `molformer.csv` | Local solvation-only control and the late-/early-fusion validation minima transcribed from the completed Colab notebook. Both fusion entries are seed 42 and validation-only. |
| `validation_curves.csv` | Seed-42 histories from the complete 30-epoch baseline, depth/attention-order, and descriptor-hybrid runs. Empty training RMSE fields mark epochs without fixed-checkpoint training inference. |
| `correlation.csv` | Pearson correlations from joined FastSolv and solvation-pretrained EnSol predictions on BigSolDB and the original strict external subsets. |
| `width_snapshot.json` | Completed arms of the capacity experiment at the draft snapshot. The full comparison was still running. |

Training weights and raw input datasets are not required to regenerate the figures. The figures for the aqueous study remain in the original root pipeline.
