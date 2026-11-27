# Solvation transfer replication results

Three paired seeds compare no pretraining, aqueous pretraining and CombiSolv-QM pretraining. The data splits, downstream architecture, Adam settings, batch size and 30-epoch fine-tuning budget are fixed. Checkpoints are selected by validation Spearman. The auxiliary datasets, tasks and compute budgets differ.

| Seed | No pretraining RMSE | Aqueous RMSE | Solvation RMSE | Change versus aqueous |
|---|---:|---:|---:|---:|
| 42 | 0.8392 | 0.8300 | 0.8198 | -0.0103 |
| 43 | 0.8220 | 0.7960 | 0.8053 | +0.0093 |
| 44 | 0.8372 | 0.8342 | 0.8230 | -0.0112 |

Mean paired validation RMSE change versus aqueous pretraining: -0.0041, with sample standard deviation 0.0116.

The predeclared test-evaluation rule requires lower solvation-pretrained validation RMSE in all three seeds and lower mean MAE relative to aqueous pretraining. The rule did not pass; no new test evaluation was performed.

This is a three-seed comparison on one fixed split, not a significance test or proof of improvement across datasets.

![Paired learning curves](../figures/ensol_solvation_replication_learning_curves.png)

[Validation details](../evidence/artifacts/ensol_solvation_replication/validation_comparison.json)
