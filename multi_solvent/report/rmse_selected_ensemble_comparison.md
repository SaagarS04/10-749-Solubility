# RMSE selected ensemble comparison

Three fixed seeds compare no pretraining, aqueous pretraining and solvation pretraining with the same descriptor hybrid. Each checkpoint minimizes validation RMSE over its original 30-epoch history. Missing weights were recovered by replaying the training prefix through that fixed epoch; matching retained checkpoints were reused. Every recovered prefix passed validation reproduction checks before any new test evaluation. No weights or members were selected from test results.

The benchmark test set has been inspected in earlier experiments. These are exploratory results on a reused benchmark, not a pristine final holdout. Auxiliary data and pretraining budgets differ.

| Method | Ensemble test RMSE | MAE | Spearman |
|---|---:|---:|---:|
| solvation | 0.7035 | 0.5300 | 0.8063 |
| baseline | 0.7827 | 0.6022 | 0.7586 |
| aqueous | 0.7828 | 0.5981 | 0.7616 |

## Members

| Method | Seed | Selected epoch | Validation RMSE | Test RMSE | Test MAE |
|---|---:|---:|---:|---:|---:|
| solvation | 42 | 8 | 0.8093 | 0.7675 | 0.5816 |
| solvation | 43 | 2 | 0.8019 | 0.7107 | 0.5192 |
| solvation | 44 | 20 | 0.8230 | 0.7323 | 0.5545 |
| baseline | 42 | 28 | 0.8366 | 0.8074 | 0.6246 |
| baseline | 43 | 2 | 0.8215 | 0.8343 | 0.6248 |
| baseline | 44 | 23 | 0.8321 | 0.8090 | 0.6177 |
| aqueous | 42 | 12 | 0.8300 | 0.8103 | 0.6221 |
| aqueous | 43 | 2 | 0.7960 | 0.8094 | 0.6068 |
| aqueous | 44 | 3 | 0.8259 | 0.7988 | 0.6099 |

![Recovery curves](../figures/ensol_rmse_recovery_learning_curves.png)

[Numerical results](../evidence/artifacts/ensol_rmse_recovery/ensemble_comparison.json)
