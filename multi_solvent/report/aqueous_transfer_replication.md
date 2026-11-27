# Aqueous transfer replication results

Three paired initialization seeds compare supervised aqueous pretraining with the same descriptor EnSol model trained without it. The BigSolDB split and 30-epoch fine-tuning budget remain fixed; each checkpoint is selected by validation Spearman.

| Seed | Baseline validation RMSE | Transfer validation RMSE | Paired RMSE change | Baseline MAE | Transfer MAE |
|---|---:|---:|---:|---:|---:|
| 42 | 0.8392 | 0.8300 | -0.0092 | 0.5961 | 0.5802 |
| 43 | 0.8220 | 0.7960 | -0.0260 | 0.5868 | 0.5749 |
| 44 | 0.8372 | 0.8342 | -0.0030 | 0.5895 | 0.5910 |

Mean paired validation RMSE change: -0.0127; sample standard deviation of paired changes: 0.0119.

The predeclared test-evaluation rule requires lower validation RMSE for every seed and lower MAE on average. The rule passed. This is a small seed replication on one split, not a significance test or proof of general improvement.

## Test ensemble comparison

Both ensembles use the same three seeds with equal weights; no members or weights are chosen by test results.

| Ensemble | Test RMSE | Test MAE | Test Spearman |
|---|---:|---:|---:|
| baseline | 0.7943 | 0.6115 | 0.7584 |
| aqueous_transfer | 0.7789 | 0.5926 | 0.7638 |

![Paired learning curves](../figures/ensol_aqueous_replication_learning_curves.png)

[Full validation results](../evidence/artifacts/ensol_aqueous_replication/validation_comparison.json)
