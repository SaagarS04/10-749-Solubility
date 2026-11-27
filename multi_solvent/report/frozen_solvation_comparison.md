# Frozen solvation encoder comparison

This seed-42 control compares full fine-tuning with freezing the same solvation-pretrained paired graph modules. Both use the same downstream initialization, data split, loss, optimizer settings and 30-epoch budget. Checkpoints are selected by validation Spearman. No new test evaluation was performed.

| Method | Trainable parameters | Selected epoch | Validation RMSE | Validation MAE | Validation Spearman |
|---|---:|---:|---:|---:|---:|
| Full fine-tuning | 4,058,121 | 9 | 0.8198 | 0.5746 | 0.7980 |
| Frozen paired encoder | 822,537 | 5 | 0.8346 | 0.5768 | 0.7847 |

Paired graph weights were verified unchanged after training. Cached predictions were numerically checked against direct graph evaluation. This is one seed on one split; a difference is not by itself evidence of a general gain.

![Learning curves](../figures/ensol_frozen_solvation_learning_curves.png)

[Full results](../evidence/artifacts/ensol_frozen_solvation/comparison.json)
