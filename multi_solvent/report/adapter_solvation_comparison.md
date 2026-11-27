# Residual adapter comparison

This seed-42 control adds zero-initialized residual adapters to the pooled representations of the frozen paired encoder. It compares against the frozen control and full fine-tuning from the same solvation-pretrained checkpoint. Downstream initialization, loss, optimizer settings, data split and 30-epoch budget remain matched. Checkpoints are selected by validation Spearman. No new test evaluation was performed.

| Method | Trainable parameters | Selected epoch | Validation RMSE | Validation MAE | Validation Spearman |
|---|---:|---:|---:|---:|---:|
| Full fine-tuning | 4,058,121 | 9 | 0.8198 | 0.5746 | 0.7980 |
| Frozen control | 822,537 | 5 | 0.8346 | 0.5768 | 0.7847 |
| Residual adapters | 855,881 | 9 | 0.8397 | 0.5794 | 0.7850 |

Paired graph weights were verified unchanged after training. Cached predictions were numerically checked against direct graph evaluation. This is one seed on one split; a difference is not by itself evidence of a general gain.

![Learning curves](../figures/ensol_adapter_solvation_learning_curves.png)

[Full results](../evidence/artifacts/ensol_adapter_solvation/comparison.json)

The adapters act on the pooled solute and solvent vectors, not inside message-passing layers. Each uses 256 to 32 to 256 dimensions with a residual connection and a zero-initialized output. Both adapters add 33,344 parameters; the original downstream heads also train.
