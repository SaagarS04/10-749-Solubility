# Sequential solvation and aqueous pretraining pilot

Seed 42 only; checkpoints selected by validation Spearman. Solvation pretraining is reused, aqueous adaptation trains only the solute modules and a disposable scalar head, and all modules are subsequently fine-tuned on BigSolDB. The solvent encoder and cross-attention weights are retained from solvation at the start of fine-tuning. No new test evaluation.

| Method | Selected epoch | Validation RMSE | MAE | Spearman |
|---|---:|---:|---:|---:|
| No pretraining | 30 | 0.8392 | 0.5961 | 0.7797 |
| Aqueous only | 12 | 0.8300 | 0.5802 | 0.7814 |
| Solvation only | 9 | 0.8198 | 0.5746 | 0.7980 |
| Solvation then aqueous | 1 | 0.8255 | 0.5780 | 0.8042 |

This is an exploratory one-seed comparison with additional supervised training. It does not establish a consistent benefit. Auxiliary molecular overlap across the two pretraining tasks is allowed; the existing BigSolDB validation/test exclusions and aqueous train/validation split are retained.

![Learning curves](../figures/ensol_combined_transfer_learning_curves.png)
