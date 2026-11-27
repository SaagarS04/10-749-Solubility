# External solubility validation

On Leeds, solvation pretraining changed RMSE from 0.9487 to 0.8928 and MAE from 0.7547 to 0.6851. The external collection supports an improvement for this frozen comparison, but does not establish universal improvement across solvents or training splits.

Frozen three-seed ensembles were evaluated on 670 measurements from 511 previously unseen parent solutes. All solutes were screened against every BigSolDB split, aqueous auxiliary training and validation, and solvation auxiliary training and validation in both molecular roles. The same filtering applies to both models. No training, checkpoint changes, ensemble weighting or tuning used these outcomes.

Leeds supplies 629 measurements on 509 solutes across acetone, benzene and ethanol. The additional SolProp measurements cover only two solutes and are secondary checks. Leeds Celsius temperatures were converted using the FASTSOLV authors' loader. Rows with unknown temperature, unsupported chemistry, overlap or ambiguous duplicate conditions were excluded before prediction.

| Scope | Rows | Parent solutes | Baseline RMSE | Solvation RMSE | Baseline MAE | Solvation MAE |
|---|---:|---:|---:|---:|---:|---:|
| All eligible external data | 670 | 511 | 0.9258 | 0.8779 | 0.7261 | 0.6758 |
| Leeds only | 629 | 509 | 0.9487 | 0.8928 | 0.7547 | 0.6851 |
| SolProp_CombiSolu-Exp | 36 | 1 | 0.2082 | 0.4627 | 0.1694 | 0.4392 |
| SolProp_CombiSolu-Exp-HighT | 5 | 1 | 1.1436 | 1.2017 | 1.1433 | 1.2011 |
| Leeds_acetone | 149 | 148 | 0.8041 | 0.7207 | 0.6239 | 0.5481 |
| Leeds_benzene | 179 | 169 | 0.9711 | 0.8876 | 0.7602 | 0.6779 |
| Leeds_ethanol | 301 | 300 | 1.0000 | 0.9696 | 0.8161 | 0.7573 |

## Solute weighting and paired uncertainty

| Scope | Baseline solute balanced RMSE | Solvation solute balanced RMSE | RMSE change | Parent bootstrap 95% interval |
|---|---:|---:|---:|---|
| All eligible external data | 0.9735 | 0.9264 | -0.0479 | [-0.0843, -0.0126] |
| Leeds only | 0.9741 | 0.9264 | -0.0559 | [-0.0902, -0.0239] |

Negative paired RMSE change favors solvation pretraining. Parent-cluster bootstrap intervals use 2,000 resamples and condition on these fixed models and this collection; they do not include training or source-study uncertainty. Solute-balanced RMSE averages each parent solute’s mean squared error equally before taking the square root.

## Compatibility and limitations

The original descriptor cache is retained. New descriptors use FASTPROP 1.2.2 and the original RDKit 2026.9.1 in an isolated runtime; 20 reference molecules must reproduce the original finite-value pattern and descriptor values. Training-only descriptor statistics are reconstructed and checked against each frozen scaler. Each model also reproduces 64 previously saved benchmark predictions before external inference. External rows never enter scaler fitting or model optimization.

Parent matching is conservative, not a complete proof of chemical equivalence. Removing stereochemistry, salts and tautomer alternatives is for overlap detection only; labels remain attached to their exact measured structures. Solubility measurements can differ in pH, solid form and experimental protocol. Reaxys-derived Leeds labels lack detailed row-level source metadata for all these conditions. This is an external collection check, not proof of universal generalization or new experimental validation.

GDB-17 pretraining is not an ancestor of either frozen ensemble. It is therefore not an exclusion set for this comparison. Previously inspected SolProp labels are not a pristine blind test; Leeds was newly obtained for this evaluation. No comparison with published FASTSOLV numbers is directly matched to this stricter subset.

## Data audit

| Source | Raw rows | Unseen compatible rows | Eligible rows before deduplication |
|---|---:|---:|---:|
| AqSolDB | 9982 | 38 | 0 |
| AqSolDBc_mirror | 8047 | 48 | 0 |
| Leeds_acetone | 452 | 186 | 149 |
| Leeds_benzene | 464 | 204 | 179 |
| Leeds_ethanol | 695 | 312 | 301 |
| Leeds_water | 900 | 19 | 0 |
| SolProp_AqueousSolu | 11804 | 7 | 0 |
| SolProp_CombiSolu-Exp | 4953 | 112 | 36 |
| SolProp_CombiSolu-Exp-HighT | 1306 | 5 | 5 |

## Sources

- [Leeds author data release](https://github.com/BNNLab/Solubility_data/tree/26f076ab68958707493db26a1b866342cbe89be2)
- [FASTSOLV author data loader](https://github.com/JacksonBurns/fastsolv/blob/821cdda8ba5398ecb7a75104baac33195de1b413/paper/data/boobier.py)
- [SolProp primary data](https://zenodo.org/records/5970538)

[Frozen filtering protocol](../evidence/data/external_validation/protocol.json) · [Numerical results](../evidence/artifacts/ensol_external_validation/metrics.json)

![External evaluation](../figures/ensol_external_validation.png)
