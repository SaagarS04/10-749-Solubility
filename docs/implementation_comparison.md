# Implementation review and connection to the presentation

Reviewed against repository base `55418decfe02a4f8c722931947e97b5ab8b4d0ae` and the supplied final-presentation PDF. This is a code/results audit, not a rerun of the GPU experiments.

## What the original project does

The target is aqueous logS around room temperature, using a 9,084-molecule neutral organic cohort assembled from AqSolDB and BigSolDB. It asks whether pretrained sequence representations transfer better than molecular baselines, particularly when solubility labels are scarce. The pipeline is data/cohort → fixed splits → representation extraction → probes/LoRA → saved held-out predictions → aggregation/figures/report.

1. **Reference methods.** The project reconstructs group-contribution and simple descriptor baselines, then compares learned GINE/Chemprop graph models. These are supervised molecular regressors.
2. **Frozen pretrained representations.** A SMILES string goes through Qwen or MolFormer. Hidden token representations are pooled over molecule tokens, then a ridge regressor or small MLP predicts logS. The encoder is fixed. Layer and ridge strength are selected on validation data rather than test performance. The selected layers in `results/best_layers.json` include Qwen-4B layer 12 and MolFormer layer 6. Random-weight MolFormer is a useful control.
3. **LoRA fine-tuning.** Rather than updating every pretrained weight, small low-rank adapters are placed in attention projections. A regression head and adapters learn from labeled aqueous examples. See `src/solu/lora/model.py`, `train_lora.py` and `configs/lora.yaml`: AdamW, separate adapter/head learning rates, warmup/cosine schedule and early stopping.
4. **Physics-guided adaptation.** MolFormer is adapted to logP and melting point, with a third logS head constrained by the empirical General Solubility Equation. Bradley supplies measured melting points; a GDB-17 variant uses calculated properties. The adapted encoder is then probed or fine-tuned for measured solubility. This is an empirical consistency constraint, not a molecular simulation or a governing PDE.
5. **Ablations and data efficiency.** Random/scaffold/size splits, labeled-data curves, random encoders, GDB versus Bradley and logP-only adaptation test whether gains really require pretrained or physics-specific information. Saved predictions are in `results/preds`; `src/solu/analysis/aggregate.py` and `report/fill_numbers.py` generate reported numbers.

## What the slides' numbers mean

The presentation summarizes random/scaffold MAE respectively: GINE about 0.64/0.78, Chemprop 0.65/0.81, frozen Qwen 0.75/0.90, Qwen LoRA 0.68/0.84, frozen MolFormer 0.80/1.00 and physics-adapted MolFormer then LoRA 0.71/0.80. Strong graph baselines remain competitive. The low-label advantage is more promising than a claim of overall state-of-the-art superiority.

For the physics representation ablation, scaffold MAE is about 1.004 plain MolFormer, 0.874 logP-only, 0.891 GDB-GSE and 0.839 Bradley-GSE. Much of the adaptation benefit is therefore obtainable from the inexpensive logP task. Bradley and GDB variants also differ in available molecular structures and melting-point quality, so this is not a controlled proof that the GSE penalty itself causes all the gain. See `PROGRESS.md` for the hypothesis reassessment.

## Two important implementation details

**Loss equation:** `src/solu/lora/physics_pretrain.py::batch_loss` uses scaled squared property errors and an **absolute**, not squared, GSE residual:

```text
L = λP mean[((logP_hat-logP)/2)^2]
  + λM mean_over_available_MP[((Tm_hat-Tm)/100)^2]
  + λG mean[abs(logS_hat - (0.5 - 0.01*(Tm_hat-25) - logP_hat))].
```

The MP mask restricts only the supervised MP term. The supplied presentation's squared residual is not the implemented loss; the equation should be corrected when presenting the code's actual experiment.

**Structure exposure:** the Bradley variant has `collocate_cohort: true` in `configs/physics.yaml`. It includes target-cohort molecular structures with computed Crippen logP during auxiliary adaptation, without their measured solubility labels. That is transductive structure/property exposure, not leakage of measured logS. Describe it explicitly; do not call it a strictly unseen-molecule auxiliary pretraining protocol. The GDB variants do not collocate the cohort.

## How the multi-solvent experiments connect

Both projects test transfer under scarce solubility labels. The root project learns **single-molecule sequence representations for water**; `multi_solvent/` learns **solute–solvent graph interactions plus descriptors and temperature**. The root physics stage predicts molecular logP/melting point with an empirical solubility constraint. Our successful auxiliary stage predicts calculated **solute–solvent solvation free energy**, then transfers pair representations into BigSolDB solubility training.

Our three-seed hybrid ensembles reduce internal RMSE from 0.782744 to 0.703545 after solvation pretraining and external Leeds RMSE from 0.948735 to 0.892831. Aqueous pretraining was approximately tied with the unpretrained hybrid in internal RMSE. These metrics cannot be ranked against the root's table: ours are multi-solvent RMSE on a different solute split; the root's are aqueous MAE on random/scaffold splits with different data and exposure rules. A shared takeaway is that useful auxiliary property tasks matter; neither project establishes that larger pretrained models automatically outperform simpler chemical baselines.

## Reproducibility issue found during checkout

The original `.gitignore` pattern `latents/` also ignores source directory `src/solu/latents/`. That source package is missing from the shared base commit although extraction targets, pooling tests, probes and LoRA code refer to it. Integration narrows the ignore rule to `/latents/` so the original author can add those missing source files. It does not reconstruct or invent the missing extraction implementation. Full extraction/LoRA reproduction remains blocked until those files and appropriate GPU dependencies are available.

The integration preserves the aqueous code and saved outputs, adds the multi-solvent component separately, and includes prediction-based verification without rerunning costly experiments. See `multi_solvent/README.md` for environments, evidence, selection caveats and the explicitly stopped second split.
