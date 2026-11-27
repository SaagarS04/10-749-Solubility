# Architecture options for limited solubility data

The strongest architectural opportunity is to constrain what the limited experimental solubility labels must learn. Our results favor preserving useful representations and introducing structured corrections over adding more unconstrained graph layers. These options are proposals for future comparisons; no additional architecture experiment was launched alongside the solvation-transfer pilot.

## Evidence guiding the choices

The descriptor–EnSol hybrid has 4,058,121 trainable parameters. Its seed-42 training RMSE reached 0.1758 while validation RMSE remained 0.8392. Additional depth and longer optimization did not consistently improve validation. Task-relevant aqueous pretraining improved validation RMSE in all three paired seeds, and improved the matching three-model test ensemble from RMSE 0.7943 to 0.7789. This combination suggests testing ways to retain pretrained chemical knowledge while limiting task-specific flexibility. It does not prove that parameter count is the sole problem.

## First comparison after solvation pretraining

Compare full fine-tuning against freezing the pretrained paired graph modules. Both models should start from the same selected CombiSolv-QM checkpoint and retain the same downstream training and checkpoint-selection settings.

Freezing the two atom embeddings, two AttentiveFP encoders and two cross-attention directions leaves **822,537 trainable parameters**, versus **4,058,121** with full fine-tuning. The remaining trainable modules are temperature FiLM, the two descriptor MLPs and the solubility prediction head. This calculation comes from the current implementation, not a paper's parameter count.

If freezing is too restrictive, add small residual adapters to the pooled solute and solvent representations. For example, each adapter can use a 256 to 32 to 256 bottleneck and initialize its output projection to zero. The network then initially reproduces the frozen encoder's output, while small trainable modules adapt it toward solubility. This should be a separate comparison after the frozen-backbone control, rather than changing multiple modules at once.

Parameter-efficient molecular GNN adaptation has been studied by [Pin-Tuning](https://arxiv.org/abs/2411.01158) and [PACIA](https://arxiv.org/abs/2310.00614). Their few-shot molecular-property settings are different from our continuous solute–solvent regression problem. The useful transferable idea is restricting adaptation capacity; their reported improvements do not establish that adapters will improve our solubility model.

This is the cheapest next architecture-related test because it reuses a compatible pretrained checkpoint. Frozen paired representations before temperature modulation could also be cached per solute–solvent pair, reducing repeated computation across temperature measurements. Adapters placed after these frozen representations remain compatible with such caching.

## Aqueous reference plus learned solvent correction

A more structural change would predict a solute-specific aqueous reference and a separate solvent-and-temperature correction:

\[
\widehat{\log S}(s,v,T)=a(s)+h(s,v,T)-h(s,\mathrm{water},T_{\mathrm{ref}}).
\]

The subtraction makes the correction zero for water at the reference temperature by construction. The aqueous branch can use the additional aqueous labels; the paired branch uses general-solvent data. The reference branch learns chemistry shared across solvents rather than requiring each solvent–solute combination to relearn the full target. The correction branch could reuse the current paired graph modules and temperature conditioning.

The reference is empirical aqueous solubility, including solid-state and hydration effects. It is not a separately identified crystal energy. This equation is a modeling constraint, not an exact thermodynamic identity for all records. Missing pH, incomplete temperature metadata, solid-form differences and nonideal solutions limit how strictly the datasets can be combined. Source-level offsets or a separate noisy auxiliary head may be needed before enforcing a reference relation.

[Vermeire, Chung and Green](https://pubmed.ncbi.nlm.nih.gov/35687887/) demonstrated a broader thermodynamic approach combining aqueous solubility and solvation-related predictions. That supports studying decomposition, but our proposed learned reference-and-correction model would not reproduce their physical calculation or reported results.

## Learn a correction to the descriptor baseline

Another proposal is to retain a strong descriptor predictor and learn a smaller graph correction:

\[
\hat y=f_{\mathrm{descriptor}}(s,v,T)+\delta_{\mathrm{GNN}}(s,v,T).
\]

Our existing hybrid concatenates compressed descriptors and graph embeddings and learns a new prediction head. It does not inherit the trained FASTSOLV prediction. A residual architecture would instead start from that useful prior, with the correction initialized to zero and constrained through capacity or regularization.

The general correction-learning idea is illustrated by [delta machine learning](https://arxiv.org/abs/1503.04987) in quantum chemistry. This does not establish a solubility result. For a valid residual-training experiment, baseline predictions on correction-training molecules should be generated out of fold; fitting corrections to an overfitted baseline's in-sample errors can give misleadingly easy targets. That preparation makes this option more expensive than the frozen-encoder comparison.

## Share chemical feature extraction across roles

Our current solute and solvent embeddings and GNNs are separate. Some chemical patterns should be reusable across both roles. One possible change is to share the atom embedding and first message-passing block while retaining role embeddings, role-specific pooling and the solute's extra message-passing layer. This preserves asymmetry without learning every chemical operation independently twice.

The hypothesis is better reuse of limited chemical coverage. It needs a controlled comparison because solutes and solvents have different distributions. The present paired pretraining checkpoint uses independent role modules; averaging their trained weights is not a justified way to create a shared encoder. A shared variant should be trained or pretrained with sharing in place, making it a later experiment.

## Smaller temperature and uncertainty heads

A temperature head could predict coefficients of a simple inverse-temperature relationship, plus a restrained correction, rather than allowing unrestricted temperature modulation. This imposes a smoother functional family and may be useful for sparse temperature coverage. Do not enforce universal positive solubility slopes or assume validity across phase transitions.

The mixture head also warrants separate investigation because some runs improve mean predictions while held-out NLL becomes much worse. A simpler uncertainty structure or a head that separates mean fitting from variance fitting could reduce this failure mode. This is partly a loss-design question rather than purely architecture. [Seitzer et al.](https://arxiv.org/abs/2203.09168) study optimization problems in heteroscedastic Gaussian NLL; their beta-NLL remedy is not automatically a drop-in solution for a three-component mixture. The EnSol paper's MSE-head ablation also cautions against assuming that removing the distribution head must help.

## Recommended order

1. Complete the current solvation-pretraining pilot and compare downstream validation with the existing initializations.
2. Reuse that checkpoint for a full-fine-tuning versus frozen-paired-encoder comparison. Add small adapters only if the frozen control motivates them.
3. Investigate the aqueous-reference architecture as the next substantive model change, with explicit treatment of source conditions.
4. Consider descriptor residual learning or role sharing after these simpler comparisons. Neither additional depth nor a geometry branch is automatically a remedy for limited labels.

The initial architecture comparisons should use one fixed seed and validation only, followed by paired seed replication if promising. Keep architecture, adaptation method, loss changes and new datasets separate wherever possible so each result remains interpretable.

## Current solvation pilot

The prepared CombiSolv-QM data contain 905,556 calculated pairs, including 815,841 training pairs and 89,715 auxiliary validation pairs. Both-role protected-identity screening excludes BigSolDB validation/test solutes. The initial pretraining budget is five epochs with patience two, followed by the existing 30-epoch BigSolDB fine-tuning. The pilot transfers paired graph modules while retaining the original initialization of FiLM, descriptor branches and solubility head. No new test evaluation is scheduled.

[Run protocol](../evidence/artifacts/ensol_solvation_transfer/protocol.json) · [Live curves](../figures/ensol_solvation_transfer_learning_curves.png)
