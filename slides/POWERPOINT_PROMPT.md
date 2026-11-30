# Prompt for Claude in PowerPoint

Paste everything below the line into Claude inside PowerPoint, with the nine figure PNGs from
`figures/` attached. Numbers verified against `report/numbers.tex` at commit `55418de`.

---

You are building our final presentation for CMU 10-749 (Deep Learning Systems / ML), to be given in
class on the classroom projector. Build the deck in PowerPoint, with speaker notes on every slide.

## The course requirements you must satisfy

- 10–20 minutes including audience and course-staff questions. Build for **~13 minutes of speaking**
  so we fit the lower bound comfortably.
- Must explain: the central question, enough application background for classmates, our approach,
  key findings, and limitations. Must **end with the single main insight** the audience takes away.
- A focused story accessible to classmates — not a tour of every detail in our report.
- This is an **experimental** project, so the emphasis is on the comparisons and the evidence
  supporting our conclusions.
- Graded on clarity, completeness and technical understanding. **Positive results are explicitly not
  required.** Two of our most interesting results are a hypothesis that failed and a claim of ours
  that an ablation overturned — lean into both, do not hide them.
- All three of us present. Assign speakers as marked below.

## Hard rules

1. **Use only the numbers written in this prompt.** Every one is machine-generated from saved
   results. Do not invent, round differently, recompute, or interpolate any number. If a slide seems
   to need a number that is not here, write `[NEEDS NUMBER]` in red on the slide instead of guessing.
2. **Do not restate a number more precisely than it is given here.** If it says 0.84, do not write
   0.840.
3. All MAE values are in **log10 units** of solubility, and **lower is better**. Say this once, on
   the first slide that shows a number, and never leave a number unlabeled.
4. Do not use the phrase "ladder of supervision" anywhere.
5. Do not claim the frozen LLM probe beats graph networks in general. It does not — only on the
   size split and in the low-label regime.

## Audience and design constraints

Classmates are ML students. They know transformers, probing, LoRA, distribution shift and
pre-registration. **They are not chemists.** Every chemistry term must be defined on the slide, in
one short line, in ML language. Use these definitions:

- **logS** — the regression target. log10 of how much of a compound dissolves in water. Our data
  spans −13.17 to 2.14 with SD 2.30, so a predict-the-mean baseline gets MAE 1.82. An MAE of 1.0
  means "wrong by a factor of 10."
- **SMILES** — a text serialization of the molecular graph. `CCO` is ethanol. This is what we feed
  the LLM.
- **IUPAC name** — the molecule's English name, e.g. "ethanol." A name is a *lookup key*; a SMILES
  string is *structure*. That difference is our memorization control.
- **Scaffold** — strip a molecule's side chains, keep the ring core. Like a document's topic.
- **Scaffold split** — train/test split where scaffold groups are **disjoint**. A deliberate
  distribution-shift test. It is the opposite of stratifying.
- **Group contribution (GC)** — count structural fragments, fit a linear model. Bag-of-fragments
  regression. It **abstains** on molecules its fragment dictionary cannot parse.
- **Chemprop / GINE** — message-passing graph neural networks trained from scratch.
- **MolFormer-XL** — a BERT-style encoder masked-LM pre-trained on 1.1B SMILES strings. A
  domain-specific foundation model.
- **logP** — how greasy vs water-loving a molecule is. The key point: RDKit computes it from
  structure **for free**, so it is an unlimited free label.
- **Melting point** — proxy for how tightly the crystal holds together. Expensive and experimental,
  the opposite of logP.
- **Noise floor** — irreducible label noise, measured from molecules whose solubility two
  independent labs both measured. The chemistry version of annotator disagreement. Ours is 0.24.

Projector constraints: body text no smaller than 20 pt. At most ~25 words of body text per slide.
Never more than 6 rows in a table. High contrast. Never encode meaning by color alone — label the
series directly, because a projector will wash out hue differences.

## Attached figures

Nine PNGs are attached. Use them as images; do not redraw them as PowerPoint charts.

- `F1_pipeline.png` — our pipeline, data acquisition through report generation.
- `F2_layer_sweep.png` — probe MAE at every layer for all six representations. **The core figure.**
- `F3_random_vs_scaffold.png` — per-model MAE on random (open markers) and scaffold (filled), with
  confidence intervals and the noise floor as a dashed line.
- `F4_learning_curves.png` — scaffold MAE vs fraction of training data.
- `F5_name_vs_smiles.png` — the memorization control, split by data source.
- `F6_parity.png` — predicted vs measured, hexbin. **Backup slide only.**
- `F7_error_vs_size.png` — error by molecule size. **Backup slide only.**
- `F8_selectivity.png` — the permuted-label control task. **Backup slide only.**
- `F9_physics_ablation.png` — the four physics arms against the ablation.

## The story spine

This is a **representation-learning** project that uses chemistry as the testbed. The question is
what a frozen general-purpose LLM's hidden states already contain about a measured physical
quantity, and where in the network. Three findings and one self-correction:

1. Frozen LLM features are a strong, free, full-coverage featurizer. They beat every classical
   baseline, win outright on extrapolation and in the low-label regime, and lose to from-scratch
   graph networks only where labels are plentiful.
2. The signal is structural, not memorized — proven with a control most probing papers skip.
3. You can improve the representation with **no solubility labels at all**, using a physics-shaped
   objective, enough to become the second-best model under distribution shift.
4. **The self-correction:** our own ablation showed most of (3) comes from a cheap auxiliary task,
   not from the physics equation we built the arm around.

## Slide-by-slide specification

### 1. Title + the central question — ANTHONY
Title: "Do frontier-model latents encode aqueous solubility?" Subtitle: CMU 10-749, our three names.
One line, large: *Do the hidden states of a general-purpose LLM already encode a measured physical
property — and if so, where?*
Notes: say this replaced our midway plan after the instructor's feedback; we kept the graph network
as a baseline, and it ended up our most accurate model.

### 2. Why anyone cares, and why it is hard — ANTHONY
Solubility decides whether a compound can be formulated into a drug, absorbed by a body, separated
in a process, or safely disposed of. The tension that makes it a research question: the best
published models sit at 0.5–1.0 log units, and **the disagreement between two labs measuring the
same molecule is the same size.** The field is near its ceiling, so a measured noise floor is worth
more than another tenth of a point.
Notes: this is why we measured our own noise floor instead of only chasing MAE.

### 3. Data, and the problem nobody controls for — ANTHONY
9,084 molecules (8,710 from AqSolDB, 374 BigSolDB-only), from 10,467 candidates. Target spans
−13.17 to 2.14, SD 2.30. We reused our teammates' exact label pipeline and reproduced their earlier
9,044-molecule cohort row by row as a gate before moving to the newer release.
**Noise floor: 0.24** [0.18, 0.31], from 311 molecules measured by 2+ independent sources (626
pairs). Every model we tested is 3–4× above this, so nobody is data-limited yet.
**The punchline of this slide:** AqSolDB and BigSolDB are public, so they are almost certainly in
any modern LLM's pre-training corpus. That single fact is why this project needs a memorization
control — slide 8.

### 4. Three splits, and one wart that matters — ANTHONY
- **Random** (5 folds × 5 repeats) — but **84.6% of test molecules have their scaffold also in
  training.** It mostly measures interpolation.
- **Scaffold** (5 folds) — scaffold groups disjoint, so 0% overlap by construction. A real shift test.
- **Size** — train on small molecules, test on the largest 20%. Pure extrapolation.
The wart, and it drives several later results: our greedy largest-first grouping puts the two giant
scaffold groups alone. **Fold 0's test set is all 2,261 molecules with no rings; fold 1's is all
1,736 with a benzene core.** So two of five folds are a single chemical class each. Scaffold fold SD
is 0.1–0.3 against 0.02 on random.
Notes: tell the audience we will refer back to this — it is why three of our five pre-registered
hypotheses failed.

### 5. Approach — ANTHONY. Use `F1_pipeline.png`.
Extract every layer's hidden states for six representations: Qwen3-0.6B/1.7B/4B on SMILES, Qwen3-4B
on the compound name, MolFormer-XL, and a randomly-initialized MolFormer as a control. Mean-pool
over the molecule's own tokens only. Fit a ridge probe per layer, split and fold; also an MLP probe.
**Best layer chosen on inner-validation MAE only — test MAE never enters the choice.** Permuted-label
control task. Then LoRA on the truncated encoder at the best layer.
Five hypotheses with decision rules **fixed before any result was computed.**
Notes: extraction took under 5 GPU-minutes total; the ridge probes run on a laptop CPU. Whole study
was 52.1 GPU-hours.

### 6. The headline comparison — MICHAEL. Use `F3_random_vs_scaffold.png`.
Table, exactly these six rows, columns random / scaffold / size:

| model | random | scaffold | size |
|---|---|---|---|
| GINE (ours, from scratch) | **0.64** | **0.78** | 1.47 |
| Physics-adapted MolFormer + LoRA | 0.71 | **0.80** | — |
| Chemprop | 0.65 | 0.81 | 1.20 |
| Qwen3-4B SMILES probe (frozen) | 0.75 | 0.90 | **1.18** |
| Group contribution | 0.84 | 0.89 | 1.35 |
| MolFormer probe (frozen) | 0.80 | 1.00 | 1.26 |

Four beats, in this order: graph networks trained from scratch win where labels are plentiful — say
this plainly and early, it is what a skeptic is checking for. Second under shift is a MolFormer
adapted with **no solubility labels** and then LoRA'd. The frozen Qwen probe is the best model that
never sees the molecular graph and beats every classical baseline. On the size split the frozen
latents lead outright while GINE collapses to 1.47.
Say that GC is scored only on the 89% of molecules it can fragment; the probes cover all 9,084.
Notes: the true best on size is a Qwen3-0.6B MLP probe at 1.14, with a logP-only MolFormer MLP probe
at 1.16 — all three leaders are frozen-latent probes. But size is one evaluation on 1,817 molecules
with no folds, so do not over-claim the ordering among them.

### 7. Where in the network — MICHAEL. Use `F2_layer_sweep.png`.
Inner-validation optimum is intermediate for every representation: Qwen3-4B layer 12 of 36 (33% of
depth), MolFormer 6 of 12, 1.7B 7 of 28, 0.6B 2 of 28. But on scaffold **test** folds the selected
layer does not actually beat the last one: 0.90 vs 0.89 at fold SD 0.14. **H1 not supported.**
The useful takeaway: solubility is linearly decodable from any layer past the first third, so you can
truncate at layer 12 and **save two thirds of the forward pass for free.**
Two supporting facts: mean pooling beats last-token pooling (0.90 vs 1.01), so the signal is spread
across the SMILES tokens rather than summarized at the end. The permuted-label control sits at
mean-predictor error at every layer.
Also fold in scale here: 0.6B → 1.7B → 4B gives 0.94 → 0.91 → 0.90, monotone, but the 0.04 gap is
below the one-fold-SD threshold of 0.15, so **H5 not supported** — though on the random split, where
fold SD is 0.02, the same gap is several SDs. The rule was written against the wrong split's noise.

### 8. Structure, not memorization — MICHAEL. Use `F5_name_vs_smiles.png`. **Spend time here.**
On the 9,051 molecules all three probes predict: Qwen3-4B reading **SMILES 0.91** beats the same
model reading the **name 1.16** — median 0.20 per molecule, p = 3.2e-128 — and beats MolFormer
(1.04, p = 2.0e-31).
Both pre-registered directions reversed, so **H2 is formally not supported** — then immediately
explain that the question it was built to answer resolves the *good* way: if the model were recalling
a public table, the name arm would be competitive, because a name is a perfect lookup key and a
SMILES string is not. It is not competitive.
Reinforce: molecules in the public AqSolDB are predicted no better (0.91) than the 374 BigSolDB-only
molecules (0.97).
One more deflation worth stating: a **randomly initialized** MolFormer reaches 0.99 against 1.00 for
the pre-trained one. Masked-SMILES pre-training adds almost nothing here, so claims about what
pre-training "knows" need a random-weights control, not a comparison against zero.

### 9. Data efficiency — MICHAEL. Use `F4_learning_curves.png`.
Scaffold MAE by fraction of training data:

| fraction | Qwen probe | GC | Chemprop | GINE |
|---|---|---|---|---|
| 1% | **1.04** | 1.46 | — | — |
| 10% | 0.98 | 0.97 | 1.02 | 1.12 |
| 100% | 0.90 | 0.89 | **0.81** | **0.80** |

**H4 supported** — the only one of five. The GC-minus-probe gap is 0.16 at ≤10% of the data and
−0.01 at 100%. Be precise: the advantage lives at 1% (gap 0.42) and 5% (0.06); by 10% GC has caught
up. One line: frozen latents are the data-efficient option, and the graph networks that win at full
data are the **worst** models in the low-label regime.
Notes: graph curves start at 5%, the smallest subsample they train on reliably.

### 10. Adapting the encoder — SAAGAR. *(Cut this slide first if we are held to 10 minutes.)*
Truncate at the best layer, add a two-layer head, LoRA adapters on the attention projections. The
matched control is a head-only run with identical truncation — without it you cannot tell whether the
adapters did anything.
Three-part finding, in this order:
1. **Most of the gain is the trained head, not the adapters.** MolFormer goes 0.80 → 0.71 on random
   just from truncating and training a head with the encoder frozen.
2. **Adapters add a clear further gain only for Qwen:** 0.76 head-only → 0.68 with LoRA on random, at
   fold SD 0.02. For MolFormer they add nothing (0.71 → 0.71).
3. On scaffold, adapters help in all three families by ~0.03–0.05, same direction every time, but
   every gap is inside its fold SD — a consistent pattern, not a certified effect.
Notes: this is the same story as slide 4 — real effects drowned by the two single-group scaffold
folds. One seed only.

### 11. A label-free, physics-informed objective — SAAGAR
The idea, in ML terms: instead of fine-tuning on solubility labels, teach the encoder the *structure*
of the problem. Yalkowsky's General Solubility Equation, **logS = 0.5 − 0.01(melting point − 25) −
logP**, has **no fitted parameters.**
Three heads on one pooled MolFormer latent predict logP, melting point and logS. The loss is: a
regression to free RDKit logP labels, a regression to experimental melting points where available,
and an L1 residual forcing the three heads to satisfy the identity. **No experimental solubility
value enters anywhere.** It is a self-consistency constraint among the model's own outputs.
Evidence it learned something real: the logS head evaluated **zero-shot** — never having seen a
solubility label — reaches **1.08** under scaffold shift, against **1.46** for the label-free
reference that uses logP and no melting-point model at all.
Be honest on the slide: the residual relates heads of the same latent rather than enforcing a
differential operator, so this is physics-informed **pseudo-supervision**, not a PINN in the strict
sense.

### 12. The ablation that overturned our own claim — SAAGAR. Use `F9_physics_ablation.png`.
Scaffold / random MAE of a frozen probe on each adapted encoder:

| arm | scaffold | random |
|---|---|---|
| MolFormer, unadapted | 1.004 | 0.800 |
| + logP auxiliary only (the ablation) | 0.874 | 0.768 |
| + full equation, **estimated** melting points | 0.891 | 0.777 |
| + full equation, **measured** melting points | 0.839 | 0.750 |

Three findings, in this order. The free logP task **alone** covers most of the distance from the
unadapted encoder: +0.154, p = 3.8e-55 over 9,073 molecules. Adding the equation on top of
*estimated* melting points makes things **slightly worse**, significantly so — the ablation is ahead
by 0.015 at two-sided p = 3.9e-06. **State that direction in words on the slide**, or a reader takes
the small p-value as supporting the physics. Only with *measured* melting points does the identity
pay: +0.040 under shift, p = 1.7e-05.
The mechanism, which turns this from an empirical shrug into an explanation: the equation assigns
0.01 log units to every degree of melting point, so the cheap estimator's 30–90 K error injects
**0.3–0.9 log units of noise** into the residual — several times our 0.24 noise floor. The residual
was carrying more noise than signal.
Notes: this slide is the one a sharp reviewer will ask for. We ran it on ourselves.

### 13. Limitations — SAAGAR
One LLM family and one chemistry encoder. Five scaffold folds with very unequal group sizes, which
limits statistical power under shift and is why three pre-registered hypotheses could not clear their
own thresholds. GC is scored on the subset it can represent. LoRA used one seed and two ranks. The
noise floor rests on 311 molecules and assumes equal-variance additive noise. We tested no 3D-aware
or multi-solvent models.
What we would pre-register differently: the **random** split's fold SD for the layer and scale tests,
reserving the scaffold split for the shift test.

### 14. The one thing to take away — SAAGAR
Two sentences, large:
*A linear read-out from a frozen general-purpose LLM is an accurate, nearly free, full-coverage
solubility estimator — it encodes structure, not the dataset — and it is the most data-efficient
model we tested, though a graph network trained from scratch is still more accurate where labels are
plentiful.*
*And you can do better with no solubility labels at all: adapting the same encoder against a cheap
computable property beats both the plain encoder and supervised LoRA on it. Wrapping that in a
parameter-free physical identity adds more — but only when the quantities the identity consumes are
measured rather than estimated.*
Last line: `make all` regenerates every number in our report from public data; three hard gates
(cohort, folds, baseline equivalence) pass.

### Backup slides, after the takeaway, for questions only
15. `F6_parity.png` — predicted vs measured for GC, the Qwen probe and both LoRA arms.
16. `F7_error_vs_size.png` — error by molecule size; supports the extrapolation claim.
17. `F8_selectivity.png` — the permuted-label control task; selectivity about 0.9 log units.

## Things not to say

- Do not call H2 a failure without the very next sentence explaining why it is the good outcome.
- Do not let the p = 3.9e-06 read as support for the physics — name the direction in words.
- Do not quote group contribution against full-coverage models without saying it abstains on 11%.
- Do not say the Qwen3-4B probe is "the best model of all" on the size split. Two other frozen-latent
  probes are lower.
- Do not say LoRA "buys little," and do not generalize the Qwen adapter result to MolFormer.
- Do not describe the physics variants as a ladder or hierarchy of supervision.
