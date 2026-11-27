# PROGRESS.md — 10-749 frontier-model latents for aqueous solubility

Agent log. Newest material at the top of each section. Spec: `AGENT_PLAN.MD`.
Status (2026-11-10 16:20): **Stream A is done and every provisional cell in the report is filled. The LoRA matrix is complete on both splits, and the random split changes the LoRA reading: adapters do beat the frozen read-out where the folds can resolve it. Report at 8 body pages, 69 tests pass.** Only the GDB-17 probe chain is still running; it touches appendix physics rows, not the body.

### Stream A lands: the LoRA matrix closes on both splits (2026-11-10 16:20)

`STREAM_A done 16:08`, exit 0. The last nine folds landed: Qwen `lora_r4` random, `lora_r16`
random and `headonly` random, five folds each. Full chain re-run — aggregate, fill_numbers,
make_tables, figures, build. Verdicts unchanged (H1-H3, H5 false; H4 true).

**The three provisional appendix cells are now real numbers**, so no `--` remains in the Qwen
adapted rows of T2/T3: Qwen head-only random 0.76 +/- 0.04, `lora_r16` random 0.68 +/- 0.01, and
`\totalGpuHours` 45.9 -> 52.1.

**One finding changed, and it argues against the scaffold-only reading.** On the scaffold split
LoRA r=16 (0.84) sits 0.05 ahead of the head-only control and 0.06 under the probe, inside a fold
SD of 0.11 — hence the old "adapting buys little". The random split, fold SD 0.02, separates the
same three arms cleanly: 0.68 LoRA against 0.76 head-only and 0.75 probe. That is the same
pattern as H5 — a real effect drowned by the two single-group scaffold folds — so I extended
`lora_phrase()` in `fill_numbers.py` to generate the random-split clause rather than let the body
quote only the noisy split. Still generated, no typed numbers.

Also fixed by completion rather than by hand: the random-split **matched** N was 1,610 (one fold),
because the incomplete head-only arm dragged the all-model intersection down to the folds it had.
It is now 8,050, which is the GC-coverage limit as intended. The body quotes only the scaffold
matched N (7,673), so no body text was affected.

Cost: two lines of Discussion spilled to page 9 after the new clause. Recovered by compressing
three phrases that restate Results/Methods (the laptop-CPU aside, "far worse than the SMILES arm",
the equal-variance caveat already in Data). Back to 8, "page limit OK".

Note: `pytest -q` from the repo root sweeps `external/` and fails collection. The project command
is `pytest tests/ -q` (make.py target `test`) — 69 pass.

### Stream B complete, learning curves closed (2026-11-10 10:42)

All four stream B jobs exited 0: GSE, MolFormer and GDB random folds, then the graph learning
curves. The Chemprop f=1.00 job was the last, at 4421 s.

Learning curves are now complete and consistent: 3 subsample seeds x 5 folds at every fraction
below 1.0, 5 folds at 1.0. Graph models cover 0.05 to 1.0, the probes and the cheap baselines
0.01 to 1.0, because the graph models do not train reliably on a 1% subsample. That is now stated
in the F4 caption rather than left for the reader to wonder about.

H4 is unchanged with the full curve: gap 0.16 at <=10% against -0.01 at 100%, still supported.
No other verdict moved. Chemprop and GINE finish best at 100% (0.80), GC 0.89, Qwen probe 0.90,
which is the crossing the data-efficiency claim depends on and it is now drawn, not asserted.

Regenerated the whole chain: learning_curves, aggregate, figures, numbers (1228 macros), tables,
report. 8 body pages, 69 tests pass.

Stream A is the only job left: Qwen r=16 random fold 1 of 5 in progress, then head-only random,
about nine folds. These fill appendix cells only; every scaffold number in the body is final.

### Figures catch up with the physics arms (2026-11-10 10:30)

The analysis was current but the figure set was not: every PNG dated from 11-09 17:15, before any
physics arm existed, and no figure referenced one. Two gaps, not one:

- **F9 (new, appendix).** The four arms on both splits, fold-SD bars, dashed line at the ablation.
  The Joback arm sits on the wrong side of that line, which is the corrected claim in one picture.
- **F3 (main comparison).** Gained the GSE-adapted probe. The body text calls this the strongest
  frozen representation we built, and it was absent from the figure that paragraph points at.

Colour: the old assignment put the ablation on yellow next to MolFormer's orange, which fails the
normal-vision floor (dE 13.7, threshold 15) in the skill's validator. No node on this box, so the
Python twin. Re-stepped to orange / aqua / yellow / violet: every gated check passes and the
ablation-vs-Joback pair, the comparison the reader actually has to make, separates at 22.9 normal
and 9.1 under deuteranopia. Arms are identified by row label, so colour never carries identity alone.

Also removed the last survivor of the discredited framing: Methods still called the three variants a
"ladder of supervision". The report returned to 8 body pages by dropping a Discussion caveat that
Methods already states. 69 tests pass. Commit 28eb191.

Still stale, and will be regenerated when the streams land: F4 and h4_learning_curves (stream B is
on the Chemprop curve) and the random-split LoRA cells in the appendix tables (stream A, r16).

### Stage 6c finding — the GSE ablation overturns the claim we were about to make (2026-11-10 07:10)
The logP-only arm (lambda_M = lambda_G = 0) finished and it does **not** behave as the draft assumed. Best-layer probe
MAE, scaffold / random:

| arm | scaffold | random |
|---|---|---|
| plain MolFormer | 1.004 | 0.800 |
| logP-only ablation | **0.874** | **0.768** |
| GDB-17 GSE (Joback melting points) | 0.891 | 0.777 |
| Bradley GSE (experimental melting points) | 0.839 | 0.750 |

- The ablation is *better* than the full objective on Joback melting points, paired over 9,073 molecules: -0.015 log
  units, p = 3.9e-6 on scaffold, and the same direction on random (p = 0.065). So the melting-point head and the GSE
  residual add nothing when the melting points are estimated.
- Only the experimental-melting-point variant beats the ablation: +0.040 scaffold (p = 1.7e-5), +0.016 random
  (p = 3.8e-3).
- Mechanism: the GSE assigns 0.01 log units per degree, so Joback's 30-90 K error injects 0.3-0.9 log units of noise
  into the residual, several times the 0.24 noise floor.
- The draft had claimed a monotone "ladder of supervision" and that the structure-only variant separated "the equation
  helps" from "the melting-point data helps". Both were wrong. Corrected in the abstract, the intro contribution list,
  the results paragraph and the discussion (retitled "Cheap auxiliary physics helps; the identity needs accurate
  inputs"), and in slides 12, 13, 15 and 16.
- Added `physics_ablation()` to `aggregate.py` (writes `results/physics_ablation.csv`, a `physics_ablation` block in
  `summary.json`, paired Wilcoxon per split) and the matching `abl*` / `gseBeyondLogp*` macros to `fill_numbers.py`, so
  every corrected number is pipeline-generated. New test in `tests/test_physics.py` pins the verdict to the paired
  comparison rather than to the order of the arms. The report is back to 8 body pages after trimming the discussion.

### Driver reset 2026-11-10 05:53, relaunched 05:59
- The NVIDIA kernel driver reset and invalidated every CUDA context: all five jobs died within two seconds of each
  other with `CUDA error: unknown error`. Windows System log shows `nvlddmkm` event 14 then about twenty event 153
  entries (05:53:07-05:53:24) and a WHEA-Logger event 17 corrected PCI Express endpoint error at 05:53:26. The
  `MolformerSelfAttention does not support arbitrary 3D attention` ValueError at the end of three logs is a second
  traceback appended after the device was gone, not a model bug.
- Contention is the likely trigger: under the five-way load one head-only epoch had slowed from 155 s to 7,060 s.
- Fold-level resume meant only the in-flight folds were lost. A CUDA check after the reset (50 matmuls at 4096 cubed
  in 0.37 s, clean backward) confirmed the device recovered.
- Relaunched as **two** streams, each command retried up to four times, so a repeat reset costs at most one fold:
  stream A is Qwen3-4B (head-only scaffold folds 2-4, which close the last body-text gap, then the random split);
  stream B waits for the surviving `gdb17_logp` pre-training and then runs the GSE, MolFormer and GDB random folds
  and the GINE/Chemprop learning curves one at a time.
- Nothing in the report body depends on the random-split LoRA folds: every LoRA macro the sections cite is a
  scaffold number. The graph learning curve is persisted through 50% of the data for all three seeds.

### Stage 9 — report restructured to meet the 8-page limit (2026-11-10 01:05)
Built on partial numbers to shake out the chain early. The body went 11 -> 8 pages (`page limit OK`):
- T1 (dataset), T3 (LoRA detail) and the full 37-row T2 moved to the appendix; the body keeps a 21-row T2 and the
  hypothesis scorecard. T2's group headers are now attached to groups, not to a named first row, so a model with no
  predictions yet no longer swallows its heading.
- F3 (random vs scaffold) and F5 (name vs SMILES) moved to the appendix; F2 and F4 shrunk.
- New appendix sections: Reproducibility and Implementation details (baseline grids, GSE optimiser settings, LoRA
  settings), so the methods section states the design and not the hyper-parameters.
- Contributions and the AI-use disclosure now follow the bibliography.
- Prose trimmed throughout (results H1-H5 paragraphs, discussion, intro, background, data, abstract).
Two bugs found by building: the placeholder macros were redefining LaTeX math commands from Eq. (1), and the methods
text printed "MAE yes" from a boolean gate macro. Both fixed and logged in `results/FAILURES.md`.

### Pause 2026-11-09 21:20 → 02:00 (user needed the GPU)
- All five GPU jobs were killed (exit 15 in the logs), not suspended, because a suspended CUDA process keeps its VRAM.
- Work completed before the kill is kept: Qwen LoRA r4 scaffold 5/5 + r16 scaffold 4/5; MolFormer LoRA r4 5/5, r16 5/5, head-only 3/5 (scaffold); GSE warm-start r16 5/5 + head-only 3/5 (scaffold); GDB-17 GSE pre-training + probes done, GDB LoRA 0/5; learning curves GINE 5%, 10%, 25% (seeds 0–1) done. Lost: the fold in flight in each job (≈20 min each).
- Code change: `train_lora.py` and `learning_curves.py` now resume by default (a fold is skipped when its row in `lora_runs*.csv` and its prediction file exist; a learning-curve (model, fraction, seed) job is skipped when all five folds are present); `--fresh` restores the old overwrite behaviour. The LoRA cost record now sums per-fold training seconds so a resumed run reports the whole cost, not the remainder (model-loading overhead excluded, a few seconds per fold).
- Restarted at 00:34 on request (earlier than the planned 02:00); the launcher restarts the five jobs with their original commands, appending to the same logs under new markers (`*_R exit=`, `PHYS_CHAIN_R done`, `GDB_CHAIN_R done`).


---

## Questions for the team (blocking items marked ⛔; everything else proceeds under the stated assumption)

1. **`nannoolal_method.py` used for the team's Nannoolal studies is not the committed one.** The manifests of
   `nannoolal-aqueous-regression`, `nannoolal-coverage-analysis`, `expanded-nannoolal-preliminary` and
   `expanded-nannoolal-regression` fingerprint `../../../nannoolal_method.py` as sha256
   `7dd14bfb…b0a510`. No commit on any branch of pfdsim (LF or CRLF form) produces that hash; the committed
   file at `cc6b9c6a` is `83417bc7…7a34be` (last changed 2026-10-13, "docs: organize property estimation
   references", before the 2026-10-22 study commit). So the studies ran against an uncommitted local variant.
   The team's own `verify_manifest()` therefore refuses those four result directories on a clean checkout.
   *Ask:* can someone send the exact `nannoolal_method.py` with hash `7dd14bfb…`, or confirm the local edits
   were non-functional (docstrings/comments)? *Assumption until answered:* the committed file is functionally
   identical; the Stage 3 equivalence gate (MAE 0.835 ± 0.005 on 8,128 molecules) is the empirical test. If the
   gate fails, this is the first suspect.
2. **Tooling to install on this Windows machine** (neither is present; `winget` 1.29 is available):
   - GNU Make for `make all` — `winget install ezwinports.make`. Until then `python make.py <target>` is a
     drop-in with identical targets (already written).
   - A LaTeX toolchain for Stage 9 (`latexmk -pdf`): `winget install MiKTeX.MiKTeX` (+ Strawberry Perl for
     latexmk) or TeX Live. Needed in ~1 week; no action until then unless you prefer to install now.
   *Assumption:* OK to install both when needed. Say no if you'd rather compile the report elsewhere.
3. **Version control.** The project folder is not a git repository. *Assumption:* I initialise one at the
   project root (with `.gitignore` for `latents/`, large raw files, HF cache) at the start of Stage 1 so every
   stage is committed. Tell me if the team wants it inside the pfdsim repo or elsewhere instead.
4. **GPU sharing.** During Stage 0 other processes (Chrome, Snipping Tool) held up to 6.4 GB of the 16 GB and
   95 % utilisation at one point; free memory was 15.8 GB a few minutes later. The §4/§6 memory plans assume
   ~15 GB free. *Ask:* close GPU-heavy apps during Stage 4 (extraction) and Stage 6 (LoRA), or accept smaller
   batches / QLoRA fallback as per §8.
5. **Dataset version (confirmation only; pre-set rule applies).** v2.2 reproduces the team's pipeline without
   code changes and grows the neutral/connected/carbon cohort from 9,044 to **9,084** molecules (+0.44 %, far
   below the 15 % threshold). Main experiments will run on v2.2, with the v2.0 reproduction as the pipeline check.

---

## Stage 5 — Probes (DONE 2026-11-09 20:20: ridge 16:55, MLP 20:20) · Stage 6 — LoRA (running since 17:10)

Deliverables so far: `src/solu/probes/run_probes.py`, `configs/probes.yaml`, `tests/test_probes.py`, `results/probes_layerwise.csv`
(7,440 rows: every layer × split × fold for 8 representations, ridge + permuted-label control), `results/best_layers.json`,
prediction files `probe_{rep}_{best,last}`, `control_{rep}`. Ridge at all 13 α values via one SVD per fold; α chosen on inner
validation, refit on train+val. Wall-clock 2 h 50 min on CPU (the 4B representations take ~40 min each: 37 layers × 2,560 d).

### Best layers (selection = mean inner-validation MAE on the scaffold split; test MAE never used)

| representation | best / last layer | val MAE best / last | **scaffold test** best / last (fold SD) | random test best / last | size test best / last |
|---|---|---|---|---|---|
| qwen3-4b SMILES, mean pool | **12** / 36 (33 %) | 0.859 / 0.905 | **0.897** / 0.888 (0.16) | **0.747** / 0.762 | **1.182** / 1.197 |
| qwen3-4b SMILES, last token | 3 / 36 | 0.993 / 1.094 | 1.009 / 1.083 (0.20) | 0.837 / 0.886 | 1.336 / 1.412 |
| qwen3-4b name, mean pool | 17 / 36 (47 %) | 1.198 / 1.273 | 1.155 / 1.232 (0.10) | 0.988 / 1.049 | 1.664 / 1.782 |
| qwen3-4b name, last token | 28 / 36 | 1.222 / 1.251 | 1.189 / 1.259 | 1.021 / 1.049 | 1.736 / 1.775 |
| qwen3-1.7b SMILES | 7 / 28 (25 %) | 0.876 / 0.924 | 0.908 / 0.888 (0.18) | 0.762 / 0.779 | 1.219 / 1.194 |
| qwen3-0.6b SMILES | 2 / 28 (7 %) | 0.921 / 0.956 | 0.936 / 0.913 (0.17) | 0.814 / 0.816 | 1.224 / 1.276 |
| molformer SMILES | 6 / 12 (50 %) | 0.896 / 0.918 | 1.004 / 0.966 (0.34) | 0.800 / 0.823 | 1.263 / 1.293 |
| molformer random weights | 9 / 12 | 0.997 / 1.012 | 0.994 / 0.999 (0.11) | 0.878 / 0.883 | 1.467 / 1.517 |

What this says (interim; the §4 decision rules are applied by `aggregate.py`, not by eye):
- **Intermediate layers win on inner validation for every representation**, but on the scaffold *test* folds the
  best-by-validation layer is not better than the last layer for Qwen3-4B (0.897 vs 0.888) or MolFormer (1.004 vs 0.966),
  and the fold SD (0.14–0.34) dwarfs the differences. The layer profile is very flat after layer ~5 (Qwen3-4B SMILES
  ranges 0.86–0.91 val MAE over layers 5–36). **H1 will be "not supported"** under the pre-registered rule.
- **Name input is far worse than SMILES** (1.155 vs 0.897 scaffold), and MolFormer is *worse* than Qwen3-4B SMILES
  (1.004 vs 0.897). Both H2 sub-claims go the wrong way: the LLM's SMILES latents encode structure, not a memorised
  name→value lookup. The permuted-label control sits at the mean-model MAE (~1.8), so selectivity is ~0.9 log units.
- **MolFormer pretraining adds little over random weights** on this task (1.004 vs 0.994 scaffold; 0.800 vs 0.878 random).
- **Scale helps**: 0.6B 0.936 → 1.7B 0.908 → 4B 0.897 scaffold (monotone); random 0.814 → 0.762 → 0.747. The 0.6B–4B
  scaffold gap (0.04) is below one fold SD (0.17), so **H5 will be "not supported"** by the pre-registered threshold
  even though the ordering is monotone on all three splits.
- Against baselines: on random and size splits the Qwen3-4B probe beats every model so far, including the team's GC
  (0.747 vs 0.838 random; 1.182 vs 1.353 size — and GC is scored on its covered 89 % only). On scaffold the GC
  (0.887, covered only) is ahead of the probe (0.897, all molecules); on the 1,818 molecules valid for every model
  the GC is 0.93. ECFP ridge: 0.844 / 0.955 / 1.816.
- Mean-token pooling beats last-token pooling at every layer for Qwen3-4B (SMILES and names).

### MLP probes (DONE 2026-11-09 20:20; `--probe mlp`, ~3 h wall-clock sharing the GPU)
PCA-256 → 256 ReLU → 1 (dropout 0.1, Adam 1e-3, wd 1e-4, early stopping), swept over every layer on the scaffold split,
then run at the ridge-selected best layer on all splits (preds `mlp_{rep}_best`). 1,429 rows added to
`results/probes_layerwise.csv`. The MLP's own best layer agrees with ridge for qwen3-4b SMILES (12), qwen3-1.7b (7),
molformer-random (9) and molformer-gse (6); it differs for molformer (11 vs 6) and qwen3-0.6b (6 vs 2), where the
profile is flat. Test MAE, MLP vs ridge at the selected layer: qwen3-4b SMILES scaffold 0.892 vs 0.897, random **0.717**
vs 0.747, size 1.199 vs 1.182; qwen3-1.7b 0.918 / 0.908, random 0.720 / 0.762; molformer-gse 0.900 / 0.839 (ridge better
under shift), random 0.736 / 0.750. Reading: the linear read-out captures nearly everything; a non-linear probe buys
~0.03 on interpolation and nothing under scaffold shift, so "linearly decodable" is the right description.

### Stage 6 LoRA — encoder choice and an efficiency change
- `results/lora_choice.json`: Qwen3-4B SMILES (val 0.859) beats MolFormer (0.896) → **LoRA on Qwen3-4B truncated at
  layer 12** (12 of 36 blocks + embeddings; 4.59 M trainable parameters at r=16, head included).
- Smoke run (1 epoch, scaffold fold 0, r=16): val 0.969, test 1.060, 144 s, peak 4.4 GB. Full run started 17:10,
  variants lora_r4, lora_r16, headonly × scaffold (5 folds) + random repeat 0 (5 folds) = 30 runs.
- **Deviation (efficiency only):** batch 32 × accumulation 1 instead of 16 × 2 (same effective batch 32, same
  optimiser steps and sample order; gradient checkpointing kept because 32 without it peaks at 11.9 GB, too close to the
  16 GB shared with the GNN/Chemprop/MLP jobs). Logged in `configs/lora.yaml`.
- **Addition (team request, 2026-11-09 18:05, approved via AskUserQuestion):** the same LoRA protocol is also run on
  MolFormer (truncated at its best layer 6; 0.79 M trainable at r=16; attention q/k/v/output adapters), labels
  `lora_r4_molformer`, `lora_r16_molformer`, `headonly_molformer`, results in `results/lora_runs_molformer.csv`,
  log `results/logs/stage6_lora_molformer.log`. Smoke: 1 epoch scaffold fold 0 → val 0.954, 71 s/epoch under contention,
  peak 0.85 GB. The pre-registered choice (Qwen3-4B) stays the primary LoRA result; this is reported as a post-hoc
  matched comparison of the two pre-training regimes. `train_lora.py --encoder X` now suffixes labels/files for any
  encoder other than the chosen one so nothing is overwritten.
- **Addition 2 (team request, 2026-11-09 18:30, approved via AskUserQuestion): physics-informed "GSE-LoRA" pre-training of
  MolFormer**, label-free w.r.t. solubility. Objective = Crippen-logP head (all molecules) + melting-point head on the
  Bradley open MP dataset (19,850 molecules after cleaning; the 3,956 that are in our cohort are excluded by InChIKey) +
  PINN-style residual of Yalkowsky's GSE, logS = 0.5 − 0.01(MP − 25) − logP, between the model's own heads at collocation
  molecules (Bradley ∪ cohort structures, no labels). Code: `src/solu/data/bradley.py`, `src/solu/lora/physics_pretrain.py`,
  `configs/physics.yaml`, `tests/test_physics.py` (3 tests). Outputs: `latents/molformer-gse_smiles/` (7 layers, probed by
  `run_probes.py`), preds `gse_zeroshot` (head, no labels), `gse_clogp` (0.5 − ClogP reference), then
  `train_lora.py --init-adapters results/physics_adapters --label-suffix _molformer_gse` → `lora_r16_molformer_gse`,
  `headonly_molformer_gse`. Smoke (1 epoch, 719 molecules): 4.5 s/epoch, 1.5 GB; cohort Crippen-only GSE MAE 1.478.
  Full chain launched 18:35 (`results/logs/stage6b_*.log`). Honest framing in the paper: the residual couples heads of the
  same latent, so it is physics-informed pseudo-supervision, not a differential constraint. Loss written out as Eq. (1)
  in Methods. New data source pinned in `configs/data.yaml` / `data/raw/SOURCES.md` (figshare md5 matches).
- **Addition 3 (team request, 2026-11-09 19:25, approved via AskUserQuestion): fully structure-derived variant on GDB-17.**
  `configs/physics.yaml` now has `variants`: `bradley` (as above), `gdb17_gse` (Crippen logP + **Joback** group-contribution
  Tm estimate — no experimental data — on a 200k random sample of the GDB-17 lead-like set, seed 0; no cohort molecule
  used; 5 epochs), `gdb17_logp` (ablation: logP head only, λ_MP = λ_GSE = 0). Supervision ladder: none → structure-derived
  physics → experimental MP → experimental logS. `src/solu/data/gdb17.py` samples/annotates (two-pass over the 75 MB gz,
  sha256 pinned; GDB terms: no redistribution, so only the local sample is kept). `thermo 0.6.1` installed for Joback
  (spot checks: aspirin 433 K vs 408 exp, naphthalene 262 vs 353 — crude, stated in the paper). Labels
  `gse_gdb_zeroshot`, `probe_molformer-gdb_smiles_*`, `lora_r16_molformer_gdb`, `headonly_molformer_gdb`,
  `probe_molformer-gdblogp_smiles_*`. Tests: 63 passing (new Joback + ablation-mask tests).
  Sample built 19:50 (182 s): 200,000 of 11,487,778 lines sampled; 0 RDKit failures; **36,215 (18 %) dropped because Joback cannot
  fragment the molecule or its estimate falls outside [-150, 450] C** (GDB's strained polycycles) -> 163,785 molecules, heavy atoms
  10-17 (median 17), Joback Tm median 229 C (GDB molecules are small, rigid and ring-rich, so estimates run high), Crippen logP
  median 1.9. Smoke passed; full chain launched 19:55 (`results/logs/stage6c_*.log`): gdb17_gse pre-train -> probes -> warm LoRA
  (r=16 + head-only, scaffold + random) -> gdb17_logp pre-train -> probes.
- Revised ETA: with three jobs sharing the GPU an epoch takes ~130 s, so LoRA ends ≈ 02:00–03:00, learning curves for
  GINE/Chemprop follow, and the report draft is now expected ≈ 05:00 rather than 02:00.

## Stage 4 — Latent extraction (DONE 2026-11-09, ~4 min GPU, ran concurrently with the Stage 3 GNN grid)

Deliverables: `src/solu/latents/{pooling,extract_qwen,extract_molformer}.py`, `configs/extract.yaml`,
`tests/test_pooling.py` (6 tests incl. a real-tokenizer check that the mask covers exactly the molecule string and
excludes every template token). Outputs: `latents/{name}/layer_{k:02d}.npy` (float16, cohort order) + `meta.json`,
7.8 GB total; model revisions and run metadata in `run_manifest.json → stages.extract`.

| Representation | layers × d | time | peak GPU | notes |
|---|---|---:|---:|---|
| qwen3-4b_smiles (+ `_last` last-token variant) | 37 × 2,560 | 69 s | 10.8 GB | batch 32, max_len 256, 0 truncations, 20.0 molecule tokens/mol |
| qwen3-4b_name (+ `_last`) | 37 × 2,560 | 72 s | 11.0 GB | 15.4 name tokens/mol |
| qwen3-1.7b_smiles | 29 × 2,048 | 33 s | 5.3 GB | |
| qwen3-0.6b_smiles | 29 × 1,024 | 20 s | 2.5 GB | |
| molformer_smiles, molformer-random_smiles (seed 0 init) | 13 × 768 | 11 s each | 1.7 GB | 1 molecule truncated at MolFormer's 202-token limit (the 164-heavy-atom outlier) |

Templates: `"Molecule (SMILES): {smiles}"`, `"Molecule: {name}"`; bf16 `AutoModel` base forward, no chat template,
`torch.inference_mode`, hidden states pooled to CPU per layer, memmapped to disk (nothing large kept in RAM/GPU).
Layer 00 = embedding output. Much faster than the plan's < 1 h estimate: the RTX 5070 Ti does the 4B pass in ~70 s.

## Stage 3 — Baselines (DONE 2026-11-09 19:35; CPU part 13:58, GINE/Chemprop ran 15:00–19:35 sharing the GPU with Stages 4–6)

Deliverables: `src/solu/baselines/{common,mean,esol,fingerprints,gc_pfdsim,graphs,gnn,chemprop_runner}.py`,
`configs/baselines.yaml`, `tests/test_graphs.py` (13), `tests/test_metrics.py` (5). All metrics are recomputed from
`results/preds/*.csv`; `results/gc_equivalence_gate.json`, `results/gnn_config.json`, `results/gc_coverage_v22.csv`.

### ⛔ Gate: GC wrapper reproduces the team's MAE 0.835 — **PASSED** (both studies)
Calling the team's own `choose_model/candidate_matrix/ridge_grid` and `choose/fit_predict` on our folds reproduces their
saved `predictions.npz` to max |Δ| ≈ 1e-12: element-counts study MAE 1.0230 on 9,041 molecules (team 1.024) and
expanded-Nannoolal 0.8352 on 8,128 (team 0.835). Tested with the committed `nannoolal_method.py` (team decision), so the
uncommitted variant in the team manifests had no functional effect.

### Results (v2.2, MAE mean ± fold SD; random = 25 folds, scaffold = 5, size = 1; own-valid population)

| model | random | scaffold | size | notes |
|---|---|---|---|---|
| Mean | 1.816 ± 0.03 | 1.867 ± 0.38 | 2.551 | |
| ESOL frozen / Delaney / refit | 1.026 / 1.052 / 1.000 | 1.021 / 1.017 / 1.016 | 1.653 / — / 1.625 | Delaney coefficients only as sensitivity |
| Element counts (team) | 1.024 ± 0.02 | 1.055 ± 0.10 | 1.499 | |
| Expanded Nannoolal GC (team) | 0.838 ± 0.02 | 0.887 ± 0.08 | 1.353 | covered molecules only (89 % scaffold); matched-population scaffold MAE 0.93 |
| ECFP ridge | 0.844 ± 0.02 | 0.955 ± 0.11 | 1.816 | |
| **GINE (ours)** | **0.637 ± 0.017** | **0.778 ± 0.10** | 1.472 | grid on random repeat 0 inner-val: 5 layers, hidden 128, dropout 0, lr 1e-3 (val 0.631); 4 invalid preds on scaffold |
| **Chemprop v2** | 0.653 ± 0.023 | 0.814 ± 0.09 | 1.202 | default D-MPNN, ≤100 epochs, patience 20; 51 invalid (<−30) on scaffold fold 0 |

Reading: the from-scratch graph models are the strongest supervised models on random and scaffold; GINE is poor on the
size split (1.47) where the frozen Qwen3-4B probe (1.18) and Chemprop (1.20) hold up. Cost: GINE grid 40 runs + 46 final
runs ≈ 4.5 h wall-clock while sharing the GPU (0.1 GB each); Chemprop 11 runs ≈ 1 h. CPU baselines < 5 min.

### Deviations / notes
- rdkit was downgraded 2026.09.1 → 2026.03.6 by the chemprop install; cohort, splits and the GC gate were rebuilt and are
  identical; CPU baselines regenerated (see FAILURES.md). All pinned versions are the ones that produced the final results.
- The report text written before these runs claimed the Qwen probe beat every baseline on the random split; corrected
  (it beats ESOL/ECFP/GC, not GINE/Chemprop; it is best on the size split).

## Stage 2 — Splits (DONE 2026-11-09, ~45 min wall-clock, < 1 s compute)

Deliverables: `src/solu/splits/make_splits.py`, `configs/splits.yaml`, `tests/test_splits.py`;
outputs `splits/{random,scaffold,size}_{v20,v22}.json` (+ unsuffixed copies = v22), `results/split_stats.csv`.
Each fold stores `train`, `val` (≈ 10 % inner validation, same split type) and `test` as InChIKey lists.

### ⛔ Gate: random folds reproduce the team's folds — **PASSED**
Rebuilt with `default_rng(20261022)` on the full prepare_water population and restricted to the cohort:
identical to `aqueous-count-regression/folds.csv` (0 disagreements over 5 repeats × 10,421 rows) and to all
100 `training_indices`/`test_indices` entries of `expanded-nannoolal-regression/folds.json`.

### Split facts (v2.2)
- **random**: 5 × 5 folds, test sizes 1,783–1,833. ~104 InChIKey-connectivity collisions per fold
  (stereo/tautomer siblings split across train/test) and ~309 shared scaffolds — expected for a molecule split.
- **scaffold**: greedy largest-first, scaffold-disjoint (verified). Test sizes 2,261 / 1,736 / 1,696 / 1,696 / 1,695.
  Because the plan assigns whole scaffold groups largest-first, **fold 0's test set is the entire acyclic group
  (2,261 molecules, 1 "scaffold") and fold 1's is one giant scaffold (1,736 molecules, benzene-type)**; folds 2–4
  hold ~600 scaffolds each. Test-fold logS means range −1.88 … −4.22, so this split is a genuine distribution
  shift and per-fold variance will be large. This follows §5 Stage 2 exactly; flagging it so nobody is surprised
  by wide fold std on the scaffold split. Connectivity collisions: 0–1 per fold.
- **size**: test = 1,817 molecules with ≥ 22 heavy atoms (train median 13, test median 26; test logS mean −4.77
  vs train −2.55). Scaffolds are shared across the boundary by design.
- Inner validation for the scaffold split holds out whole scaffold groups; a first version let the 2,261-molecule
  acyclic group fall into one fold's validation set (34 %). Fixed by skipping groups that would overshoot the 10 %
  target by > 5 %; validation fractions are now 9.6–10.2 %.
- Tests: **33 passed**.

## Stage 1 — Cohort (DONE 2026-11-09, ~1 h wall-clock, 21 s compute)

Decisions taken via the question tool before starting: git repo initialised at the project root (Stage 0
committed as `41f2901`); Stage 3 gate will be tested with the committed `nannoolal_method.py`; GNU Make not
installed, `python make.py <target>` is the entry point on this machine.

Deliverables: `src/solu/pfdsim_bridge.py` (imports team modules read-only, re-execs under `PYTHONUTF8=1`),
`src/solu/data/build_cohort.py`, `names.py`, `noise_floor.py`, `tests/test_cohort.py`, `conftest.py`;
outputs `data/processed/cohort_{v20,v22}.parquet` + `cohort.parquet` (= v22), `results/cohort_audit_{v20,v22}.json`,
`results/name_coverage_{v20,v22}.json`, `results/noise_floor.json` (= v22) + `noise_floor_v20.json`,
`results/noise_floor_pairs_{v20,v22}.csv`.

### ⛔ Gate: v2.0 cohort = 9,044 — **PASSED**
`prepare_water` (team code, unchanged) → 10,421 compounds; `neutral_single & carbon` → **9,044**. Beyond the
count, the clean rows are index-for-index and InChI-for-InChI identical to the team's saved
`aqueous-count-domain-check/domain_membership.csv`, and the labels equal `aqueous-count-regression/molecules.csv`.
For v2.2 the identical rules give 10,467 compounds → **9,084** molecules (+40, +0.44 %; AqSolDB-sourced 8,710 in
both; BigSolDB-only 334 → 374). Main experiments run on v2.2 as pre-set.

### Cohort facts (v2.2; v2.0 in parentheses where different)
- logS range −13.17 … +2.14, mean −2.99, std 2.30. Sources: AqSolDB 8,710 / BigSolDB-only 374 (334).
- Heavy atoms 1 … 164, median 15. Murcko scaffolds 1,813 (1,798); 2,261 (2,253) acyclic molecules share the
  empty scaffold. 8,745 (8,710) distinct InChIKey connectivity blocks → ~340 stereo/tautomer pairs.
- **Names: 100 % coverage** from the data (AqSolDB `Name` 8,710, BigSolDB `Compound_Name` 374); PubChem path
  implemented but never triggered. The H2 "name-available subset" is the whole cohort.
- Row order = the team's sorted-InChI order restricted to the clean subset; `team_index` keeps the position in
  the full population so Stage 2 can rebuild the team's folds exactly.

### Noise floor (`results/noise_floor.json`, v2.2; 2,000 molecule-level bootstrap draws)
311 molecules have ≥ 2 distinct sources (231 with 2, 60 with 3, 20 with 4–10) giving 626 source-level pairs.
- **Primary: MAE floor = mean|Δ|/√2 = 0.239 log units, 95 % CI [0.184, 0.310]**; σ = std(Δ)/√2 = 0.577 [0.466, 0.701];
  Gaussian-implied MAE σ√(2/π) = 0.460.
- The difference distribution is heavy-tailed: median |Δ| = 0.075, 95th pct = 1.94, robust σ (MAD) = 0.079.
  So "typical" duplicate agreement is ~0.1 log units while a minority of sources disagree by > 1 log unit.
- AqSolDB-vs-BigSolDB pairs (370 pairs / 262 molecules): MAE floor 0.316; BigSolDB-vs-BigSolDB (256 / 120): 0.129.
- Supplementary: AqSolDB's own per-molecule SD across its merged sources (1,962 cohort molecules with ≥ 2
  occurrences): RMS 0.461, mean 0.272, median 0.121 — consistent with the pairwise estimates.
- v2.0: 287 molecules, 567 pairs, MAE floor 0.282 [0.214, 0.357], σ 0.657.
The report will quote the primary MAE floor with its CI and the robust/Gaussian variants as the range.

### Deviations / notes
- `tests/test_cohort.py` label-range bound widened from [−13, 3] to [−13.5, 3]: the team's AqSolDB label for
  dechlorane plus is −13.1719 and labels are not ours to alter. One molecule; logged here as the plan requires.
- Tests: **19 passed** (`python -m pytest tests/ -q`).

## Stage 0 — Acquire (DONE 2026-11-09, ~1.5 h wall-clock)

Deliverables: `src/solu/data/acquire.py` (idempotent; `python make.py acquire` / `make acquire`),
`configs/data.yaml` (pinned hashes), `data/raw/SOURCES.md`, `results/run_manifest.json` (`stages.acquire`),
`Makefile`, `make.py`.

### What was acquired and verified

| Item | Result |
|---|---|
| Team repo `pfdsim/pfdsim` | Full clone at `external/pfdsim`, commit **`cc6b9c6aeee7c764eee47fbaa2e94a79abd287e2`** (main, 2026-10-31). Clean worktree, byte-exact LF checkout. |
| AqSolDB | Copied to `data/raw/aqsoldb.csv`: 9,982 rows × 26 cols, sha256 `7c47e021…`. **Byte-identical to the Harvard Dataverse original** (doi:10.7910/DVN/OVHAW8, file 3407241, v1.0 2019-07-18): md5 `02f732e5…` equals Dataverse's original-format md5, and a fresh download compared `cmp`-identical. |
| BigSolDB v2.0 (+densities) | Copied from the team repo: 103,944 rows × 12 cols, sha256 `879f55f3…`, md5 `1e6d8a51…` = Zenodo 15094979 md5 (fresh download `cmp`-identical). Densities md5 `059ae2de…` = Zenodo. |
| BigSolDB v2.2 | Downloaded all five files of Zenodo **22648301** (DOI 10.5281/zenodo.22648301, concept 10.5281/zenodo.15094978, published 2026-09-07; confirmed **latest** version — concept history: 2.0 → 15094979 (2025-03-27), 2.1 → 18552681 (2026-02-09), 2.2 → 22648301). `BigSolDBv2.2.csv`: 125,752 rows × 14 cols; **all 14 columns named in §1.3 present, none extra**. All md5s match Zenodo; sha256s pinned in `configs/data.yaml`. Extra file `_gamma.csv` (not in the plan) downloaded, unused. `v2.2_densities.csv` is byte-identical to `v2.0_densities.csv`. |
| Team tests | `python -m pytest solubility/tests/` from `external/pfdsim`: **34 passed** (after installing the team's declared deps `chemicals, CoolProp, py2opsin, ht, ase, pypdf` and `rdkit`; see problems 1–2). |
| GPU | NVIDIA GeForce RTX 5070 Ti, 16,303 MiB (17.09 GB reported by torch), driver 610.60, compute capability 12.0 (`sm_120` in torch's arch list). torch 2.7.1+cu128 runs bf16 matmul fine (~15 TFLOPS measured). Free memory at check: 15.77 GB. |
| Hugging Face | Logged in as `Saagar04` (token file present; `hf` CLI not installed, `huggingface_hub` 1.19.0 works). All four model repos public and reachable; `config.json` fetched. **Qwen3-4B: 36 layers × 2,560; Qwen3-1.7B: 28 × 2,048; Qwen3-0.6B: 28 × 1,024; MoLFormer-XL-both-10pct: 12 × 768, float32, needs `trust_remote_code`.** `ibm/MoLFormer-XL-both-10pct` is an HTTP 307 redirect to `ibm-research/…`. Revisions recorded in SOURCES.md. Weights not downloaded yet (Stage 4). |
| Team docs read | `solubility/README.md`, `METRICS_SUMMARY.md`, `MAE_SUMMARY.md`, plus `benchmark_aqueous_count_regression.py` (`prepare_water`, fold construction), `analyze_aqueous_count_domains.py` (domain rule), `benchmark_expanded_nannoolal.py` (`choose`, `fit_predict`, main), `expanded_nannoolal_features.py` signatures, `scripts/benchmark_esol.py` header, `solubility_paths.py`. |

### Problems found and how they were resolved

1. **Git CRLF conversion broke the team's fingerprints.** The machine has system-level `core.autocrlf=true`,
   so the first clone rewrote all text files to CRLF; every one of the team's 19 result manifests then failed
   `verify_manifest()`. Fixed by re-cloning with `git -c core.autocrlf=false` and setting `core.autocrlf=false`
   in that repo's local config only (global/system config untouched). Now 6 manifests verify, 3 are the team's
   intentional "historical snapshot unavailable" refusals, 6 fail only because they reference the five large
   files the team gitignores (`metric_records.npy`, `predictions.csv` of the UNIFAC-transfer runs), and 4 fail
   on `nannoolal_method.py` (question 1 above). `acquire.py` enforces the LF clone and reports EOL mismatches.
2. **Windows default encoding.** The team opens CSVs with the locale codec (cp1252 here) → `UnicodeDecodeError`
   in `prepare_water`. Fixed by running all Python with `PYTHONUTF8=1` (set in `Makefile`/`make.py`/`acquire.py`);
   no change to `external/`.
3. **Missing packages.** `rdkit`, `pubchempy` installed (rdkit 2026.09.1, pubchempy 1.0.5). The team's repo-root
   `conftest.py` imports the whole pfdsim package, which needs `chemicals, CoolProp, py2opsin, ht, ase, pypdf`;
   installed. `torch_geometric` (2.8.1, pure Python) and `chemprop` (adds lightning + torchmetrics; dry-run shows
   no torch change) are **not yet installed** — scheduled for Stage 3 so `requirements.txt` can be pinned once.
4. **Python version.** The team's `pyproject.toml` requires Python ≥ 3.12, numpy ≥ 2.5, pandas ≥ 3.0, scipy ≥ 1.18,
   numba ≥ 0.67. This machine has 3.11.9 / 2.3.1 / 2.3.1 / 1.16 / 0.63. Their solubility tests pass regardless;
   logged as a deviation in `run_manifest.json`.
5. **Dataverse API returns HTTP 403 to any User-Agent mentioning `python-urllib`.** `acquire.py` now sends a
   plain `solu-acquire/0.1` UA; the live md5 cross-check (file 3407241, dataset v1.0) is recorded in
   `run_manifest.json` and `SOURCES.md`. The downloaded original was also compared `cmp`-identical by hand.
6. **No project `CLAUDE.md`.** `C:\Users\saaga\Downloads\CLAUDE.md` (one level up) describes an unrelated NFL
   RL project and was ignored. `AGENT_PLAN.MD` is the sole spec.
7. `py2opsin` warns that Java is missing — irrelevant (not used by the solubility code).

### Facts learned from the team code that later stages depend on

- **Identity key = full standard InChI string** (`chemical()` in `benchmark_solubility_transfer.py`), not the
  InChIKey; SMILES are RDKit-canonical isomeric. On the 9,044 cohort InChI and InChIKey are both unique, but only
  **8,710 distinct InChIKey connectivity blocks** → ~334 stereoisomer/tautomer pairs share a 2D skeleton. I will
  keep the team's identity rule (comparability) and add a leakage diagnostic to `split_stats.csv` (count of
  connectivity-block collisions across train/test per split). Not a rule change.
- **Domain filter** = `neutral_single & (elements[:,5] > 0)`, where `elements` is the per-Z atom-count matrix
  (index 5 ↔ Z = 6, carbon). Smoke check reproduces **9,044** on v2.0 (gate value) and gives **9,084** on v2.2.
- **Fold scheme**: `rng = np.random.default_rng(20261022)`; for each of 5 repeats
  `outer[r, rng.permutation(N_all)] = arange(N_all) % 5` built on the **full 10,421-compound population**, then
  restricted to the clean subset (`outer[:, clean]`). Stage 2 must replicate this ordering exactly; the saved
  `results/aqueous-count-regression/folds.csv` (repeat, index, fold) and `expanded-nannoolal-regression/folds.json`
  (100 entries = 4 models × 5 repeats × 5 folds, `training_indices`/`test_indices` into the 9,044 subset in
  sorted-InChI order) are the references. Inner 3-fold seeds: `seed + repeat*5 + fold`.
- **Reference predictions available**: `expanded-nannoolal-regression/predictions.npz` (2 MB; `index`, `target`,
  per-model `[9044, 5]` arrays incl. `expanded_adaptive`, `element_adaptive`, `native_adaptive`) and
  `esol-comparison/predictions.csv` (8,128 molecules, both ESOL variants + Nannoolal). These give the 0.835 /
  1.024 / 1.004 / 0.972 reference numbers directly and will be re-scored by our `metrics.py` as a check.
- **Team run times** (their summaries, 5 workers): aqueous-count regression 1.6 min, expanded Nannoolal 1.1 min,
  native Nannoolal 1.5 min → Stage 3 GC baselines are cheap.
- **Names**: 100 % coverage from AqSolDB `Name` / BigSolDB `Compound_Name` on both cohorts (0 missing) →
  `names.py` reduces to provenance bookkeeping; PubChem fallback stays implemented but idle. H2's "name-available
  subset" = full cohort.
- **v2.2 smoke** (team code unchanged, v2.2 renamed into a temp dir): 10,467 compounds (v2.0: 10,421);
  water rows 20–30 °C 2,274 (v2.0: 2,045); 3 water rows with empty `LogS(mol/L)` are excluded by the team's own
  rule; `SMILES_Solvent == 'O'` assertion holds for all 7,577 water rows. Overlap audit: 275 AqSolDB∩BigSolDB
  molecules, median |ΔlogS| 0.136 (v2.0: 255, 0.131), 95th pct 2.66 (v2.0: 2.74).
- **UNIFAC-transfer stretch** needs `metric_records.npy`/`predictions.csv` that are gitignored → a fresh base
  run of `benchmark_solubility_transfer.py` would be required (team README: long). Budget accordingly; it stays
  last in the cut order.

---

## Stage-by-stage plan with estimates (agent wall-clock incl. implementation and tests; GPU-hours separately)

Pre-registered rules in §4 are not touched. Each stage ends with its tests, a PROGRESS.md update and a
3–5 line summary for the team; hard gates stop the run.

| Stage | Work | Wall-clock | GPU-h | Gate / stop condition |
|---|---|---:|---:|---|
| 1 Cohort | `build_cohort.py` wrapping `prepare_water` (v2.0 and v2.2-in-temp-dir), team domain rule, derived columns (InChIKey, heavy atoms, MW, cLogP, Murcko scaffold), audit JSONs; `names.py`; `noise_floor.py` (AqSolDB-vs-BigSolDB and between-article pairs, σ/√2, bootstrap CIs); `tests/test_cohort.py` | 2–3 h | 0 | ⛔ v2.0 cohort = **9,044** exactly |
| 2 Splits | random (team scheme, 5×5, seed 20261022, built on the full population), scaffold (greedy GroupKFold, largest first), size (top 20 % heavy atoms); inner 10 % validation; `split_stats.csv` + connectivity-collision diagnostic; `tests/test_splits.py` | 1.5–2 h | 0 | ⛔ random folds reproduce the team's `folds.json` / `folds.csv` |
| 3 Baselines | Mean; ESOL frozen (team calculator via AST import) + Delaney-coefficient sensitivity + ESOL refit; `gc_pfdsim.py` (element counts + size/ridge, expanded Nannoolal adaptive via `choose`/`fit_predict`/`fit_vocabulary`, `gc_covered` flags); ECFP ridge; PyG GINE (`graphs.py` featurisation + `from_smiles` unit tests, ≤ 12-config grid on random repeat 0, then frozen); Chemprop v2; `tests/test_metrics.py`; pin `requirements.txt` | 1 day | 3–5 | ⛔ GC wrapper on team folds: expanded Nannoolal **0.835 ± 0.005** on 8,128 valid; element counts 1.024. GNN vs Chemprop gap > 0.15 → investigate |
| 4 Extraction | Qwen3-4B (SMILES mean + last-token; name mean), Qwen3-1.7B/0.6B (SMILES mean), MolFormer (+ random-init control); fp16 per-layer `.npy` + `meta.json`; peak-memory probe before each full run; `tests/test_pooling.py`. ~13 GB of weights to download; ~7 GB latents | 3–4 h | 1.5 | OOM at batch 1 → §8 fallback (1.7B primary) |
| 5 Probes | Ridge (13 α, inner-val selection, refit on train+val) for every model × layer × split × fold × seed (~6,000 fits, joblib); MLP probe (PCA-256) layer sweep on scaffold + best layer on all splits; permuted-label control; `best_layers.json` by inner-val MAE | 1 day | 1 | — |
| 6 LoRA | Pick Qwen3-4B-SMILES vs MolFormer by scaffold best-layer probe MAE (ties → MolFormer); truncate at best layer; profile one step; LoRA r∈{4,16} + head-only, scaffold + random, 5 folds, seed 0 | 1–1.5 days | Qwen3-4B 5–8 / MolFormer 1–2 | peak > 14.5 GB → QLoRA → r=4 → bs 8×4 → MolFormer |
| 7 Analysis | `metrics.py`/`stats.py`; main table; H1–H5 tests exactly as pre-registered; fold-bootstrap CIs (2,000); learning curves (GC, ECFP, GNN, Chemprop ≥ 5 %, probes; 3 subsample seeds); size bins; coverage; noise-floor gaps; `costs.csv`; `summary.json` | 1 day | 2–4 (learning-curve GNN/Chemprop) | — |
| 8 Figures | F1–F8, T1–T4 from `summary.json`, colours from `configs/figures.yaml`, PDF + 300-dpi PNG | 0.5 day | 0 | — |
| 9 Report | NeurIPS `main.tex`, `fill_numbers.py` → `numbers.tex`, `refs.bib` (verify each entry), page-count check in the build, `slides/outline.md`, `README.md` | 1 day | 0 | needs LaTeX (question 2) |
| Stretch | UNIFAC transfer (needs fresh base run), second LLM family — only if core done | 0.5–1 day | 1–3 | — |

Totals: ≈ 7–8 agent working days; **≈ 14–22 GPU-hours**, inside the ~25 h budget. If projections slip, cut in
the §6 order: second LLM family → UNIFAC stretch → Qwen3-4B last-token pooling → MLP layer sweep → LoRA random
split → LoRA r = 16.

### Immediately after approval (Stage 1)
1. `git init` + `.gitignore` (unless told otherwise), commit Stage 0.
2. `src/solu/data/build_cohort.py` → `data/processed/cohort_v20.parquet`, `cohort_v22.parquet`
   (`cohort.parquet` → v2.2 unless the v2.0 gate fails), `results/cohort_audit_{v20,v22}.json`.
3. Gate check 9,044; `names.py`; `noise_floor.py`; `tests/test_cohort.py`; update this file; 3–5 line summary.


## 2026-11-27 — Multi-solvent integration

Added Michael's separate `multi_solvent/` source, tests, historical reports, figures, compact predictions and hashed provenance without changing the aqueous modeling pipeline. Added `docs/implementation_comparison.md` to distinguish tasks and document the actual L1 GSE residual, Bradley cohort-structure exposure, and missing `src/solu/latents` source. Anchored `/latents/` ignore to avoid excluding that source package in future. No new training was launched; the second solute split remains stopped. Validation results are recorded in the multi-solvent integration check report.
