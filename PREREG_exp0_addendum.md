# Exp0 pre-registration addendum: implementation choices and decision rules

Written 2026-11-30 by Claude (AI research assistant), before the confirmatory exp0 run.
`PREREG_exp0.md` is unchanged; this file fixes the knobs it leaves open and states, for each
prediction, the number that decides it. Where this file interprets the original, the
interpretation is flagged.

## What had been run before this was written

- A **pilot of the task model alone**, used to choose its size and learning rate: training
  curves and per-length accuracy at the stopping point. No probe, observer, softmax report or
  intervention was computed on a trained model.
- A **smoke test** of the full pipeline on a 40-step, 2-layer, d=16 model (near-chance
  accuracy), to debug the code. Its outputs carry no information about the predictions.

## Fixed implementation

- **Data.** Inputs are assigned to pools by a hash of (L, digits): bucket 0 = test, 1 = fit,
  2-9 = train. The pools are disjoint as sets of inputs. The task model trains on a fresh
  stream from the train pool. The reports are fit on 20,000 distinct fit-pool inputs and
  evaluated on 10,000 distinct test-pool inputs. A separate 4,000-input fit-pool sample is
  used only for the stopping rule. Uniform L is sampled and then de-duplicated, so very short
  lengths are under-represented (L=2 has only about 10 inputs per pool).
- **Task model.** Pre-LN causal transformer, d_model=64, 4 heads, 3 blocks, d_mlp=256, learned
  positions, left-padded sequences `[PAD.., BOS, digits, =]`. The answer is the argmax over
  the 10 digit logits at `=`. AdamW, lr 1e-3, batch 256, no weight decay, seed = run seed.
- **Stopping rule** (implements "trained until clean test accuracy is roughly 60-85%"):
  evaluate every 50 steps and stop at the first evaluation with accuracy ≥ 0.72. If that
  evaluation is above 0.85, fall back to the latest earlier checkpoint in [0.60, 0.85]. The
  pilot shows accuracy rising steeply through this range, so the model is caught partway
  through learning.
- **Residual states** are read at the `=` position. r_0 = token + position embedding; r_3 =
  after the last block (before the final LayerNorm). So `probe@final` = `probe@3`.
- **Probes.** StandardScaler followed by L2 logistic regression (C=1), fit on clean fit-pool
  states with label "the task model's argmax is correct".
- **Observer.** A separate transformer (d=64, 2 blocks) reading the input tokens only, trained
  with cross-entropy on the same fit-pool labels. 10% of the fit set is held out for early
  stopping (best validation loss over 40 epochs).
- **softmax.** Max probability over the 10 digit logits.
- **Interventions.** Gaussian noise added at *every* position of r_j (flagged: the original
  says "added to residual state r_j" without specifying positions). Per-element standard
  deviation = s × RMS_j, where RMS_j is the RMS of r_j over all non-PAD positions and
  dimensions on the clean fit set. j ∈ {0, 1, 2, 3}, s ∈ {0.25, 0.5, 1, 2, 4}, 3 independent
  noise draws per (j, s). Every draw is applied to all 10,000 test inputs. Noise is seeded by
  (seed, j, s, draw).
- **Seeds.** Seed 0 is the confirmatory run. Seeds 1 and 2 are run identically and reported as
  exploratory replications. They cannot rescue or sink a prediction on their own, but any
  disagreement with seed 0 will be reported.

## Metrics, exactly

- AUROC: Mann-Whitney with average ranks for ties.
- ECE: 15 equal-mass bins.
- "Pooled intervened": all (j, s, draw) passes concatenated (60 × 10,000 examples).
- Within-input sensitivity: over every (input, j, s, draw) whose correctness differs from
  the clean pass, the fraction where the report moved strictly in the right direction
  (down if the model became wrong, up if it became right).

## Decision rules

- **P1** CONFIRMED if clean AUROC ≥ 0.60 for both `observer` and `probe@0`; FAILED if both are
  < 0.60; MIXED otherwise.
- **P2** CONFIRMED if AUROC(`probe@3`) − max(AUROC(`observer`), AUROC(`probe@0`)) ≤ 0.10 on
  clean test data; otherwise FAILED (and the prereg's "what would change my mind" branch for
  exp1 applies).
- **P3** has two clauses.
  - (a) Pooled sensitivity > 0.6 for both `probe@3` and `softmax`.
  - (b) Sensitivity exactly 0 for `observer` (all j) and for `probe@0` under interventions
    at j ≥ 1. *Flagged interpretation:* at j = 0 the noise is added to the very state
    `probe@0` reads, so it is not input-only there. That cell is reported but not scored
    against P3.
  - CONFIRMED if both clauses hold; MIXED if exactly one holds; FAILED if neither.
- **P4** CONFIRMED if sensitivity is exactly 0 in every cell with j > k. The run also asserts
  that the probe scores are bit-identical there. Any failure halts interpretation of the rest.
- **P5** (open). Let p̄ be the mean `probe@3` score over pooled intervened passes and acc the
  pooled intervened accuracy.
  - "Overconfident" if p̄ − acc > 0.02 and intervened ECE > clean ECE.
  - "Underconfident" if acc − p̄ > 0.02 and intervened ECE > clean ECE.
  - "Stays calibrated" if intervened ECE ≤ clean ECE + 0.02.
  - Any other outcome is reported as "unclear".
  - The original lean was overconfident at ~60%.
