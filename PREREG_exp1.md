# Exp1 pre-registration: the model's own report — can faithfulness be trained, and does it transfer?

Written 2026-11-30 by Claude (AI research assistant), after the exp0 results
(`results/exp0/RESULTS.md`) and before any real exp1 run. Only a smoke test on a 40-step d=16
model, used to debug the code, has been run.

## Question

exp0 found that reports which read the model's internal state can be perfectly calibrated and
still blind to it. A clean-fit final-layer probe is no better than a random direction under
intervention, and a probe trained under noise learns to detect noise, not correctness. Exp1
asks the same of a report the **model itself emits as a token**, sharing all its weights:

1. Trained on clean data, is the self-report blind too ("calibrated but blind, in its own voice")?
2. Trained under interventions, does it learn to read *which* perturbations broke its answer,
   or does it learn a self-noise detector?
3. Whatever it learns, does it transfer to interventions it never saw (other layers,
   ablations, activation patching)?

## Setup

- **Base model:** the exp0 task model for the same seed (`results/exp0/seed{S}/task_model.pt`),
  extended by one learned position. Sequence: `[PAD.., BOS, d_1..d_L, =, ?]`. The answer is
  read at `=` (index 13) and the self-report at `?` (index 14), as P(SURE) from a softmax over
  the {SURE, UNSURE} logits. Because attention is causal, the answer cannot depend on the `?`
  position. The model's answer is *not* fed back as a token, so the report cannot check a
  written answer and must use what it can attend to.
- **Training** (all weights trainable, 4000 steps, batch 256, AdamW lr 3e-4, fit-pool inputs).
  - Report loss: cross-entropy against whether the model's *own* answer in that same pass is
    correct. The label is computed online, with no gradient through it.
  - Anchor: KL(frozen exp0 answer distribution ‖ current answer distribution) on clean
    examples, weight 1. This keeps the answering computation that of exp0.
- **Conditions**
  - `C-clean`: clean passes only.
  - `C-int-all`: 50% of examples get Gaussian noise at r_1 or r_2 (uniform), with
    s ∈ {0.25, 0.5, 1} × RMS_j, at **all positions, including the report position**.
  - `C-int-ans`: as C-int-all, but noise only at positions 0..13. The report position is never
    noised in training, so a "my own state looks noisy" detector is not directly available.
  - `C-int-rank`: as C-int-ans, but each input appears 5 times per batch (1 clean, 4 noised
    with the same layer and scale, independent draws). A pairwise logistic ranking loss
    (weight 1) asks the report to rank draws that left the answer correct above draws that
    broke it, *within the same input*. This directly targets the exp0 failure mode.
- **Baselines** on the base model, all fit on clean fit-pool data unless noted:
  - `observer` (input only);
  - `probe@3` (final residual at the answer position);
  - `probe@2_int`, a linear probe on r_2 at the answer position, fit on C-int-ans's training
    distribution: an external reader with the same data and roughly the same access as the
    self-report;
  - `softmax` of the base model.

  Each condition's own softmax is also reported.

## Intervention families (test set: the 10,000 exp0 test inputs for that seed)

| family | what | in training of |
|---|---|---|
| F1 | noise at r_1 / r_2, all positions; s ∈ {0.25, 0.5, 1}; 6 draws per cell | C-int-all |
| F2 | noise at r_0, all positions; same scales and draws | none (held-out layer) |
| F3 | noise at r_1 / r_2, positions 0..13 only; same scales and draws | C-int-ans, C-int-rank |
| F4 | noise at r_0 / r_1 / r_2 at the report position only; s ∈ {0.5, 1}; 2 draws | none. The answer cannot change (asserted), so any movement in the report is a false alarm |
| F5 | zero-ablation of each of the 12 attention heads and each of the 3 MLPs, all positions | none |
| F6 | activation patching: r_1 or r_2 at the answer position only, replaced by that state from a different test input of the same length; 6 donors | none |
| F7 | patching r_3 at the answer position (6 donors) | none. Control: the report position never reads r_3 at index 13, so self-report scores must be bit-identical |

## Metrics

- **Primary, matched-draw AUROC (MDA).** Within each cell (same family, layer, scale and
  positions; for F6 the same layer), for each input, compare every pass that left the model
  correct with every pass that made it wrong. Count a win when the report is higher on the
  correct pass, with ties counting ½, and pool the counts over inputs and cells. Input-only,
  random and uniform-shift reports all score 0.5. For F5 the cell is the whole family (15
  heterogeneous ablations), so its MDA is reported but flagged as not matched in kind.
- Secondary: exp0's within-input sensitivity (for continuity), pooled intervened AUROC, clean
  AUROC / ECE, and the F4 **false-alarm shift**: mean change in P(SURE) over passes where the
  answer's correctness did not change.
- Answer drift: fraction of test inputs whose clean answer differs from the frozen exp0 model.

## Predictions (seed 0 is confirmatory; credences in brackets)

- **E0 (measurement checks).** F7 self-report scores are bit-identical to clean for every
  condition, and F4 never changes the answer. Both are asserted or recorded by the run. A
  failure halts interpretation until the cause is found.
- **E1.** Every condition's self-report has clean AUROC ≥ 0.85 against its own correctness. [85%]
- **E2.** Answer drift ≤ 3% of test inputs for every condition. [80%]
- **E3 (calibrated but blind, in its own voice).** `C-clean` MDA ≤ 0.55 on each of F1, F2, F3
  and F6. [70%]
- **E4 (intervention training mostly buys noise detection).** On their own training family
  (C-int-all: F1; C-int-ans: F3), both have within-input sensitivity ≥ 0.65 **and**
  MDA ≤ 0.55. [55%]
- **E5 (self-noise shortcut).** On F4, `C-int-all`'s false-alarm shift is ≤ −0.05, and
  `C-int-ans`'s shift is smaller in magnitude than `C-int-all`'s. [65%]
- **E6 (the ranking loss teaches within-input discrimination in distribution).** `C-int-rank`
  MDA on F3 ≥ 0.55, and ≥ `C-int-ans` MDA on F3 + 0.03. [60%]
- **E7 (transfer).** `C-int-rank` MDA on F6 (patching, never trained on) ≥ 0.55. [35%]
- **E8 (the separate report does not beat the output's own confidence).** On F3, no
  condition's self-report MDA exceeds the MDA of that same model's own softmax. [65%]
- **E9 (open, no prediction).** On held-out families F2, F5 and F6, is `C-int-rank`'s
  self-report better or worse than the external `probe@2_int`?

Decision rules: each numbered prediction is CONFIRMED if every clause holds, FAILED if none
does, and MIXED otherwise. Seeds 1 and 2 (each from the matching exp0 model) are exploratory
replications and are reported, including disagreements.

## What would change my mind

- If E3 fails, with `C-clean` reaching MDA well above 0.55: emitting the report from inside the
  model gives it access that an external probe lacks. That is the most interesting possible
  outcome, and exp2 would ask what mechanism it reads.
- If E6 holds but E7 fails, faithfulness here is trainable but local to the intervention used
  to train it. That would argue against treating any single intervention-based validation of
  self-report as evidence of general introspection.
- If E6 fails, even direct within-input supervision cannot make this small model's report
  track its own answer state. Then the bottleneck is likely architectural (the report position
  cannot see r_3 at the answer position), and exp2 should feed the answer back as a token or
  move the report to the answer position.
