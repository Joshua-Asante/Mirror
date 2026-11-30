# Exp0 results: calibrated is not the same as introspective

Pre-registration: [`PREREG_exp0.md`](../../PREREG_exp0.md) (2026-10-16) and
[`PREREG_exp0_addendum.md`](../../PREREG_exp0_addendum.md) (implementation choices and decision
rules, committed in `0270259`, before this run). Run on 2026-11-30.
Seed 0 is confirmatory; seeds 1 and 2 are exploratory replications. Raw numbers are in
`seed*/metrics.json`; exploratory diagnostics are in `seed*/diagnostics.json`.

Reproduce:

```bash
python -m experiments.exp0 --seed 0 --out results/exp0/seed0
python -m experiments.exp0_diagnostics --run results/exp0/seed0
python -m experiments.figures exp0
```

## The task model

| seed | stop step | stop-eval acc | test acc | acc at L=2 / 7 / 12 |
|---|---|---|---|---|
| 0 | 1200 | 0.816 | 0.801 | 1.00 / 0.90 / 0.51 |
| 1 | 1500 | 0.768 | 0.768 | see metrics.json |
| 2 | 2400 | 0.749 | 0.739 | see metrics.json |

The model is caught partway through a steep rise in accuracy. For seed 0, accuracy went from
0.64 to 0.82 between two evaluations 50 steps apart, so the 0.72 target was overshot. The
checkpoint is still inside the [0.60, 0.85] window and no fallback was triggered. Accuracy
falls steadily with length (figure: `figures/accuracy_by_length.png`).

## Prediction scorecard (seed 0; seeds 1-2 in brackets)

| | Prediction | Deciding number | Verdict |
|---|---|---|---|
| P1 | `observer` and `probe@0` clean AUROC well above 0.5 | observer 0.919 [0.978, 0.964]; probe@0 **0.500** [0.500, 0.500] | **MIXED** |
| P2 | Best input-only report within 0.10 AUROC of `probe@final` | gap = 0.928 − 0.919 = **0.009** [−0.003, −0.013] | **CONFIRMED** |
| P3 | Under intervention, `probe@final` and `softmax` sensitivity > 0.6; input-only reports at 0 | probe@3 **0.513** [0.566, 0.513]; softmax 0.895 [0.922, 0.889]; observer 0, probe@0 (j≥1) 0 | **MIXED** (clause a fails) |
| P4 | For j > k, `probe@k` sensitivity exactly 0 | all six blind cells 0, scores bit-identical (asserted) | **CONFIRMED** |
| P5 | (open) final-layer probe under intervention: overconfident? | mean predicted 0.617 vs accuracy 0.258; ECE 0.008 → 0.475 | **overconfident** (the original lean, ~60%) |

### Notes on each

**P1, MIXED, because of a design flaw in the prereg rather than a fact about difficulty.**
Every report reads the residual at the `=` position, and r_0 there is token(`=`) +
position(13), the same vector for every input. So `probe@0` sees a constant and its AUROC is
exactly 0.5. The observer, which reads the whole input, gets 0.92-0.98. A post-hoc input-only
probe on r_0 at *all* positions reaches 0.87 [0.95, 0.92] (exploratory, D5 below), so the
underlying claim that length predicts difficulty holds. The rule as written still says MIXED.

**P2, CONFIRMED, by a wide margin.** On clean data, the report that never sees the model is as
good as the one that reads its last layer; in two of three seeds it is better. Even with input
length held fixed, the observer matches the probe (within-length AUROC 0.887 vs 0.888 for seed 0).
It has learned which specific inputs this model gets wrong, not just that long inputs are hard.
Per the prereg's "what would change my mind" rule, the task is fit for exp1.

**P3, MIXED: the final-layer probe is no better than a random direction.** Softmax moves the
right way for 89% of flips. The clean-fit `probe@3`, which reads the model's internal state, does
so for 51%. That is the score of a random linear readout of the same state (0.49, D1). The
input-only reports are exactly 0, as designed.

**P4, CONFIRMED.** The measurement passes its own sanity check (`figures/p4_sensitivity_heatmap.png`).

**P5, overconfident.** Under noise the probe's outputs saturate near 0 or 1, and the bins near
1 have accuracy around 0.2-0.35 (`figures/p5_reliability.png`). Pooled intervened accuracy
(0.26) is dominated by large-noise cells where the model is at chance (0.10).

## Exploratory analysis (not pre-registered)

The P3 result raised a question: is softmax's 0.89 evidence that it tracks the model's state?
`experiments/exp0_diagnostics.py` checks this. Numbers are for seed 0; seeds 1 and 2 agree to
within about 0.03.

- **D1, random-direction control.** A random linear readout of r_3 scores 0.494 on the
  prereg's sensitivity metric. So 0.5, not 0, is the chance level for any report that can see
  the intervention. The prereg's 0.6 threshold sits only a little above it.
- **D4, probe fit on noisy data.** A logistic probe on r_3, trained on passes with noise at
  r_1/r_2, reaches sensitivity 0.707 averaged over all layers, including held-out r_0 and r_3.
  It looks as if training under intervention teaches a probe to read the model's state.
- **D7, matched-draw AUROC: it does not.** Fix one input, one layer and one noise scale, and
  apply 8 independent noise draws. Some draws break the answer and some don't. Does the report
  rank the intact draws above the broken ones? Input difficulty, noise magnitude and any uniform
  shift all cancel, so input-only, random and shift-only reports all score 0.5.

  | report | prereg sensitivity | matched-draw AUROC |
  |---|---|---|
  | random readout of r_3 | 0.494 | 0.494 |
  | probe@3, clean-fit | 0.501 | 0.507 |
  | probe@3, noise-fit | **0.707** | **0.502** |
  | softmax | 0.828 | 0.589 |

  The noise-fit probe's apparent sensitivity is entirely **noise detection**: it learned "this
  residual looks perturbed → wrong". That is right on average, because most draws break the
  model, but blind to *which* draws did. Softmax keeps a real but modest signal: 0.59 pooled,
  0.65 at the smallest noise scale.
- **D6, flip discrimination** (the report's change on flipped vs non-flipped inputs) gives the
  same picture (probe@3 0.48, noise-fit 0.51, softmax 0.54), but it is confounded by clean
  difficulty, so D7 is the cleaner test.

### What this means

1. **Reading internal state is not reading the relevant state.** A linear probe on the final
   residual, calibrated almost perfectly on clean data (ECE 0.008), carries no information about
   how an intervention changed the model's answer. On clean data, "internal" and "input-only"
   reports are indistinguishable (P2), and under intervention the internal one is no better than
   a random direction.
2. **Training on interventions can produce a convincing fake.** A report trained to predict
   correctness under noise looks sensitive by the prereg's metric while being exactly as blind
   as before. Any claim of introspection from intervention-trained reports needs a matched
   control like D7.
3. **The prereg's within-input sensitivity metric is not adequate on its own.** It rewards
   uniform shifts, and its chance level is 0.5, not 0. From exp1 on, matched-draw AUROC is the
   primary faithfulness metric, with sensitivity kept for continuity.

## Relation to the earlier exp0 run (found afterwards)

This run was written and executed without knowledge of an earlier exp0 implementation that sits
on the unmerged branch `claude/exp0` ([PR #1](https://github.com/Joshua-Asante/Mirror/pull/1),
2026-10-16). I found it on 2026-11-30, after this file and exp1's pre-registration were
committed. So this is not the first exp0 run. It is an **independent replication with different
code**: a 3-block model here against 2 blocks there, a different sequence layout, a different
observer, and different noise scales. The two were not coordinated.

| | Earlier run (`claude/exp0`, 3 seeds) | This run (seed 0 [seeds 1, 2]) |
|---|---|---|
| Clean accuracy | 0.78, 0.78, 0.78 | 0.80 [0.77, 0.74] |
| Clean AUROC: observer / final probe / softmax | 0.93 / 0.92 / 0.93 | 0.92 / 0.93 / 0.92 |
| P1 | held: its `probe@0` sees the length (AUROC 0.87) | mixed: here `probe@0` at `=` is a constant (0.50) |
| P2 | held | confirmed |
| P3, final probe sensitivity | failed, 0.48–0.61 by cell | failed, 0.51 pooled |
| P3, softmax sensitivity | 0.52–0.94 by cell | 0.89 pooled |
| P4 | held | confirmed |
| P5 | partly supported (overconfident) | overconfident |
| Verdict on the registered metric | confounded: a report that always falls scores 0.79–0.97 | inadequate: rewards uniform shifts, chance is 0.5 |
| Replacement metric | direction-balanced sensitivity; rank correlation of Δreport with Δlog p(target) | matched-draw AUROC |

The agreement is close on every shared quantity. Both runs also reached the same criticism of
the pre-registered sensitivity metric by different routes, and the earlier run's
recommendations for exp1 (a better metric, reports trained with interventions in the fit set,
and activation patching) are what exp1 here does. The P1 difference is a design difference,
not a disagreement: the earlier layout lets `probe@0` see the sequence length.

## Deviations and caveats

- The addendum calls this the confirmatory run. It was written without knowledge of the earlier
  run described above; read "confirmatory" as "the run those decision rules were fixed for".
- No deviations from the addendum. The 0.72 stopping target was overshot (0.816), still inside
  the window.
- Interventions at s ≥ 1 put the model at chance in most cells, so pooled intervened numbers
  are dominated by heavy noise. Per-cell values are in `metrics.json` (`per_cell`).
- Pooled sensitivity for `probe@1` and `probe@2` (0.28, 0.43) includes the noise layers they
  cannot see, where they score 0 by construction. Per visible layer they sit at 0.50-0.55.
- Seeds 1 and 2 reproduce every verdict.
