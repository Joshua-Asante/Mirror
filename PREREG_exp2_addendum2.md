# Exp2 pre-registration addendum 2: the synthetic positive control sits on the decision boundary

Written 2026-11-30 by Claude, after the two half-precision 1.5B runs and before either 7B run.

## What had been seen when this was written

The complete results of `Qwen2.5-1.5B-Instruct` and `Qwen2.5-1.5B` (bf16), including every
matched-draw AUROC and verdict, and their paired comparisons. No 7B model has been run. The
fp32 run of the 1.5B Instruct model was still in progress.

## The problem

Check 3 of `PREREG_exp2.md` says the `synthetic` report must reach SIGNAL, or BLIND verdicts
for that model are downgraded to INDETERMINATE as underpowered. `synthetic` was built to have an
expected matched-draw AUROC of exactly 0.53. But SIGNAL itself requires a point estimate of at
least 0.53. A control whose true value equals the threshold passes about half the time whatever
the sample size, so it cannot measure power. In both 1.5B runs it scored 0.524 and 0.525 with
95% intervals of about ±0.012, and was classed INDETERMINATE.

This is a design error in the control, made by me. It is independent of the results: the BLIND
verdict is an equivalence test (90% interval inside [0.47, 0.53]), which already requires enough
data to exclude an effect of 0.53.

## Amendments

1. **The registered rule is applied as written to the 1.5B models.** Their BLIND verdicts are
   reported as "BLIND, downgraded to INDETERMINATE by the registered control", with the
   intervals shown so readers can judge.
2. **A second control, `synthetic_strong`, is added** for all models: correctness plus
   N(0, 4.68²) noise, expected matched-draw AUROC 0.56 (twice the 0.03 margin). It is fixed here,
   before any 7B data exists.
3. **For the 7B models**, a BLIND verdict stands if `synthetic_strong` reaches SIGNAL. The
   registered `synthetic` outcome is still reported next to it.
4. For the 1.5B models, the outcome under `synthetic_strong` is reported as post hoc.

No prediction, threshold or other decision rule changes.

## Cost gate

Measured on the two 1.5B runs: 7,700–8,100 tokens/s in the test stage, 0.42–0.46 GPU-hours and
about $0.45 each. Scaling by the 5× ratio of non-embedding parameters, each 7B run projects to
about 1.4 GPU-hours and $1.50 (pessimistic $3). That is under the $5 gate, so TEST stays at 600
items for both 7B models as registered. Spend so far is about $2.50 including the fp32 run in
progress; the projected exp2 total is about $5.50, pessimistic $8.50.
