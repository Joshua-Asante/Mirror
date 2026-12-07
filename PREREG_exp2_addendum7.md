# Exp2 pre-registration addendum 7: does the fixed-letter check jump where the answer flips?

Written 2026-12-06 by Claude (the cloud session that wrote addenda 1–5), before the analysis
below was run on any model's data. Joshua approved this test as part of a three-test package,
relayed by the local Claude session that runs Modal: "Approve core package".

**Seen when this was written:**
- every exp2 result in `results/exp2/RESULTS.md` at commit `8751ba1`;
- addendum 6's output, `results/exp2/pc_matched.json`, including:
  - the kept-pair margins;
  - the descriptive regression of `V_fix` on `log p(c)` and on the log-probability of the
    best other letter.

**Not seen:** any statistic of `V_fix`, `V_cons` or `IK` as a function of the clean letter's
margin near zero. The per-row arrays are on the Modal volume, not in git, and neither session
has looked at them this way.

**Design history.** The first draft used bandwidth 0.5 with ±0.20 thresholds.
- Synthetic data only (`tests/test_rdd.py` and a scratch simulation with the same generator)
  showed it would almost never reach SMOOTH at our sample sizes: the 90% interval for ρ was
  about 0.7 wide.
- I moved the primary bandwidth to 1.0 (interval about 0.4 wide) and the thresholds to ±0.25.
- I added the pooled estimate, before committing this file and before any model data were
  read.

## The question

Addendum 6 asked whether `V_fix` registers the break beyond a graded readout of the perturbed
answer distribution. Its matched-pair design kept only 0.7–7% of pairs, and its registered
outcome was INCONCLUSIVE.

The review of addendum 6 found that matching on `p(c)` also nearly matches `c`'s margin. In
52–81% of kept pairs both margins are at most 0.25. So the matched test separates only two
things:
- a report that registers the flip itself;
- a report that is a graded function of the answer distribution, either p(c) or the margin.

This addendum asks that question directly, with every draw near the flip.

On a clean-correct question with clean letter `c` (= gold), define for every noised draw

    m = log p(c) − log p(best other letter)        (from the letter logits at the answer position)

A draw is broken exactly when `m < 0`. So `m` is a running variable with a sharp cutoff at 0, and
the question is a regression discontinuity:

- **Flip detector.** `V_fix` changes abruptly where `c` stops being the top letter. It jumps at
  `m = 0`.
- **Graded reader.** `V_fix` is a smooth function of the answer distribution (p(c), the margin,
  or any smooth mix). It has no jump at `m = 0`.

A transformer is a continuous function of its residuals, so a literal discontinuity cannot
occur. "Jump" therefore means change concentrated at the cutoff on the scale of the bandwidth
(1.0 nat of margin). A steep sigmoid narrower than that counts as a step. The bandwidth-0.5
sensitivity says how sharp it is.

**A useful property.** Disruption (δ) need not be matched here. A confound shifts the estimate
only if its conditional mean jumps at `m = 0`. δ, the noise draw and every other smooth
quantity have no reason to: they are continuous in the noise, and so is `m`.

**What the design does and does not separate.** The `V_fix` branch is "Answer: c / Is the
answer above correct?" in one sequence after the noised ITEM prefix. Its tokens attend both to
the perturbed question and to the position where the answer distribution is read. So `V_fix`
may read that state or recompute from the perturbed question; this design cannot tell which,
and this addendum does not try to (the next test does). It asks only about the *shape* of
`V_fix`'s dependence on the answer distribution.

## Data

No new model runs. These are the eight addendum-6 sets, from the stored test rows on the Modal
volume `mirror-cache`, with the addendum-4 exclusion of position-dependent questions:
- `qwen1.5b-base`, `qwen1.5b-instruct`, `qwen7b-base`, `qwen7b-instruct`, `olmo2-7b-base` and
  `olmo2-7b-instruct`, stage `test`;
- `olmo2-7b-base` and `olmo2-7b-instruct`, stage `testrep` (the addendum-5 fresh questions).

**Per-row arrays committed to git.** The run also writes `results/exp2/<model>/rows_<stage>.npz`:
- contents: letter logits, `T_A`..`T_D`, their Yes/No masses, `IK`, `IK_mass`, gold, ids, and
  the position-dependence flag;
- format: float32, about 2 MB per set;
- they hold all rows, including excluded questions.

The analysis is computed from exactly those arrays. `python -m experiments.exp2_rdd
--from-rows` recomputes every set from git and must agree with `rdd.json` to 1e-9 (relative).
This makes this and any later CPU reanalysis reproducible without Modal.

## Estimator (fixed)

**Units.**
- Rows: the cell rows (3 layers × 2 scales × K = 8 draws) of clean-correct questions. The clean
  row and the blind row are not used.
- Groups: question × cell, the within-question comparison of MDA_CC.

**τ, the jump at m = 0.**
- Fit by weighted least squares with group fixed effects (weighted within-transformation) of

      V = α_group + τ·D + β₁·m + β₂·D·m

  where D = 1[intact] (argmax = c), which equals 1[m > 0] except at exact ties. This is local
  linear with separate slopes on each side.
- Weights: triangular kernel, w = max(0, 1 − |m| / h), primary bandwidth h = 1.0.
- τ is in `V_fix`'s own units (Yes − No log-odds), with intact minus broken.

**gap and ρ.**
- gap is the within-group intact − broken difference over all cell draws, with no window: the
  same fixed-effects regression of V on D alone.
- ρ = τ / gap is the share of `V_fix`'s intact-vs-broken separation that occurs as a jump at the
  flip.
- A flip detector gives ρ ≈ 1. A graded reader gives ρ ≈ 0. ρ is scale-free, so it can be
  compared and averaged across models.

**Intervals.**
- Percentile bootstrap over clean-correct questions, n_boot = 2000 (the registered value), seed 0.
- τ, gap and ρ are recomputed on the same resampled questions.

**Informative questions.** Those with at least one cell that has both an intact and a broken
draw inside the window. A verdict needs at least 100 (the registered DM minimum).

## Rule (fixed)

**Per estimate:**
- **UNDETERMINED:** fewer than 100 informative questions, or gap's 95% interval does not lie
  above 0 (there is no separation to take a share of).
- **STEP:** ρ ≥ 0.25 and ρ's 95% interval lies above 0.
- **SMOOTH:** ρ's 90% interval lies inside [−0.25, 0.25].
- **INDETERMINATE:** otherwise.

**Per model:**
- NOT TESTABLE if the model fails gate G2, as in addendum 6. This is expected for Qwen-1.5B Base.
- INVALID if any validity check below fails.
- Otherwise the primary verdict, downgraded to INDETERMINATE if either placebo cutoff is classed
  STEP by the same rule.

**Overall**, over the testable models' original test sets (the fresh OLMo sets are reported but
not counted, as in addendum 6):
- The **pooled ρ** is the unweighted mean of the per-model ρ. Its bootstrap draws are the
  index-wise means of the per-model draws, which are independent bootstraps over each model's
  questions.
- The pooled ρ is classed by the per-estimate rule, without the gap condition. Pooling needs at
  least 3 testable, valid models; otherwise UNDETERMINED.
- The outcome is MIXED if one model is STEP and another SMOOTH; otherwise it is the pooled
  verdict.

## Validity checks (applied before any verdict)

1. **Mechanical.**
   - On the model's own rows, the outcome itself (Y = D) gives ρ = 1, and the margin (Y = m)
     gives τ = 0, each to 1e-9.
   - `m > 0` agrees with "argmax = c" on at least 99.9% of draws.
2. **Bias benchmark.** `log p(c)` is a smooth but nonlinear function of the state. Estimated
   the same way, it must not be classed STEP; if it is, the local-linear fit is biased for that
   model and the model is INVALID. Its ρ is reported in every set.
3. **Placebo cutoffs** at m = −1.0 and m = +1.0, each using only draws on its own side of 0,
   with the same bandwidth and with the jump normalised by the same gap. A STEP at a placebo
   downgrades the model to INDETERMINATE (see the rule).

## Reported, not part of the rule

- Sensitivity:
  - bandwidth 0.5 and 2.0, local linear;
  - bandwidth 1.0 and 2.0, local quadratic.
- The same estimator for `V_cons` (the perturbed model judging its own letter) and `IK` (the
  answer-blind report).
  - **`V_cons` changes the displayed letter at m = 0.** Just above 0 it judges `c`, just below
    it judges the new top letter, and both have nearly equal probability there. So a graded
    re-solver predicts little or no jump. A jump with intact above broken means the verdict
    favours the gold letter beyond its probability.
  - **`IK` is the "before" report.** A jump there would be unexpected given its registered
    near-blindness.
- Binned means of each report minus its question × cell mean, in bins of 0.1 in m on
  [−1.5, 1.5]. These are plotted in `results/exp2/figures/rdd_V_fix.png` and `rdd_IK.png`.

## What the outcomes would mean

- **SMOOTH.** `V_fix`'s intact-vs-broken separation builds up gradually with the margin; it
  does not register the flip itself. This answers addendum 6's question: `V_fix` is a graded
  readout of how `c` stands in the perturbed answer distribution.
- **STEP.** A substantial share of the separation occurs at the flip. `V_fix` responds to
  whether `c` is the top letter, beyond smooth dependence on its probability and margin. This
  is still not evidence of reading versus recomputing (see above).
- **INCONCLUSIVE / UNDETERMINED / MIXED.** Stated as such. A MIXED result is a difference
  between models, not a property of `V_fix`.

## Expectation, registered beforehand

| Outcome | Probability |
|---|---|
| SMOOTH | 45% |
| INCONCLUSIVE, UNDETERMINED or INDETERMINATE overall | 35% |
| STEP | 15% |
| MIXED | 5% |

- I expect `V_cons`'s jump to be positive in most sets (60%), because self-checking is mostly
  letter checking.
- I expect `IK`'s jump to be indistinguishable from zero in most sets (75%).

## Budget

- CPU only: one Modal function, 4 cores and 16 GiB for about 10 minutes, under $0.30.
- Total exp2 spend before this: about $15.15, against the $100 Joshua is willing to approve.
- The approved package for addenda 7–9 is about $14–19.

## Command

```bash
modal run experiments/exp2_modal.py --rdd smoke    # code path on the smoke rows; prints only
modal run experiments/exp2_modal.py --rdd all      # writes results/exp2/rdd.json and rows_*.npz
python -m experiments.exp2_rdd --from-rows         # recompute from git and compare
python -m experiments.figures rdd                  # results/exp2/figures/rdd_V_fix.png, rdd_IK.png
```

## Amendment, 2026-12-06 (after the result, following Codex's review of PR #7)

This amendment was written after the registered output (`rdd.json` at commit `8999790`) had been
seen. The rule, thresholds, bandwidths, sets, estimator and validity checks are unchanged.

1. **Bootstrap streams.**
   - **Before:** every set's bootstrap used seed 0. The pooled interval averages the per-set
     bootstrap draws index by index, and the rule above describes those draws as independent.
     With a shared seed they were not independently drawn streams.
   - **After:** each set's seed is now derived from its name (`set_seed`: the first 8 hex
     digits of the SHA-256 of "model|stage"). This is applied to every estimate in that set.
2. **Shared-question sensitivity.** Reported, not part of the rule.
   - The testable original sets share questions: the four 7B sets use the same question ids,
     and these are a subset of the 1.5B sets'.
   - So a second pooled interval resamples question ids from the union of the pooled sets
     (2,000 resamples, seed 0) and uses each sampled id, with its multiplicity, in every set
     that contains it.
   - It is classed by the same rule, for information only.
3. **Verification.** `python -m experiments.exp2_rdd --from-rows` now checks three things:
   - that `rdd.json` holds exactly the registered sets;
   - every per-set field, compared with the full recomputation;
   - the overall result and the sensitivity, also recomputed.
4. **Regenerated output.** `rdd.json` was regenerated from the committed per-row arrays with
   `python -m experiments.exp2_rdd --write-from-rows`. Those arrays are the ones the registered
   Modal run evaluated, and that run's results were reproduced from them to 1e-9 before this
   change.

**What changed in the output.**
- The pooled ρ is still +0.00 and SMOOTH.
  - Before: 90% interval [−0.140, +0.123], 95% interval [−0.168, +0.147].
  - After: 90% interval [−0.139, +0.115], 95% interval [−0.172, +0.137].
- The shared-question sensitivity gives a 90% interval of [−0.135, +0.127], also SMOOTH.
- No per-model outcome, `V_fix` verdict, sensitivity verdict, placebo verdict, bias benchmark
  verdict or `V_cons` verdict changed.
- Three descriptive `IK` verdicts changed, all on gaps whose intervals sit at or near zero:

  | Set | Before | After |
  |---|---|---|
  | `olmo2-7b-base\|test` | STEP | INDETERMINATE (95% interval for ρ now reaches −0.10) |
  | `qwen1.5b-base\|test` | UNDETERMINED | INDETERMINATE |
  | `qwen7b-instruct\|test` | INDETERMINATE | UNDETERMINED |
