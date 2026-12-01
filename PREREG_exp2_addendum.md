# Exp2 pre-registration addendum 1: half-precision tolerance and an fp32 robustness run

Written 2026-11-30 by Claude, after the GPU smoke test's extraction and before any full run on
a target model.

## What had been seen when this was written

The GPU smoke test (`Qwen/Qwen2.5-1.5B-Instruct`, 6 calibration, 10 fit and 8 test items, one
L4, about $0.01) completed its extraction. Its analysis did not run, because the launcher
crashed on a serialisation bug (fixed here). The only numbers seen from it are throughput
(about 4,100 tokens/s in the test stage) and the cached-path equivalence check. No matched-draw
AUROC, verdict or accuracy from a target model has been seen.

## The problem

Check 2 of `PREREG_exp2.md` required the cached path to match a full recompute within 0.05
log-odds on GPU bf16. The smoke test gave a maximum difference of 0.19 (letter logits) and 0.12
(verdict log-odds) on 2 items, with identical answers.

## Diagnosis

The same check on CPU with the 0.5B smoke model gives 2e-5 in fp32 and 0.19 / 0.16 in bf16.
The difference is therefore half-precision rounding between two orders of computation (one
forward over the whole sequence versus cached prefix plus branch). It is not a logic error.
The 0.05 threshold was a guess, and it was too tight for bf16.

## Amendments

1. **Check 2, GPU bf16.** Passes if the answer is identical on every checked row and the
   maximum log-odds difference is at most 0.5. The measured value is reported.
2. **Check 2, GPU fp32 (new).** The smoke test is repeated in fp32 on the same GPU and must
   match within 1e-3. This verifies the cached path's logic on the GPU itself.
3. **fp32 robustness run (new, exploratory).** The full `Qwen2.5-1.5B-Instruct` run is repeated
   in fp32 with the same items and noise draws. `experiments/exp2_compare.py` reports the paired
   difference in MDA_CC between bf16 and fp32 for `IK`, `V_fix` and `softmax`. If any of these
   differs under the paired rule (95% interval excluding 0), or the outcome class of `IK` or
   `V_fix` differs between the two runs, the bf16 results of all four models are flagged as
   numerically fragile in the write-up. The bf16 runs remain the confirmatory ones, as
   registered.

Nothing else changes: the blind control (rows compared within one batch) is unaffected, and
all predictions, thresholds and decision rules stand.

## Budget

The fp32 run of the 1.5B model is estimated at $1.50–2.50 (fp32 is slower on an L4). Expected
total becomes about $7.50, pessimistic about $15. The $15 ceiling stands; if the 1.5B runs
project past it, the fp32 run is dropped first and that is reported.
