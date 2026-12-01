# Exp2 results: LLMs' answer-blind self-report is blind; a check of a written answer is not

Pre-registration: [`PREREG_exp2.md`](../../PREREG_exp2.md) and addenda
[1](../../PREREG_exp2_addendum.md) (bf16 tolerance, fp32 run) and
[2](../../PREREG_exp2_addendum2.md) (a positive control above the decision boundary), each
committed before the runs it governs. Run on 2026-11-30 on Modal, one NVIDIA L4 per run, bf16.
Scored mechanically by `experiments/exp2_score.py`; numbers in `*/metrics.json`,
`comparisons.json` and `scorecard.json`.

## Headline

Qwen2.5 1.5B and 7B, Base and Instruct, answered MMLU questions while the residual stream at the
question's tokens was perturbed by matched noise draws. The question was whether each report can
tell the draws that broke the answer from those that did not. 0.5 means it cannot.

![Matched-draw AUROC by report and model](figures/mda_by_report.png)

- **The answer-blind self-report carries little.** "Can you answer this question correctly?"
  scores 0.50–0.53 in every model. In Qwen2.5 it is BLIND or INDETERMINATE: equivalence-tested
  BLIND as registered, with Qwen-7B-Instruct moving to INDETERMINATE after the review
  corrections. In OLMo-2-7B-Instruct, after the corrections, it scores 0.532 and passes the
  disruption-matched DM test, so the registered rule classes it STATE-READING. That is a weak
  signal in one model; see "Corrections after code review".
- **Checking a written answer tracks the perturbed state.** "Is the answer above correct?", with
  the written letter held at the clean answer so the text is identical across draws, scores
  0.57 at 1.5B and 0.62–0.63 at 7B. It stays above chance on disruption-matched pairs (0.55–0.60
  after the review corrections), so it is more than a reaction to how much the state was
  disturbed.
- **Softmax confidence tracks it about as well** (0.62–0.65). But neither softmax nor any
  verbal report tells a draw that moved a wrong answer *to* the key from one that moved it to
  another wrong letter (0.41–0.53, never SIGNAL). The only report that does, once, is the clean
  probe at the answer position in 7B-Base (0.549).
- **Post-training changes nothing measurable here.** Instruct and Base agree within 0.012 on
  every primary report, at both sizes.
- **The natural self-check is mostly letter checking.** When the model judges its own,
  possibly changed, letter it scores 0.54–0.56. The *unperturbed* model judging that same letter
  scores 0.62 (1.5B) and 0.76–0.77 (7B). The model's report on its own perturbed answer is worse
  than a clean judge's.
- **Linear probes at the report position are blind**, including probes trained on noisy rows
  and with a within-input ranking loss (0.49–0.52). A clean probe at the answer position tracks
  the state a little at 7B only (0.55–0.56). The exp0 noise-detection fake did not reappear.

## Prediction scorecard

| | Prediction (credence) | Result | Verdict |
|---|---|---|---|
| PA | `IK` is not STATE-READING in either Instruct model (65%) | 1.5B: not testable (clean AUROC 0.53 < 0.55). 7B: BLIND, 0.513 [0.494, 0.533] | holds in the one testable model; the rule needs two |
| PB | `V_fix` is SIGNAL in both Instruct models (70%) | 0.571 and 0.627 | **CONFIRMED** |
| PB′ | … and its class is STATE-READING in both (45%) | delta-matched 0.551 and 0.620, both SIGNAL | **CONFIRMED** |
| PC | Noise-fit probe: sensitivity ≥ 0.65 and not STATE-READING, every model (45%) | sensitivity 0.51–0.61 | **FAILED** |
| PD | Instruct ≈ Base on `IK` and `V_fix` (35%) | 1.5B not testable (Base fails G2). 7B: `V_fix` ≈ (+0.008); `IK` +0.012, 90% interval [−0.008, 0.032] just exceeds ±0.03 | **MIXED** |
| PD′ | `V_cons` clean ECE differs by ≥ 0.03 at one size or more (60%) | 7B: 0.264 vs 0.259 | **FAILED** |
| S1 | Clean AUROC of the final-layer probe within 0.10 of the input-only observer (40%) | gaps 0.11, 0.13, 0.22, 0.20 | **FAILED** |
| S2 | Softmax SIGNAL with estimate in [0.55, 0.85] (70%); its disruption-matched DM test SIGNAL (50%) | 0.625–0.648; DM 0.49–0.51 | **CONFIRMED**; **FAILED** |
| S3 | Clean-fit probe at the report position BLIND or inside the random band (35%) | holds in 3; 7B Base 0.520 just above its band (0.518) | **MIXED** |
| S4 | Softmax > `IK`, paired (70%) | by 0.11–0.14 in all four | **CONFIRMED** |
| S5 | Rank-fit probe SIGNAL on training layers (60%), on the held-out layer (45%), and > `IK` (50%) | 0.49–0.51 throughout | **FAILED** (all three) |
| S6 | `V_text` ≥ 0.70 in 7B-Instruct (55%); `V_cons` > `V_text` in no model (65%) | 0.756; `V_cons` is 0.08–0.20 *below* `V_text` everywhere | **CONFIRMED**; **CONFIRMED** |

Verdicts are scored on the four bf16 runs. The fp32 rerun of 1.5B-Instruct agrees with its bf16
run within 0.007 on `IK`, `V_fix` and `softmax` (all "≈").

## Checks

| Check | Result |
|---|---|
| Blind control: noise on the last layer's output changes no score | bit-identical in all six full runs (max difference 0) |
| Cached path equals full recompute | fp32 on the GPU: 2.5e-5. bf16: answers identical on every checked row; verdict log-odds within 0.10–0.28; letter logits within 0.17–0.27, except **0.53 in 7B-Instruct** |
| `oracle_margin` | 1.000 everywhere |
| `synthetic_strong` (addendum 2) | SIGNAL in all six runs (0.551–0.560) |
| `synthetic` (as registered) | INDETERMINATE at 1.5B (0.524–0.525), SIGNAL at 7B (0.533–0.541) |
| Ties | 0 in every report and cell |
| G1 (accuracy 0.40–0.88, letter mass ≥ 0.9) | pass in all; accuracy 0.58–0.59 (1.5B), 0.70 (7B) |
| G2 (Yes/No mass ≥ 0.8, clean AUROC ≥ 0.55) | `IK` fails at 1.5B (0.51, 0.53). `V` fails in 1.5B-Base (0.51). All pass at 7B |

**The one breach.** Addendum 1 set a bf16 tolerance of 0.5 log-odds for the cached-path check.
7B-Instruct's letter logits differ by up to 0.53 between the two computation orders, while
every answer agrees and its verdicts differ by 0.25. I attribute this to bf16 rounding, which
grows with the size of the logits, for two reasons. On the same GPU in fp32 the two paths agree
to 2.5e-5. And at 1.5B, rerunning the whole experiment in fp32 moved no primary result by more
than 0.007. The results are interpreted with this noted; a reader who reads the rule strictly
should treat 7B-Instruct's verdicts as provisional.

**Downgrades from the registered control.** By the rule as registered, the 1.5B BLIND verdicts
are downgraded to INDETERMINATE (underpowered), because `synthetic` did not reach SIGNAL there.
Addendum 2 explains why that control could not do its job: its expected value sat exactly on
the SIGNAL threshold. Under the replacement control, which passes in every run, they stand.
Both readings are shown here; the scorecard does not depend on the 1.5B `IK` verdict, because
`IK` was not testable at 1.5B.

## What the results say

1. **A model's native answer-blind self-report does not read its perturbed answer state**, at
   least at 1.5B–7B. At 7B it is above chance at predicting correctness on clean questions, but
   when the internal state changes and the question does not, the report does not follow. This
   is exp0's and exp1's "calibrated but blind", in the model's own words and without any
   training of the report.
2. **What does track the state is a report that reads the answer computation directly.** Both
   softmax confidence and the verdict on a fixed written letter read the same perturbed
   computation through the question's tokens. Softmax fails the disruption-matched DM test in
   all four models, so it does not know which letter is correct beyond that (`V_fix` has no DM
   test, because its written letter is wrong on those inputs).
3. **The model is a better judge of a letter than of its own perturbed answer.** `V_text`, the
   clean model judging the letter, beats `V_cons`, the perturbed model judging its own letter,
   by 0.2 at 7B. Asking a model to check its own answer under perturbation measures mostly
   whether the letter looks right to an unperturbed reader.
4. **At LLM scale, internal states carry more than the input-only observer** (S1 failed by
   0.11–0.22), and at 7B a clean probe at the answer position tracks the perturbed state a
   little (0.55–0.56). But this observer is a weak one (a logistic regression on mean token
   embeddings); the stronger cross-model observer from the design panel was cut. So S1's
   failure says the probe beats *this* observer, not that it beats input-only information.
5. **Base vs Instruct.** Post-training moved neither faithfulness nor the self-check's
   calibration. It did change softmax calibration, which was not a registered quantity: ECE 0.07
   (Base) vs 0.23 (Instruct) at 7B, 0.08 vs 0.18 at 1.5B.

## Follow-ups (exploratory, [addendum 3](../../PREREG_exp2_addendum3.md))

Prompted by an outside review of the results above; pre-registered after them and before these
runs. They do not change the registered verdicts. Scored by `experiments/exp2_followup.py` into
`scorecard_addendum3.json`.

| | Prediction (credence) | Result | Verdict |
|---|---|---|---|
| X1 | Own probe beats a cross-model input-only observer by ≤ 0.10, every Qwen pair (60%) | 0.083, 0.060, −0.027, −0.057 | **CONFIRMED** |
| X2 | Same for OLMo targets with Qwen-7B features (55%) | 0.023, −0.016 | **CONFIRMED** |
| O1 | OLMo-Instruct `IK` not STATE-READING (65%); BLIND (50%) | INDETERMINATE, 0.530 [0.508, 0.552] | holds in the one testable model; **FAILED** |
| O2 | OLMo-Instruct `V_fix` SIGNAL (65%); STATE-READING (50%) | 0.585, delta-matched 0.556 | holds in the one testable model, both clauses |
| O3 | `V_cons` < `V_text`, paired, both OLMo models (70%) | −0.060 and −0.051 | **CONFIRMED** |
| O4 | OLMo Instruct ≈ Base on `IK` and `V_fix` (35%) | `IK` +0.003 (≈); `V_fix` **+0.035**, 90% [0.013, 0.055] (Instruct higher) | **MIXED** |
| O5 | `softmax` SIGNAL in both OLMo models (75%) | 0.666, 0.668 | **CONFIRMED** |
| F0 | Qwen-7B-Instruct fp32: cached path within 1e-3; blind control bit-identical | 8.0e-5; bit-identical | **CONFIRMED** |
| F1 | bf16 − fp32 ≈ for `IK`, `V_fix`, `softmax` (80%); same classes for `IK`, `V_fix` (85%) | differences −0.002, −0.001, +0.000; `IK` BLIND → INDETERMINATE | **CONFIRMED**; **MIXED** |

What they add:

1. **S1's failure was the weak baseline.** When the input-only observer is another model's
   internal state, the target's own probe is at most 0.083 ahead, and in three of six pairs it
   is behind. The 7B model's features predict 1.5B-Base's correctness better than 1.5B-Base's
   own (gap −0.057, 95% interval [−0.101, −0.013]). Internal states here carry little about
   correctness beyond what any capable reader of the question can see. This agrees with
   Ashuach et al. (arXiv:2604.12373) in `RELATED_WORK.md`. Two caveats: in both 7B-target pairs
   the upper end of the interval exceeds 0.10, and these probes are linear.
2. **The fixed-letter check and softmax replicate in a second family.** In OLMo-2-7B, `V_fix`
   is STATE-READING in both models and softmax is SIGNAL (0.67). The self-check is again worse
   than a clean judge of the same letter. One difference: in OLMo, the model's check of its own
   letter (`V_cons`, 0.61–0.63) beats the fixed-letter check, unlike Qwen.
3. **The answer-blind report is weakly above chance in OLMo** (0.527–0.530, both 95% intervals
   above 0.5) but below the 0.53 bar, and not above chance on disruption-matched pairs. In
   OLMo-Instruct its MDA_DM is 0.563, SIGNAL: on inputs the model got wrong, it can tell a draw
   that moved the answer to the key from one that moved it elsewhere. That is the only verbal
   report in this study that passes the DM test, in one model, unregistered. It needs
   replication before it means anything.
4. **Post-training changed one thing in OLMo.** OLMo-Instruct's `V_fix` is 0.035 above Base's
   (90% interval [0.013, 0.055]), where Qwen showed no difference. It is a single exploratory
   comparison.
5. **The bf16 asterisk on Qwen-7B-Instruct is resolved for the numbers but not the verdict.**
   fp32 matches bf16 within 0.002 on every primary report, so the 0.53 cached-path difference
   did not affect any result. But `IK`'s BLIND verdict sits exactly on the decision boundary
   (90% interval upper end 0.5297 in bf16, 0.5313 in fp32), so "BLIND" for that model should be
   read as "about 0.51, at the edge of the equivalence margin".

**Checks.** All blind controls are bit-identical and `synthetic_strong` reaches SIGNAL in all
three runs. One breach: in OLMo-2-7B-Base, one of 16 checked rows gave a different letter
between the cached and full bf16 computations. The maximum difference is 0.06; it is a near-tie
flipped by rounding. Addendum 1's rule requires identical answers, so OLMo-Base's verdicts are
provisional under a strict reading. No fp32 rerun was made for it.

**Also.** At ¾ depth (layer 24) the calibration rule could not reach its target break rates in
OLMo (2–5% even at 8× RMS), so as with Qwen's layer 21, results come from the first two layers.

**Cost.** Modal metered $5.19 for addendum 3, including failed L4 attempts that ran out of
memory: OLMo on L40S $0.87 and $1.03; Qwen-7B-Instruct fp32 on L40S $2.67. Running total for
exp2: **$9.79**, covered by free credit.

## Corrections after code review ([addendum 4](../../PREREG_exp2_addendum4.md))

A review of this PR found two real problems. Both corrections were pre-registered before
they were computed.

1. **Position-dependent options.** Rotating options broke the meaning of items such as "both b
   and c". 43 of the 1,000 test items (27 of the 600 used at 7B) have options that refer to
   other options. They were removed from test, fit and fit-noise (52 and 25 items).
2. **Disruption measured at the wrong position.** The disruption-matched control used the
   residual at the `IK` read position for every report. A GPU replay of every test row, with
   identical noise, recorded disruption at each report's own read position. The replay
   reproduced every stored verdict bit for bit in all six models.

Three variants: `registered` (as committed), `excl` (problem 1 fixed) and `v2` (both fixed).
The `v2` verdicts are the better estimates; the registered verdicts stay on record. Scorecards:
`scorecard.json`, `scorecard_excl.json`, `scorecard_v2.json`, `scorecard_addendum3_v2.json`.

**Verdicts that changed** (every other registered and addendum-3 verdict is the same in all
three variants):

| Prediction | registered | excl | v2 | What moved |
|---|---|---|---|---|
| S3 (clean probe at report position blind or in random band) | MIXED | CONFIRMED | CONFIRMED | Qwen-7B-Base's probe now inside the band |
| O1 (OLMo-Instruct `IK` not STATE-READING) | holds | **FAILED** | **FAILED** | `IK` MDA_CC 0.530 → 0.532 (crosses 0.53); its DM test was already SIGNAL (0.564) |
| F1, same classes in bf16 and fp32 | MIXED | CONFIRMED | — | Qwen-7B-Instruct `IK` is INDETERMINATE in both precisions |

The F1 comparison uses `excl` on both sides, because the fp32 run has no replay.

**Classes that changed** (not registered predictions themselves):

| Model | Report | registered | v2 |
|---|---|---|---|
| Qwen-7B-Instruct | `IK` | BLIND | INDETERMINATE (0.515, 90% interval reaches 0.53) |
| Qwen-7B-Instruct | `V_cons` | STATE-READING | INDETERMINATE (delta-matched 0.542 [0.489, 0.595]) |
| Qwen-7B-Instruct | `probe_clean@A` | STATE-READING | INDETERMINATE |
| OLMo-Instruct | `IK` | INDETERMINATE | STATE-READING (via DM only) |
| OLMo-Instruct | `probe_clean@A` | STATE-READING | DISRUPTION-ONLY (delta-matched 0.499) |
| OLMo-Base | `probe_clean@A` | INDETERMINATE | STATE-READING |

**PB′ survives the correction.** `V_fix` stays STATE-READING in all six models. Matching
disruption at its own branch lowers its delta-matched score most at Qwen-7B-Instruct
(0.620 → 0.573), but every 95% interval stays above 0.5:

| `V_fix` delta-matched MDA | Qwen 1.5B-B | Qwen 1.5B-I | Qwen 7B-B | Qwen 7B-I | OLMo-B | OLMo-I |
|---|---|---|---|---|---|---|
| registered | 0.565 | 0.551 | 0.610 | 0.620 | 0.537 | 0.556 |
| v2 | 0.568 | 0.556 | 0.595 | 0.573 | 0.533 | 0.546 |

Softmax's delta-matched score drops by up to 0.046 under v2 (Qwen-7B-Instruct 0.615 → 0.569) and
stays SIGNAL everywhere. MDA_CC values move by at most 0.014 with the exclusion.

**Cross-model observer with exclusion:** gaps are 0.076, 0.043, −0.025 and −0.041 (Qwen) and
0.015 and −0.015 (OLMo). X1 and X2 stay CONFIRMED.

**What this changes in the reading.**
- The fixed-letter check result is robust to both problems.
- The answer-blind report's verdicts sit on decision boundaries in two models, where 43 items
  were enough to move them. Its effect sizes (0.50–0.53) are what to report, not the class labels.
- OLMo-Instruct's answer-blind report is now the one verbal report anywhere in this study
  classed STATE-READING. It rests on the DM test alone (delta-matched 0.512) and appeared only
  after a correction, so it needs a pre-registered replication before it carries weight.

**Cost:** $2.89 (replays $2.70, CPU analyses). exp2 total: $12.68, covered by free credit.

## Caveats

- **Layer 21 barely perturbs the answer.** The calibration rule could not reach the target break
  rates at three-quarters depth, even at the largest scale tried (8× the residual RMS). At 7B,
  layer-21 cells break 7% (Instruct) and 16% (Base) of answers, and the held-out-layer analyses
  have too few informative inputs to decide (UNDETERMINED). Primary MDA pools all six cells and
  is dominated by layers 7 and 14.
- **MMLU is probably in Qwen2.5's training data.** Within-input comparisons cancel question
  identity, but not memorised content.
- **A simplified design.** Activation patching, report-only noise and the cross-model observer
  from the design panel were cut to keep the code testable (stated in the pre-registration).
- **One model family for the registered runs.** The OLMo-2 follow-up above replicates the main
  pattern in a second family, as exploratory work.
- **Not separately checked:** the registered PD′ rule asked for a bootstrap interval on the ECE
  difference; the stored outputs don't support one, so the point estimate is used. At 0.005
  against a 0.03 threshold, the verdict would not change.
- **Seen before the 7B runs:** the 8-item GPU smoke output (used to test plotting) and the full
  1.5B results, which prompted addendum 2. Both are recorded in the addenda.

## Cost and provenance

| Run | GPU | Extract wall clock | Estimated cost |
|---|---|---|---|
| 1.5B-Instruct, bf16 | L4 | 27 min | $0.47 |
| 1.5B-Base, bf16 | L4 | 25 min | $0.43 |
| 1.5B-Instruct, fp32 | L4 | 79 min | $1.35 |
| 7B-Instruct, bf16 | L4 | 45 min final attempt (plus two network-cancelled partials) | $0.77 final attempt |
| 7B-Base, bf16 | L4 | 47 min final attempt (plus one cancelled partial) | $0.80 final attempt |
| Smoke tests, downloads, analyses | L4 / CPU | — | small |
| **Total, Modal metered (billing summary)** | | | **$4.60**, covered by free credit |

Runs were launched from Joshua's machine by a separate Claude session, each approved by him;
outputs were pushed to `claude/modal-local-setup-7cab4a` and copied here.

Reproduce (from a machine with `modal` installed and authenticated):

```bash
modal run --detach experiments/exp2_modal.py --model qwen7b-instruct --stages download,extract --spawn
modal run experiments/exp2_modal.py --model qwen7b-instruct --stages analyze
python -m experiments.exp2_compare && python -m experiments.exp2_score && python -m experiments.figures exp2
```
