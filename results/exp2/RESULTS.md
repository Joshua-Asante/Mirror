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

- **The answer-blind self-report is blind.** "Can you answer this question correctly?" scores
  0.50–0.51 in all four models, an equivalence-tested BLIND verdict, even at 7B where it does
  predict correctness on clean questions (AUROC 0.58–0.62).
- **Checking a written answer tracks the perturbed state.** "Is the answer above correct?", with
  the written letter held at the clean answer so the text is identical across draws, scores
  0.57 at 1.5B and 0.62–0.63 at 7B. It stays above chance on disruption-matched pairs, so it is
  more than a reaction to how much the state was disturbed.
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
