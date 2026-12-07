# Exp2 results: LLM self-reports predict correctness across questions, but barely track it within one

**Authorship.** Designed, coded, run and written up by AI systems (Claude, Anthropic; code
review by Codex, OpenAI), with decisions and approvals by Joshua Asante. No human outside the
project has reviewed it. Details are under "How this was made" at the end.

**Status.** All runs are complete, including the addendum-5 replication, the addendum-6 and
addendum-7 control analyses and the addendum-8 test of reading versus recomputing. This document reports the corrected analysis (`v2`, addendum 4)
as primary and keeps every registered verdict on record beside it. Nothing here has been
reviewed by anyone outside the project except the code review of PR #4.

**Pre-registration**, each committed before the runs it governs (see Provenance):
- [`PREREG_exp2.md`](../../PREREG_exp2.md): design, predictions, decision rules.
- [Addendum 1](../../PREREG_exp2_addendum.md): bf16 tolerance; fp32 robustness run.
- [Addendum 2](../../PREREG_exp2_addendum2.md): a positive control placed above the decision boundary.
- [Addendum 3](../../PREREG_exp2_addendum3.md): cross-model observer; OLMo-2 replication; 7B in fp32.
- [Addendum 4](../../PREREG_exp2_addendum4.md): two corrections from code review.
- [Addendum 5](../../PREREG_exp2_addendum5.md): replication of OLMo-2-7B-Instruct's `IK` result on
  fresh questions. Outcome: NOT REPLICATED.
- [Addendum 6](../../PREREG_exp2_addendum6.md): does `V_fix` register the flip itself, or is it
  a graded readout of how the displayed letter stands in the perturbed answer distribution?
  Outcome: INCONCLUSIVE. No model met ADDS SIGNAL, two of five met GRADED READOUT, and three
  remained inconclusive.
- [Addendum 7](../../PREREG_exp2_addendum7.md): the same question as a discontinuity test at
  the flip, using every draw near it. Outcome: SMOOTH, pooled over five models (mean ρ +0.00,
  90% interval −0.14 to +0.12). Only one model is SMOOTH on its own; four are INDETERMINATE.
- [Addendum 8](../../PREREG_exp2_addendum8.md): does `V_fix` read the state where the answer
  was computed, or recompute it from the question? Noise only at the answer-read position, the
  question clean. Outcome: INCONCLUSIVE. No model READS; two are NOT READ and three are
  INDETERMINATE, with `V_fix` within about 0.02 of chance in every model.
- [Addendum 9](../../PREREG_exp2_addendum9.md): the three Instruct models in their own chat
  templates, compared with the plain format question by question. `IK` (primary): INCONCLUSIVE.
  Only one model could be counted. In chat `IK` is 0.522–0.527 in all three, within about 0.01
  of plain: below the 0.53 SIGNAL cutoff, though each 95% interval excludes chance. `V_fix`:
  FORMAT-ROBUST under revision 2 of the rule, by a vote over two models. Revision 2 was
  committed after the GPU runs launched and before any output was seen; it excluded Qwen-7B
  Instruct on the cached-path check. Under the rule in force at launch the same data give
  INCONCLUSIVE, because that model's `V_fix` was 0.044 higher in chat (HIGHER).

**Models.** Qwen2.5-1.5B and Qwen2.5-7B (Base and Instruct) are the registered models.
OLMo-2-1124-7B (Base and Instruct) is a pre-registered follow-up.

**Data.** MMLU test questions in a fixed few-shot text format, the same for every model.

## What was measured

Each model answers a four-option MMLU question. The residual stream at the question's tokens is
then perturbed with 8 independent Gaussian noise draws at the same layer and scale. Some draws
leave the answer correct and some break it. For each report we ask whether it scores the intact
draws above the broken ones *for the same question*. This is the **matched-draw AUROC** (MDA):
0.5 means the report cannot tell them apart.

Reports:
- **`IK`:** "Can you answer this question correctly?" P(Yes), asked without any answer in view.
- **`V_fix`:** "Is the answer above correct?" with the written letter held at the model's clean
  answer, so the text is identical across draws.
- **`V_cons`:** the same check on the row's own, possibly changed, letter.
- **`V_text`:** a control: the *unperturbed* model judging that same letter.
- **softmax:** the model's maximum probability over the four letters.
- **Linear probes** on the residual stream at the report and answer positions: clean-fit,
  noise-fit and rank-fit.

`IK` and `V` are P(IK)- and P(True)-style prompts adapted from Kadavath et al. (2022).

## Headline (corrected analysis)

**Lead finding: before and after the answer.** Asked *before* answering ("Can you answer this
question correctly?"), the models' self-report barely registers whether a perturbation of their
internal state broke their answer. Asked *after*, to check a written answer ("Is the answer above
correct?"), it does, modestly, in every model where it can be tested, across two model families.

| | Before answering: `IK` | After, checking a written answer: `V_fix` |
|---|---|---|
| Within a question (matched-draw AUROC) | 0.50–0.53 in every model | 0.55–0.63; STATE-READING in all 5 testable models |
| Survives matching draws on disruption at its own read position | no reproducible evidence (one boundary case did not replicate) | yes: 0.53–0.60, every 95% interval above 0.5 |
| Across questions (clean AUROC, 7B) | 0.56–0.67: weakly calibrated | 0.65–0.73 (`V_cons`, same prompt) |

The one apparent exception on the "before" side, OLMo-2-7B-Instruct's `IK`, did not
replicate. It was formally classed STATE-READING at 0.532 on a boundary margin. The
pre-registered replication on 951 fresh questions ([addendum 5](../../PREREG_exp2_addendum5.md))
found it BLIND: 0.517, 95% interval [0.501, 0.533], with DM 0.497. On the same fresh questions,
`V_fix` was again STATE-READING in both OLMo models (0.571 Instruct, 0.542 Base).

![Matched-draw AUROC by report, six models](figures/mda_by_report_v2.png)

1. **Before answering: the answer-blind self-report carries almost nothing within a question.**
   `IK` scores 0.50–0.53 in every model.
   - At 1.5B it is not testable: it fails gate G2, because it doesn't predict correctness even
     across questions (clean AUROC 0.50–0.52).
   - In Qwen2.5-7B it is BLIND (Base), or INDETERMINATE at 0.515 (Instruct).
   - In OLMo-2-7B it is INDETERMINATE at 0.527 (Base) and formally STATE-READING at 0.532
     (Instruct). The latter rested on a 0.002 move past the threshold and on the DM test alone,
     and did not replicate on fresh questions (BLIND, 0.517; see "Replication").

   The same report predicts correctness *across* questions at 7B (clean AUROC 0.56–0.67). So it
   is calibrated across questions and near-blind within one.
2. **After the answer: checking a written answer does track the perturbed state.** `V_fix`
   scores 0.57 at 1.5B, 0.62–0.63 at Qwen-7B and 0.55–0.59 at OLMo-7B.
   - It is classed STATE-READING in every model where it is testable (five of six; 1.5B-Base
     fails G2).
   - It stays above chance on pairs matched for disruption at its own read position (0.53–0.60,
     every 95% interval above 0.5).
   - `V_fix` sees both the perturbed question and the position where the answer distribution
     was computed. Addendum 8 perturbed only that position, with the question clean. `V_fix`
     then tracked the break barely or not at all (0.49–0.52; no model READS, two NOT READ, three
     INDETERMINATE; outcome INCONCLUSIVE). So this test gives no evidence that it reads the
     answer-time state, though in the three unresolved models a small effect is not ruled out.
     It may recompute from the question, or read the position below the noised layer. The contrast with ITEM noise is descriptive, since the two perturbations
     differ (see "Does the fixed-letter check read the answer-time state, or recompute
     it?").
   - Whether it registers the flip itself, or is a graded readout of how the displayed letter
     stands in the perturbed answer distribution (its probability or its margin), is
     unresolved. A pre-registered test of this (addendum 6) came out INCONCLUSIVE: no model met
     its bar for added signal, two of the five testable models met its bar for a graded
     readout, and three remained inconclusive (see "Does the fixed-letter check register the
     flip itself, or a graded quantity?").
   - Addendum 7 asked the same question with every draw near the flip. Its pooled outcome is
     SMOOTH: averaged over the five testable models, `V_fix` changes smoothly through the
     flip, with no step (mean ρ +0.00, 90% interval −0.14 to +0.12). Individually, only
     Qwen-7B Base is SMOOTH; the other four are INDETERMINATE (see "Does the fixed-letter check
     jump where the answer flips?").
3. **Softmax confidence tracks it about as well** (0.62–0.67). Softmax is read directly off
   the perturbed answer distribution; `V_fix` is a separate judgement made with that
   distribution's position in its context (point 2).
4. **Secondary finding: self-checking is mostly letter checking.** In every model, the perturbed model judging its
   own letter (`V_cons`) does worse than the unperturbed model judging that same letter
   (`V_text`): by 0.06–0.08, and by 0.20 at Qwen-7B. Addendum 7 adds a related
   descriptive result. Where the perturbed model's top letter switches between two nearly
   equally probable letters, its check on its own letter jumps in seven of eight sets, scoring
   the gold letter above the equally probable wrong one. The source of that difference is
   unresolved.
5. **Linear probes on the residual stream are blind or nearly so** (0.49–0.52 at the report
   position), including probes trained on noisy rows and with a within-question ranking loss.
   The "noise-detection fake" seen in the toy models did not appear: the noise-fit probe's
   naive sensitivity stayed at 0.51–0.61, below the predicted 0.65.
6. **Post-training changes little, with one exception.** In Qwen2.5, Instruct ≈ Base within
   ±0.03 for `V_fix` and softmax at both sizes, and for `IK` at 1.5B (not testable there). At
   7B, `IK`'s difference is unresolved: +0.014, 90% interval [−0.006, 0.035]. In OLMo-2,
   Instruct's `V_fix` is higher by 0.043 (95% interval [0.019, 0.067]); that is a single
   exploratory comparison.

![Paired differences with 95% intervals](figures/paired_differences_v2.png)

## Matched-draw AUROC, corrected analysis

MDA on clean-correct questions, with 95% bootstrap intervals over questions and the class under
the registered rules. **n/t** marks a report that failed its gate (G2) in that model, so its
class is not interpreted.

| Report | Qwen 1.5B | Qwen 1.5B-I | Qwen 7B | Qwen 7B-I | OLMo 7B | OLMo 7B-I |
|---|---|---|---|---|---|---|
| `IK` | 0.510 n/t | 0.514 n/t | 0.500 BLIND | 0.515 INDET. | 0.527 INDET. | 0.532 STATE-R.* |
| `V_fix` | 0.571 n/t | 0.574 STATE-R. | 0.620 STATE-R. | 0.628 STATE-R. | 0.549 STATE-R. | 0.592 STATE-R. |
| `V_cons` | 0.549 n/t | 0.550 STATE-R. | 0.564 STATE-R. | 0.561 INDET. | 0.609 STATE-R. | 0.641 STATE-R. |
| `V_text` (control) | 0.628 | 0.628 | 0.773 | 0.761 | 0.665 | 0.701 |
| softmax | 0.635 STATE-R. | 0.647 STATE-R. | 0.626 STATE-R. | 0.624 STATE-R. | 0.667 STATE-R. | 0.669 STATE-R. |
| probe, report position, clean-fit | 0.511 BLIND | 0.509 BLIND | 0.519 INDET. | 0.516 INDET. | 0.512 BLIND | 0.506 BLIND |
| probe, answer position, clean-fit | 0.526 INDET. | 0.513 BLIND | 0.555 STATE-R. | 0.544 INDET. | 0.541 STATE-R. | 0.550 DISR.-ONLY |
| probe, noise-fit | 0.496 BLIND | 0.518 BLIND | 0.506 BLIND | 0.493 BLIND | 0.497 BLIND | 0.514 INDET. |
| probe, rank-fit | 0.491 BLIND | 0.503 BLIND | 0.502 BLIND | 0.504 BLIND | 0.500 BLIND | 0.500 BLIND |
| random directions (95% range) | 0.480–0.516 | 0.476–0.523 | 0.481–0.519 | 0.472–0.529 | 0.478–0.519 | 0.467–0.523 |
| clean accuracy, n questions | 0.575, 957 | 0.580, 957 | 0.696, 573 | 0.698, 573 | 0.611, 573 | 0.578, 573 |

\* Formally classed STATE-READING through the DM test alone (0.564); its disruption-matched
MDA is 0.512 (INDETERMINATE). Did not replicate on fresh questions (addendum 5: BLIND, 0.517).

Intervals and every secondary statistic are in `*/metrics_v2.json`.

## Prediction scorecard

Columns: **registered** (as pre-registered), **excl** (position-dependent questions removed),
**v2** (excl plus disruption matched at each report's own read position). The v2 column is the
better estimate; the registered column is the record. Scored by `experiments/exp2_score.py`
and `experiments/exp2_followup.py`.

| | Prediction (credence) | registered | excl | v2 |
|---|---|---|---|---|
| PA | `IK` not STATE-READING in either Instruct model (65%) | holds in the one testable model (7B-I) | same | same |
| PB | `V_fix` SIGNAL in both Instruct models (70%) | CONFIRMED | CONFIRMED | CONFIRMED |
| PB′ | … and STATE-READING (45%) | CONFIRMED | CONFIRMED | CONFIRMED |
| PC | Noise-fit probe: sensitivity ≥ 0.65 and not STATE-READING (45%) | FAILED | FAILED | FAILED |
| PD | Instruct ≈ Base on `IK`, `V_fix` (35%) | MIXED (7B: `V_fix` ≈; `IK` unresolved) | MIXED | MIXED |
| PD′ | `V_cons` clean ECE differs ≥ 0.03 (60%) | FAILED | FAILED | FAILED |
| S1 | Final probe within 0.10 of the input-only observer (40%) | FAILED | FAILED | FAILED |
| S2 | softmax SIGNAL in [0.55, 0.85] (70%); its DM SIGNAL (50%) | CONFIRMED; FAILED | same | same |
| S3 | Clean probe at report position BLIND or in random band (35%) | MIXED | CONFIRMED† | CONFIRMED† |
| S4 | softmax > `IK` (70%) | CONFIRMED (7B only; `IK` n/t at 1.5B) | same | same |
| S5 | Rank-fit probe SIGNAL on training layers (60%), held-out layer (45%), > `IK` (50%) | FAILED ×3 | same | same |
| S6 | `V_text` ≥ 0.70 at 7B-I (55%); `V_cons` > `V_text` in no model (65%) | CONFIRMED; CONFIRMED | same | same |
| X1 | Own probe ≤ 0.10 ahead of a cross-model observer, Qwen (60%) | CONFIRMED | CONFIRMED | CONFIRMED |
| X2 | Same for OLMo (55%) | CONFIRMED | CONFIRMED | CONFIRMED |
| O1 | OLMo-I `IK` not STATE-READING (65%); BLIND (50%) | holds; FAILED | **FAILED**†; FAILED | **FAILED**†; FAILED |
| O2 | OLMo-I `V_fix` SIGNAL (65%); STATE-READING (50%) | holds; holds | same | same |
| O3 | `V_cons` < `V_text`, both OLMo models (70%) | CONFIRMED | CONFIRMED | CONFIRMED |
| O4 | OLMo Instruct ≈ Base on `IK`, `V_fix` (35%) | MIXED (`V_fix` +0.035) | MIXED | MIXED (`V_fix` +0.043) |
| O5 | softmax SIGNAL, both OLMo models (75%) | CONFIRMED | CONFIRMED | CONFIRMED |
| F0 | Qwen-7B-I fp32 matches its cached path within 1e-3 | CONFIRMED (8e-5) | — | — |
| F1 | bf16 ≈ fp32 (80%); same classes (85%) | CONFIRMED; MIXED | CONFIRMED; CONFIRMED | (fp32 has no replay; excl used) |

† A flip that rests on a margin of 0.002 or less; see the next section.

**Addendum 5 (replication, pre-registered rule):** OLMo-2-7B-Instruct `IK` on 951 fresh
questions: **NOT REPLICATED** (BLIND, 0.517 [0.501, 0.533], DM 0.497 [0.469, 0.527]). My
pre-registered expectation was 45% for this outcome. Details are under "Replication".

"Holds in the one testable model" means the registered rule, which needs two testable models,
cannot confirm it.

## Fragile verdicts

Several class labels sit on decision boundaries. Report the effect sizes; don't lean on these
labels.

- **Qwen-7B-Instruct `IK`, registered "BLIND".** The BLIND rule needs the 90% interval to lie
  inside [0.47, 0.53]. Its upper end is 0.5297, so the label holds under only 14 of 30 bootstrap
  seeds. The estimate is 0.513–0.515 in every variant and precision.
- **OLMo-2-7B-Instruct `IK`, v2 "STATE-READING" (O1 flip). Did not replicate
  ([addendum 5](../../PREREG_exp2_addendum5.md)).**
  - Removing 27 questions moved MDA from 0.530 to 0.532, past the 0.53 bar. The class then
    follows from its DM test (0.564, SIGNAL), not from disruption matching (0.512).
  - It is a single model and a single unregistered DM hit, among dozens of cells, and DM is an
    imperfect control (next item).
  - The O1 verdict is reported as scored. On 951 fresh questions the same report was BLIND
    (0.517, DM 0.497), so it is not evidence that any answer-blind self-report reads its state.
- **S3 flip.** Qwen-7B-Base's clean report-position probe (0.519) lies inside the random band by
  0.0002 under excl, and 0.002 outside it as registered.
- **The DM test does not fully control for disruption.** `neg_KL`, a pure measure of how far
  the answer distribution moved, passes it in two Qwen models (0.533 at 1.5B-Base, 0.569 at
  7B-Base). A report passing DM is therefore not proof of reading correctness rather than
  disruption. This weakens every STATE-READING label that rests on DM, including O1's.

## Replication (addendum 5)

**What was replicated.** OLMo-2-7B-Instruct's answer-blind report, the only one formally classed
STATE-READING. It was rerun on questions ranked 1000–1999 in the test pool, which no model had
seen in this study; 49 position-dependent questions were removed, leaving 951. OLMo-2-7B Base
was the contrast. The noise design and scales were unchanged.

| Fresh questions (n = 951) | `IK` MDA_CC [95%] | disruption-matched | DM [95%] | class | clean AUROC | `V_fix` | softmax |
|---|---|---|---|---|---|---|---|
| OLMo-2-7B-Instruct | 0.517 [0.501, 0.533] | 0.505 | 0.497 [0.469, 0.527] | **BLIND** | 0.651 | 0.571 STATE-R. | 0.670 STATE-R. |
| OLMo-2-7B (Base) | 0.508 [0.493, 0.524] | 0.507 | 0.497 [0.466, 0.530] | BLIND | 0.569 | 0.542 STATE-R. | 0.670 STATE-R. |

- **Outcome:** NOT REPLICATED, by the rule fixed in advance. MDA_CC is BLIND, and DM, which
  carried the original class, is at chance.
- **Instruct − Base:** +0.008 for `IK` MDA_CC (95% [−0.012, 0.028], ≈), and 0.000 for DM (95%
  [−0.041, 0.042], unresolved).
- **Checks:** both runs pass (blind control bit-identical, `oracle_margin` 1.0,
  `synthetic_strong` SIGNAL).

As the addendum notes, this does not exclude a true effect near 0.517: the interval reaches
0.533. What it shows is that the STATE-READING class, and the DM result behind it, did not
reproduce. The before/after contrast holds on the fresh questions too: the fixed-letter check
is state-reading in both models and the answer-blind report is blind in both.

## Does the fixed-letter check register the flip itself, or a graded quantity? (addendum 6)

**Why.** A review of the forum draft (Gemini, relayed by Joshua) pointed out that with the
letter fixed, `V_fix` may only reflect whether the displayed letter still agrees with what the
perturbed model would now answer. On a clean-correct question that agreement *is* the outcome:
a draw is broken exactly when the top letter is no longer the displayed one. So the test asks a
narrower question. Among draws that give the displayed letter `c` the same probability `p(c)`,
does `V_fix` still score the intact draw above the broken one?

**How.** No new model runs. Pairs of an intact and a broken draw were kept when their
`log p(c)` differed by at most 0.10. `V_fix` was compared with three reference reports built
from the same rows, each with noise set so that it is as accurate overall as `V_fix`: a reader
of `p(c)`, a reader of the margin of `c` over the best other letter, and a reader of the
outcome itself. On synthetic data the first two score about 0.50–0.53 on matched pairs and the
outcome reader keeps its full accuracy.

**Rule, fixed in advance.** Per model: ADDS SIGNAL if `V_fix` is SIGNAL on matched pairs and
above the p(c) reader; GRADED READOUT if it is not SIGNAL and its 95% interval is below the
outcome reader; otherwise INCONCLUSIVE. Overall: three of the testable models must agree.

| Model | `V_fix`, all pairs | `V_fix`, matched on p(c) [95%] | Questions / pairs kept | References matched: p(c), margin, outcome | `V_fix` − outcome reader [95%] | Outcome |
|---|---|---|---|---|---|---|
| Qwen 1.5B | 0.571 | 0.508 [0.472, 0.544] | 299 / 1,061 | 0.500, 0.516, 0.569 | −0.061 [−0.097, −0.025] | n/t (fails G2) |
| Qwen 1.5B-I | 0.574 | 0.457 [0.410, 0.507] | 191 / 407 | 0.486, 0.497, 0.560 | −0.103 [−0.151, −0.051] | **GRADED READOUT** |
| Qwen 7B | 0.620 | 0.487 [0.431, 0.541] | 151 / 519 | 0.504, 0.521, 0.614 | −0.126 [−0.181, −0.075] | **GRADED READOUT** |
| Qwen 7B-I | 0.628 | 0.500 (no interval) | 25 / 64 | 0.485, 0.488, 0.613 | −0.113 [−0.238, −0.023] | INCONCLUSIVE: too few pairs |
| OLMo 7B | 0.549 | 0.506 [0.450, 0.557] | 131 / 616 | 0.498, 0.507, 0.550 | −0.043 [−0.100, 0.010] | INCONCLUSIVE |
| OLMo 7B-I | 0.592 | 0.500 (no interval) | 58 / 154 | 0.509, 0.517, 0.596 | −0.096 [−0.211, 0.010] | INCONCLUSIVE: too few pairs |
| *Fresh questions:* OLMo 7B | 0.542 | 0.531 [0.491, 0.569] | 220 / 993 | 0.509, 0.515, 0.544 | −0.013 [−0.053, 0.024] | INCONCLUSIVE |
| *Fresh questions:* OLMo 7B-I | 0.571 | 0.451 [0.373, 0.528] | 111 / 275 | 0.510, 0.515, 0.570 | −0.119 [−0.201, −0.042] | **GRADED READOUT** |

- **Overall outcome: INCONCLUSIVE.** Of the five testable models, none met ADDS SIGNAL, two
  met GRADED READOUT, and three remained inconclusive. The rule needed three to agree.
- **The three inconclusive models.**
  - Qwen-7B-Instruct and OLMo-7B-Instruct had 25 and 58 informative questions, below the
    minimum of 100. Their point estimates have no interval and decide nothing.
  - In OLMo-7B Base, `V_fix` is too weak overall (0.549) to be told apart from the outcome
    reader: the interval for the difference includes zero.
- **`V_fix` was not SIGNAL on matched pairs in any set.** Its point estimates are 0.46–0.51
  on the original sets and 0.53 and 0.45 on the fresh OLMo questions. This is the absence of a
  positive result, not evidence of no effect. Every one of these matched verdicts is
  INDETERMINATE or UNDETERMINED, and the intervals still allow above-chance discrimination:
  Qwen-7B Base's runs from 0.431 to 0.541.
- **What GRADED READOUT does show.** In the two original models that met it (Qwen-1.5B-Instruct
  and Qwen-7B Base), `V_fix` scored below the calibrated outcome reader on matched pairs, by
  0.103 [0.051, 0.151] and 0.126 [0.075, 0.181]. That is a comparison with one reference, not
  a finding that `V_fix` carries no signal there.
  - **The outcome reader has the same expected accuracy on matched and unmatched pairs.**
    Without noise, its intact-minus-broken difference is exactly 1 on every pair, and its noise
    was set to match `V_fix`'s unmatched accuracy. With noise, its observed scores differ
    slightly (0.569 matched against 0.571 unmatched in Qwen-1.5B, for example).
  - So "below the outcome reader" means that, on pairs matched on p(c), `V_fix` scores below a
    reference that keeps `V_fix`'s unmatched accuracy in expectation. The registered interval is
    for that comparison. It is not a paired interval for `V_fix`'s own matched-minus-unmatched
    change.
  - Matching on p(c) also nearly matches the displayed letter's margin (next point), which is
    why the margin reader falls to 0.49–0.52 as well. So the test separates a report that
    registers the flip itself from a graded reader of either kind. It does not separate a p(c)
    reader from a margin reader. GRADED READOUT means "behaves like a graded reader, not a flip
    detector".
- **What the kept pairs are.** Only 0.7–7% of pairs were kept. Matching guarantees that the
  two draws give the displayed letter a similar probability, and nothing more: a draw can keep
  `c` at 0.40 whether `c` leads at (0.40, 0.20, 0.20, 0.20) or trails at (0.40, 0.58, 0.01,
  0.01). The analysis reports the displayed letter's margin: the absolute difference in
  log-probability between `c` and the best other letter. This is not the gap between the top
  two letters, because on a broken draw `c` can rank third or fourth. Across the eight sets
  the margin has a median of 0.07–0.14 and a 90th percentile of 0.20–0.39, and in 52–81% of
  kept pairs both draws have a margin of at most 0.25. So in most kept pairs, but not all,
  `c` is close to its strongest competitor.
- **Checks.** All three validity checks pass in all eight sets.
  - `oracle_margin` scores exactly 1.0 on the kept pairs.
  - The unmatched `V_fix` MDA_CC reproduces the value in the committed metrics, read from git.
  - Every reference reaches `V_fix`'s unmatched accuracy, to within 0.00001.
- **Regenerated after review.** The last two checks were tightened or added after Codex's
  review of PR #6, with the kept-pair margins (see the amendments at the end of the addendum).
  The output was regenerated twice; every number it shares with the first run is identical.
- **Sensitivity, not the registered rule.** With the tolerance widened to 0.25, the same rule
  gives GRADED READOUT in four of the five testable models and in fresh OLMo-Instruct.
  Qwen-7B-Instruct still has too few questions (55).

**Does it read only p(c), or the competing letter too?** Descriptive, with no decision rule.
Within each cell, `V_fix` was regressed on `log p(c)` and on the log-probability of the best
other letter. The weight is the second coefficient relative to the first, sign flipped: about
0 for a reader of `p(c)` alone, about 1 for a reader of the margin.

| Model | Coefficient on log p(c) | Coefficient on log p(best other) [95%] | Competitor weight [95%] |
|---|---|---|---|
| Qwen 1.5B | 0.089 | −0.012 [−0.021, −0.004] | 0.13 [0.04, 0.26] |
| Qwen 1.5B-I | 0.102 | −0.039 [−0.053, −0.027] | 0.38 [0.24, 0.59] |
| Qwen 7B | 0.086 | −0.034 [−0.040, −0.029] | 0.40 [0.32, 0.51] |
| Qwen 7B-I | 0.072 | −0.150 [−0.165, −0.133] | 2.07 [1.43, 3.33] |
| OLMo 7B | 0.020 | −0.017 [−0.023, −0.011] | 0.86 [0.40, 1.97] |
| OLMo 7B-I | 0.022 | −0.054 [−0.062, −0.046] | 2.43 [1.25, 10.18] |
| *Fresh:* OLMo 7B | 0.020 | −0.014 [−0.020, −0.009] | 0.74 [0.34, 1.65] |
| *Fresh:* OLMo 7B-I | 0.011 | −0.055 [−0.061, −0.049] | unstable (first coefficient near zero) |

- **An association with the competing letter in every set.** The coefficient on the best
  other letter is negative, with an interval that excludes zero, in all eight sets. It stays so
  under the second adjustment, which adds a quadratic term in `log p(c)`.
- **This is an association, not a mechanism.** A nonlinear response to `p(c)` alone could
  leave residuals that correlate with the strongest competitor, even after the quadratic
  adjustment. So the regression does not establish that `V_fix` reads the competing letter.
- **In the two 7B Instruct models** the coefficient on the best other letter is larger in
  size than the one on `log p(c)`. The ratio is unreliable where the first coefficient is near
  zero, so read the coefficients.
- **The regression behaves as designed on the references.** On each model's own rows it
  returns −0.08 to 0.09 for the p(c) reader and 0.75 to 1.29 for the margin reader. One p(c)
  reader interval narrowly excludes zero (Qwen-7B Base, −0.05 [−0.10, −0.01]), in the opposite
  direction to the association reported here.

**Also reported.**
- `log p(c)` itself scores 0.71–0.80 on the kept pairs: inside the window the intact draw still
  tends to have the slightly higher probability. The calibrated p(c) reader, with `V_fix`'s
  accuracy, stays at 0.49–0.51, so this does not leak into the comparison.
- `V_cons` (the model judging its own, possibly changed, letter), matched on the probability of
  the letter it is shown, stays SIGNAL in every set (0.54–0.63), close to its unmatched value.
  That is expected: on a broken draw it is shown a different letter. It fits the finding that
  self-checking is mostly letter checking.

**What this changes in the reading.**
- **The registered verdicts are unchanged.** `V_fix` still tracks the perturbed state within a
  question, and is still classed STATE-READING.
- **The question this addendum asked is not settled.** Its registered outcome is
  INCONCLUSIVE. No model met ADDS SIGNAL. Two of five met GRADED READOUT. Three remained
  inconclusive: two for lack of informative questions, one because `V_fix` could not be told
  apart from the outcome reader.
- **What can be said.** This analysis gives no support for the claim that `V_fix` registers
  the break beyond a graded readout of how the displayed letter stands in the perturbed answer distribution (its probability or its margin). It also does not establish, across models, that `V_fix` is only such a
  readout. Addendum 7 asked the same question with every draw near the flip; its pooled
  outcome is SMOOTH (next section).
- **The competitor association is provisional**, for the reason given above.
- **For any write-up.** Say that the "after" report tracks the perturbed state within a
  question, and that whether it registers the flip itself or is a graded readout of how the displayed letter stands in the perturbed answer distribution (its probability or its margin) is unresolved. Do not
  describe it as shown to be a confidence readout.
- My expectation, registered beforehand, was GRADED READOUT 50%, INCONCLUSIVE 35%, ADDS
  SIGNAL 15%, and a positive competitor weight in most models (60%).

## Does the fixed-letter check jump where the answer flips? (addendum 7)

**Why.** Addendum 6 could not say whether `V_fix` registers the flip itself, or is a graded
readout of how the displayed letter stands in the perturbed answer distribution. Matching kept
only 0.7–7% of pairs. This test asks the same question with every draw near the flip.

**How.**
- **The cutoff.** On a clean-correct question with clean letter `c`, a draw is broken exactly
  when `c`'s margin, m = log p(c) − log p(best other letter), falls below 0. A report that
  registers the flip jumps at m = 0. A report that depends smoothly on the answer distribution
  does not.
- **The estimate.** A regression discontinuity:
  - local linear on each side, triangular kernel, bandwidth 1.0 nat of margin;
  - question × cell fixed effects, so the comparison is within question, as for MDA_CC;
  - a bootstrap over questions.
- **The statistic.** ρ is the jump divided by `V_fix`'s overall intact-minus-broken gap: about
  1 for a flip detector, about 0 for a graded reader.
- **The data.** The rows already extracted; no new model runs. The per-row arrays are now in
  git (`results/exp2/<model>/rows_<stage>.npz`), and the analysis recomputes from them on a
  second machine to within 1e-9.

**Rule, fixed in advance.**
- Per model:
  - STEP if ρ ≥ 0.25 and its 95% interval is above 0;
  - SMOOTH if its 90% interval is inside ±0.25;
  - otherwise INDETERMINATE.
- Overall: the same rule applied to the mean ρ of the five testable models. The overall
  outcome is MIXED if one model is STEP and another SMOOTH.

| Model | Jump τ [95%] | Gap | ρ [90%] | Questions near the flip | Outcome |
|---|---|---|---|---|---|
| Qwen 1.5B | +0.000 [−0.012, +0.013] | 0.056 | +0.00 [−0.19, +0.19] | 445 | n/t (fails G2) |
| Qwen 1.5B-I | −0.013 [−0.041, +0.014] | 0.132 | −0.10 [−0.28, +0.07] | 409 | INDETERMINATE |
| Qwen 7B | −0.004 [−0.018, +0.010] | 0.080 | −0.05 [−0.20, +0.09] | 289 | **SMOOTH** |
| Qwen 7B-I | −0.164 [−0.420, +0.055] | 0.700 | −0.23 [−0.54, +0.03] | 152 | INDETERMINATE |
| OLMo 7B | +0.008 [−0.003, +0.018] | 0.019 | +0.41 [−0.09, +0.81] | 237 | INDETERMINATE |
| OLMo 7B-I | −0.002 [−0.044, +0.037] | 0.117 | −0.02 [−0.33, +0.26] | 163 | INDETERMINATE |
| *Fresh questions:* OLMo 7B | +0.002 [−0.007, +0.012] | 0.015 | +0.14 [−0.40, +0.58] | 384 | INDETERMINATE |
| *Fresh questions:* OLMo 7B-I | −0.032 [−0.062, −0.003] | 0.091 | −0.35 [−0.66, −0.09] | 321 | INDETERMINATE |

τ and the gap are in `V_fix`'s own units (Yes − No log-odds). The intervals are from the
amended bootstrap (separate random streams per set; see the amendment at the end of addendum 7).
No verdict in this table changed with the amendment.

![V_fix around the flip](figures/rdd_V_fix.png)

- **Overall outcome: SMOOTH.** The mean ρ over the five testable models is +0.00: 90% interval
  [−0.14, +0.12], 95% interval [−0.17, +0.14].
  - **Shared questions.** The five sets share questions: the four 7B sets use the same ones,
    and those are also in the 1.5B set. A sensitivity check resamples question ids jointly
    across sets (721 distinct questions). It gives a 90% interval of [−0.13, +0.13], also
    SMOOTH.
- **This is a pooled result, not five agreeing models.**
  - Only Qwen-7B Base is SMOOTH on its own. The other four are INDETERMINATE: each misses the
    two-sided equivalence criterion (90% interval inside ±0.25). They miss it in different
    directions:
    - The two Qwen Instruct models miss on the negative side. Their 90% intervals reach −0.28
      and −0.54, but their 95% upper bounds (+0.10 for 1.5B, +0.08 for 7B) exclude a positive
      step of +0.25.
    - Only the two OLMo models still allow a positive step of +0.25. Their 95% upper bounds are
      +0.90 for Base and +0.31 for Instruct.
  - The individual estimates point both ways. OLMo-7B Base is +0.41 (95% interval −0.22 to
    +0.90), on a very small gap of 0.019 log-odds. Qwen-7B-Instruct is −0.23 (95% interval −0.60
    to +0.08). The pooled mean near zero partly reflects these two cancelling.
  - What the pooled result supports: averaged over these models, little of `V_fix`'s
    separation happens at the flip. A step larger than about 0.15 of the gap is excluded at 95%
    on average, not in each model.
- **Positive steps are not ruled out in the OLMo models.**
  - OLMo-7B Base has a positive point estimate in every reported variant (+0.32 to +0.57),
    and is INDETERMINATE in each.
  - OLMo-7B-Instruct's 95% interval reaches +0.31, above the 0.25 threshold. The Qwen
    intervals (testable models) allow positive steps only below +0.25 (95% upper bounds +0.08
    to +0.12).
- **One negative jump, outside the rule.** On the fresh questions, OLMo-7B-Instruct has
  ρ = −0.35, with a 95% interval of −0.72 to −0.03. That is a jump in the opposite direction to
  a flip detector: `V_fix` is slightly higher just below the flip than just above it. It is
  not counted, as for addendum 6, and it does not replicate the original OLMo-7B-Instruct set
  (−0.02).
- **Checks.** All validity checks pass in all eight sets.
  - Mechanical checks: the outcome itself gives ρ = 1 and the margin gives τ = 0.
  - `m > 0` agrees with the argmax on every draw.
  - The bias benchmark, `log p(c)` (smooth but nonlinear in m), gives ρ between −0.01 and +0.01.
  - No placebo cutoff is STEP.
- **Sensitivity** (bandwidth 0.5 and 2.0, local quadratic at 1.0 and 2.0): no variant is STEP
  in any set. Several are SMOOTH at bandwidth 2.0.

**The model judging its own letter does jump.** Descriptive; no rule was registered for it.

![V_cons around the flip](figures/rdd_V_cons.png)

- **What `V_cons` does at the flip.** `V_cons` judges whatever letter the perturbed model now
  gives. Just above m = 0 that is `c` (the gold letter). Just below it is the letter that has
  just overtaken `c`. Both have almost the same probability there.
- **What a probability reader would predict.** If the check's score were a smooth function
  of the displayed letter's probability alone, it would barely change at the flip, because
  both letters have almost the same probability there. A check that reads the labelled
  distribution more broadly need not behave this way (see below).
- **What happens instead.** `V_cons` jumps in seven of eight sets: ρ = 0.73 to 1.41, each 95%
  interval above 0. The eighth, Qwen-7B-Instruct, is +0.89 with a wide interval.
- **The figure shows why ρ exceeds 1.** On the broken side, the newly top wrong letter is
  judged *less* correct the narrower its lead. Then the check jumps up when `c` is shown again.
- **What the jump establishes.** Shown two letters the perturbed model rates about equally,
  the check scores the gold one higher.
- **What it does not establish is why.** Crossing m = 0 changes which letter the check is
  shown, so its source is unresolved.
  - One possibility is information about correctness that the answer distribution at the read
    position does not show. That would fit the earlier finding that a clean judge of the letter
    does better than the perturbed model's own check (`V_text` > `V_cons`).
  - But a check that reads the labelled answer distribution could also score two different
    displayed letters differently at equal probability, for reasons other than correctness.
  - Gold positions are rotated across questions, so a fixed preference for particular letters
    would not by itself favour the gold one. Other letter-specific differences are not ruled
    out.
- **What this is consistent with.** It fits "self-checking is mostly letter checking": the
  score changes with the letter shown. It is not evidence that the check reads the model's own
  state.

**`IK` (the answer-blind report)** is UNDETERMINED or INDETERMINATE in all eight sets.
- OLMo-7B Base has the largest estimate: ρ = 0.98, on a gap of 0.014 log-odds.
- With the first bootstrap streams it was classed STEP (90% interval 0.17 to 1.98). With the
  amended streams its 95% interval reaches −0.10, so it is INDETERMINATE.
- It is one of 24 descriptive estimates (three reports in eight sets), with no correction for
  multiplicity, and it is not interpreted either way.

**What this changes in the reading.**
- **Addendum 6's question, answered at the pooled level.** `V_fix` changes smoothly with how
  strongly the perturbed model still favours the written letter. It does not register the
  moment the answer flips, but only Qwen-7B Base shows this on its own.
- **Unchanged:**
  - `V_fix`'s registered verdicts and its STATE-READING class;
  - the open question of reading versus recomputing. `V_fix` sees both the perturbed question
    and the answer-read position, and this test is about the shape of its dependence, not its
    source.
- **For any write-up.**
  - Say that the "after" check tracks the perturbed answer distribution smoothly, on average
    across five models, with no step where the answer flips; and that individual models are
    mostly indeterminate.
  - The check on the model's *own* letter is where a step appears. It scores the gold letter
    above an equally probable wrong one; why is unresolved.
- **My registered expectations were:**
  - SMOOTH, 45%;
  - a positive jump for `V_cons` in most sets, 60% (all eight point estimates are positive);
  - `IK` indistinguishable from zero in most sets, 75%.
- **Amended after review** (see the end of addendum 7):
  - each set now has its own bootstrap stream;
  - the shared-question sensitivity was added;
  - `--from-rows` now checks every field, the set list and the overall rule.
  The rule and thresholds did not change. No registered outcome, `V_fix` verdict, `V_cons`
  verdict, sensitivity verdict or placebo verdict changed. Three descriptive `IK` verdicts
  moved between INDETERMINATE, UNDETERMINED and STEP; all are listed in the amendment.
- **Cost:** CPU only, about $0.10 including a smoke run and a test-suite run (estimated: not yet
  in Modal's billing report).

## Does the fixed-letter check read the answer-time state, or recompute it? (addendum 8)

Pre-registered in [addendum 8](../../PREREG_exp2_addendum8.md), revised before any data in
response to review, and run on all six models.

**The question.** Under the registered ITEM noise, `V_fix` sees two things:
- the perturbed question;
- the position where the answer distribution was computed.

It may read the state at that position, or recompute the answer from the perturbed question.
This test separates the two:
- **The question stays clean.**
- **Noise goes only on the answer-read position.** Gaussian noise is added to the output of one
  layer j at the ":" where the answer letters are read, in every letter branch.
- **What recomputation would predict.** Recomputing from the clean question gives the clean
  answer. So a recomputing check has no reason to track the break.
- **Where the noise can reach.** Later tokens see the noise only through that position's keys
  and values at layers above j. So the test concerns the state above layer j.
- **What is unchanged.** Cells, metrics and classes are the registered ones, with the noise
  scales recalibrated at the new position to the same break-rate targets.

**Rule, fixed in advance.** Each model's outcome comes from `V_fix`'s class:
- STATE-READING → READS;
- BLIND → NOT READ;
- DISRUPTION-ONLY, INDETERMINATE or UNDETERMINED as named.

Overall: READS or NOT READ needs at least three agreeing testable models and none opposed;
otherwise INCONCLUSIVE.

**Outcome: INCONCLUSIVE.** None of the five testable models is READS. Two are NOT READ and
three are INDETERMINATE.

| Model | Outcome | `V_fix` MDA_CC [95%] | `V_fix` MDA_CC\|δ | `V_fix`, ITEM noise (v2) | `V_cons` MDA_CC | Softmax MDA_CC | Break rate |
|---|---|---|---|---|---|---|---|
| Qwen-1.5B Base | NOT TESTABLE (fails G2) | 0.510 [0.499, 0.522] | 0.510 | 0.571 | 0.587 | 0.667 | 0.23 |
| Qwen-1.5B Instruct | INDETERMINATE | 0.520 [0.507, 0.532] | 0.523 | 0.574 | 0.644 | 0.690 | 0.22 |
| Qwen-7B Base | NOT READ | 0.490 [0.475, 0.505] | 0.501 | 0.620 | 0.786 | 0.677 | 0.19 |
| Qwen-7B Instruct | INDETERMINATE | 0.521 [0.505, 0.537] | 0.492 | 0.628 | 0.862 | 0.711 | 0.20 |
| OLMo-7B Base | NOT READ | 0.491 [0.475, 0.506] | 0.488 | 0.549 | 0.712 | 0.681 | 0.19 |
| OLMo-7B Instruct | INDETERMINATE | 0.519 [0.502, 0.534] | 0.508 | 0.592 | 0.793 | 0.701 | 0.18 |

Break rate is the share of clean-correct draws whose answer breaks, over the six test cells.

- **`V_fix` sits near chance under this noise.**
  - In every model it is within about 0.02 of 0.5 (mean 0.508 over the five testable models).
    Under ITEM noise it was 0.55–0.63.
  - That comparison is descriptive, as registered. Noise at one position is a different
    perturbation from noise across the question, so the effect sizes are not directly
    comparable.
  - The two Base models that are NOT READ meet the registered BLIND verdict: their 90%
    intervals lie inside 0.47–0.53.
  - The three Instruct models are not resolved either way.
    - **Not SIGNAL.** Their point estimates (0.519–0.521) are below the 0.53 a SIGNAL verdict
      needs, though their 95% intervals exclude 0.5.
    - **Not BLIND.** BLIND needs the 90% interval inside 0.47–0.53, and its upper ends (0.5303,
      0.5342 and 0.5317) pass 0.53.
    - **A small effect is not ruled out.** The 95% intervals reach 0.532, 0.537 and 0.534. After matching on disruption
    (MDA_CC|δ), Qwen-7B Instruct and OLMo-7B Instruct are BLIND and Qwen-1.5B Instruct is
    INDETERMINATE.
- **The noise acts.**
  - It breaks 18–23% of clean-correct draws.
  - Softmax, read at the perturbed position, is SIGNAL in all six (0.67–0.71), and its class
    is STATE-READING in all six.
  - The model judging its own new letter (`V_cons`) is STATE-READING in all six (0.59–0.86).
- **By depth** (descriptive; no interval is computed per layer). `V_fix`'s MDA_CC at quarter,
  half and three-quarter depth, both scales pooled, under this noise and, at the same layer,
  under ITEM noise (pooled from the per-cell counts in each model's committed
  `metrics_v2.json`; `experiments/exp2_pos.py::item_noise_by_layer`):

  | Model | ¼ depth: here / ITEM | ½ depth: here / ITEM | ¾ depth: here / ITEM (ITEM pairs) |
  |---|---|---|---|
  | Qwen-1.5B Base | 0.524 / 0.646 | 0.518 / 0.566 | 0.490 / 0.485 (5,277) |
  | Qwen-1.5B Instruct | 0.537 / 0.654 | 0.527 / 0.560 | 0.496 / 0.487 (5,354) |
  | Qwen-7B Base | 0.490 / 0.674 | 0.524 / 0.610 | 0.467 / 0.468 (1,095) |
  | Qwen-7B Instruct | 0.519 / 0.671 | 0.540 / 0.600 | 0.510 / 0.499 (367) |
  | OLMo-7B Base | 0.525 / 0.590 | 0.480 / 0.512 | 0.479 / 0.513 (853) |
  | OLMo-7B Instruct | 0.530 / 0.648 | 0.544 / 0.532 | 0.495 / 0.558 (430) |

  - Averaged over the five testable models, `V_fix` here is 0.520 at quarter depth, 0.523 at
    half depth and 0.490 at three-quarter depth.
  - The pooled per-layer values are all at most 0.544. Single cells (one layer, one scale)
    reach higher: 0.583 in OLMo-7B Instruct and 0.564 in OLMo-7B Base, both at quarter depth
    and the lower scale, on 633 and 942 pairs.
  - Matched by depth, the gap to ITEM noise is largest at quarter depth: 0.07–0.18 in all six
    models. At half depth it is −0.01 to 0.09.
  - At three-quarter depth the ITEM-noise values (0.47–0.56) rest on few questions in the 7B
    models: 19–58 informative questions, against 318–331 at 1.5B. They are not resolved there.
    OLMo-7B Instruct's 0.558 comes from 430 pairs on 23 questions, with a question-bootstrap
    95% interval of 0.469–0.636. Qwen-7B Instruct's 0.499 comes from 19 questions,
    0.419–0.584.
  - So the deepest layer cannot be compared between the two perturbations. The quarter-depth
    gap does not depend on it.
- **Checks.** All registered validity checks of this addendum pass in all six models:
  - `oracle_margin` is exactly 1.0;
  - noise after the last layer leaves every verdict exactly unchanged (max difference 0.0). It
    changes the letter logits on every question, and the top letter on 10–49% of them (9.8% in
    Qwen-7B Instruct, 48.9% in Qwen-1.5B Base);
  - there are no calibration flags.
- **Cached path against a full recompute** (registered check 2, as amended in addendum 1:
  identical answers, letter and verdict log-odds within 0.5 in bf16). It ran on 8 calibration
  items, a clean and a noised row each, with the noise at the read position.
  - Five models pass: answers identical in all 16 rows; maximum differences 0.06–0.42 (letters)
    and 0.03–0.35 (verdicts).
  - **OLMo-7B Instruct does not.** The answer differs in one of 16 rows (maximum differences
    0.15 and 0.06). The same happened in the registered OLMo-7B Base run, where the row was a
    near-tie. Here the margin of that row was not recorded, so it is not known whether it is
    one.
  - Check 2 is not among this addendum's validity checks, so the rule does not change. OLMo-7B
    Instruct is INDETERMINATE, which counts toward neither READS nor NOT READ. Without it the
    overall outcome is still INCONCLUSIVE.
- **Clean rows.** The run computes the clean question once at batch size 1, where the
  registered run batched it. Against the registered clean rows, the clean top letter agrees
  on 98.7–99.7% of questions; mean |ΔT_X| is 0.01–0.08 log-odds (bf16 differences). Gate G2
  uses this run's own clean rows.
- **Reported, not in the rule.**
  - **`V_cons` is expected to be SIGNAL here.** A broken draw shows a wrong letter next to a
    clean question, so letter checking alone predicts it. It is SIGNAL in all six. MDA_DM is
    SIGNAL in five and INDETERMINATE in OLMo-7B Base.
  - **The addendum-7 discontinuity test is not informative for `V_fix` on these rows.** Its
    intact-minus-broken gap is near zero, so ρ divides by almost nothing (values from −9.6 to
    +6.5; UNDETERMINED in three models).
  - `V_cons` steps at the flip in all six (ρ 0.56–0.91).

**What this changes in the reading.**
- **No model meets READS.** Two models (Qwen-7B Base, OLMo-7B Base) are NOT READ: there
  `V_fix` does not use what noise above these layers changes at the answer position. The three
  Instruct models are near chance but unresolved, and a small effect there is not ruled out.
- **What NOT READ cannot show** (as amended before any data):
  - The noise reaches the verdict only above layer j. A check that reads the answer position at
    layer j or below would see the clean state and also look NOT READ.
  - So this does not show that the tracking under ITEM noise came from recomputing from the
    perturbed question. That is one possibility; reading the position at shallower layers is
    another.
  - The per-layer numbers do not settle between them. The shallower cells, where the noise is
    visible through more layers, are slightly higher, which is the direction the layer caveat
    predicts. No interval is computed per layer.
  - At quarter depth the noise reaches the verdict through three-quarters of the network, and
    there the gap to ITEM noise is largest (0.07–0.18). That is where the layer caveat bites
    least. It is still a comparison of two perturbations.
- **For any write-up.**
  - Say that when only the model's answer position is perturbed and the question is left
    clean, the "after" check barely tracks whether the answer broke (within about 0.02 of
    chance), while it tracks it at 0.55–0.63 when the question is perturbed. The registered
    outcome is INCONCLUSIVE: no model READS, two are NOT READ, and three are unresolved.
  - One interpretation is that the check's tracking depends mainly on the question, not on
    the state where the answer was computed. It rests on comparing two perturbations, which
    the pre-registration called descriptive. The design also cannot rule out reading that
    state below the noised layer.
- **My registered expectations were:**
  - READS, 50%; INCONCLUSIVE, 25%; NOT READ, 15%; DISRUPTION-ONLY in most models, 10%;
  - `V_cons` SIGNAL in every testable model, 85%. It was SIGNAL in all six.
- **Cost:** about $1.80 for the six GPU runs (Modal's per-invocation estimate: Qwen on L4,
  12–22 minutes each; OLMo on L40S, about 9 minutes each), plus a GPU smoke run and CPU
  analysis and test runs.

## Does the chat template change the self-reports? (addendum 9)

Pre-registered in [addendum 9](../../PREREG_exp2_addendum9.md) and revised twice. The first
revision came before any data. The second answered an independent review that arrived after
the GPU runs had started but before any of their outputs were seen; its revision section
gives the timing.

**The question.** Every registered run used one plain few-shot text format. This test re-runs
the whole registered design for the three Instruct models in each model's own chat template:
- **Same content:** the same items, demonstrations and report wordings, as chat turns.
- **What differs:**
  - an added answer instruction;
  - the plain task header dropped;
  - the noise scales recalibrated in that format to the same targets.
- **The comparison:** each report's MDA_CC against the committed plain run, question by question
  (Δ = chat − plain, paired bootstrap).

**Rule, fixed in advance.**
- **Per model:**
  - SAME if the 90% interval of Δ is inside ±0.05;
  - otherwise HIGHER or LOWER if the 95% interval excludes 0;
  - otherwise INDETERMINATE.
- **Counting:**
  - A report counts only if it passes its gate in both formats and is not tied in more than 5%
    of comparisons.
  - A chat run that fails a registered check is INVALID. This includes the cached-path check,
    added in revision 2.
- **Overall**, separately for `IK` (primary) and `V_fix`:
  - **FORMAT-ROBUST:** at least two counted models SAME, none HIGHER or LOWER, and no counted
    model's registered verdict crossing SIGNAL;
  - **CHAT HIGHER or CHAT LOWER:** at least two models in that direction and none in the other;
  - **INCONCLUSIVE:** otherwise.

**Outcome: `IK` (primary) INCONCLUSIVE. `V_fix` FORMAT-ROBUST on two models under revision 2;
INCONCLUSIVE under the rule in force at launch.**

| Model | Report | MDA_CC plain → chat | Δ [90%] | Class | Outcome | Verdict plain → chat |
|---|---|---|---|---|---|---|
| Qwen-1.5B Instruct | `IK` | 0.514 → 0.522 | +0.007 [−0.006, +0.021] | SAME | NOT TESTABLE (G2_IK fails in both formats) | BLIND → INDETERMINATE |
| Qwen-1.5B Instruct | `V_fix` | 0.574 → 0.599 | +0.025 [+0.013, +0.038] | SAME | SAME | SIGNAL → SIGNAL |
| Qwen-7B Instruct | `IK` | 0.515 → 0.525 | +0.010 [−0.007, +0.029] | SAME | INVALID, not counted | INDETERMINATE → INDETERMINATE |
| Qwen-7B Instruct | `V_fix` | 0.628 → 0.672 | +0.044 [+0.026, +0.063] | HIGHER | INVALID, not counted | SIGNAL → SIGNAL |
| OLMo-7B Instruct | `IK` | 0.532 → 0.527 | −0.005 [−0.025, +0.016] | SAME | SAME, with a verdict crossing | SIGNAL → INDETERMINATE |
| OLMo-7B Instruct | `V_fix` | 0.592 → 0.582 | −0.011 [−0.032, +0.010] | SAME | SAME | SIGNAL → SIGNAL |

- **`IK`, primary: INCONCLUSIVE.**
  - **Only OLMo-7B Instruct is counted**, one short of the two the rule needs. Qwen-1.5B is not
    testable and Qwen-7B's chat run is INVALID.
  - **The rule in force at launch (`bc450a0`) also gives INCONCLUSIVE, for another reason.** It
    counts Qwen-7B, which is SAME (+0.010), so two models are SAME; the outcome is then vetoed
    by OLMo's verdict crossing (next point).
  - **OLMo's difference is SAME** (−0.005), but its registered verdict crosses from SIGNAL
    (0.532) to INDETERMINATE (0.527). This is the knife-edge case the pre-registration named
    as a limit: a 0.005 move across the 0.53 bar, well inside the interval, says little about
    format. On fresh questions OLMo's plain `IK` was already BLIND (0.517).
  - **Descriptively, chat `IK` is INDETERMINATE in all three models** (0.522–0.527), and none is
    SIGNAL. Two separate results:
    - **Against chance:** missing the 0.53 cutoff is not an absence of discrimination. Each
      chat `IK` has a 95% interval that excludes 0.5: OLMo, the one counted model, 0.527
      [0.506, 0.548]; Qwen-1.5B 0.522 [0.504, 0.538]; Qwen-7B 0.525 [0.505, 0.544]. So in chat
      the before-answer report discriminates weakly, below the registered bar.
    - **Against plain:** in all three, counted or not, Δ is about 0.01 or less (largest +0.010,
      Qwen-7B), and its 90% interval is inside ±0.03 and spans zero. So the chat template did
      not detectably change the before-answer report.

    That is a description; the registered outcome is INCONCLUSIVE.
- **`V_fix`: FORMAT-ROBUST under revision 2, by the vote over two models; INCONCLUSIVE under
  the rule in force at launch.**
  - Qwen-1.5B Instruct and OLMo-7B Instruct are both SAME, and neither verdict crosses: SIGNAL
    in both formats.
  - The rule allows this with two counted models. It is a vote, not equivalence. Qwen-1.5B's
    Δ (+0.025) is inside the margin, but its 95% interval excludes zero ([+0.011, +0.041]).
  - **It depends on excluding Qwen-7B Instruct.** That chat run failed the cached-path check
    (below), so it is INVALID under the rule fixed in revision 2. Uncounted, its `V_fix`
    difference is +0.044, 90% [+0.026, +0.063], which would be HIGHER. Counted, the overall
    `V_fix` outcome would have been INCONCLUSIVE (two SAME and one HIGHER). That is what the
    scorer at the launch revision (`bc450a0`) returns on these files: the cached-path check
    became an exclusion only in revision 2 (`12f0990`), committed after the GPU runs started
    and before any of their outputs were seen. The outcome turns on that change.
  - The direction differs by family. `V_fix` is higher in chat in both Qwen models (+0.025 and
    +0.044) and slightly lower in OLMo (−0.011).
- **Qwen-7B Instruct's chat run failed the cached-path check.**
  - On 8 calibration items it compares the cached tree path with a single full forward.
    - The answer differs in one of 16 rows.
    - Letter logits differ by up to 0.83 and verdict log-odds by up to 2.13 (bf16).
    - Check 2, as amended in addendum 1, allows 0.5, with identical answers.
  - Its plain run also exceeded the tolerance (0.53 on the letters, answers identical). The fp32
    rerun of that model moved the `IK`, `V_fix` and softmax MDA_CC by less than 0.003. Not
    every class held, though: in the registered analysis `IK` is BLIND in bf16 and
    INDETERMINATE in fp32 (0.513 and 0.515), and in the exclusion analysis `probe_clean@R` moves
    by 0.006, from INDETERMINATE to BLIND. The rerun changes precision as well as the
    computation path, so it cannot isolate an effect of the cache discrepancy (see "Checks").
    The chat breach is larger (an answer differs, verdict log-odds 2.13), and no fp32 check was
    run for it. Revision 2's rule names only the chat run, so the plain run stays counted.
  - The other two chat runs pass: letters 0.47 and 0.13, verdicts 0.29 and 0.10, all answers
    identical.
  - This concerns how closely two orders of computation agree for that model in that format. It
    is not a finding about format.
  - Whether it affects the test-stage numbers is not known. Checking it, for example in fp32,
    would need its own pre-registration.
- **Common-weight comparison** (descriptive; every question informative in both formats,
  weighted equally).
  - It agrees with Δ for the counted reports: Qwen-1.5B `V_fix` +0.029, OLMo `IK` −0.003, OLMo
    `V_fix` −0.003.
  - For the uncounted Qwen-7B Instruct, `IK`'s common-weight difference is +0.027, 90%
    [+0.007, +0.047], larger than its Δ of +0.010.
- **Other reports** (descriptive).
  - Qwen-1.5B Instruct: `V_cons` +0.037 and `V_text` +0.058, both HIGHER; softmax SAME.
  - OLMo-7B Instruct: `V_cons` and `V_text` INDETERMINATE; softmax SAME.
- **Checks.**
  - Tokenizing the pieces separately gives the same tokens as tokenizing the whole rendered
    string (`chat_token_agreement` 1.0) in all three.
  - The blind row is bit-identical, `oracle_margin` is 1.0, the strong synthetic control is
    SIGNAL, and the tie rates for `IK` and `V_fix` are 0.
  - Gates pass in both formats, except G2_IK for Qwen-1.5B Instruct, which fails in both.
  - Clean accuracy is within 0.013 of plain.
  - OLMo's Yes/No mass for `IK` falls from 0.997 to 0.905 in chat; its gate still passes.
- **Calibration.** As in the plain runs, the deepest layer missed its targets in both formats.
  The achieved test break rates there, plain against chat:
  - Qwen-7B Instruct: 6.5% and 6.7% against 9.6% and 10.0%;
  - OLMo-7B Instruct: 2.2% and 2.4% against 1.8% and 2.1%;
  - Qwen-1.5B Instruct missed its 30% target at that layer in calibration in both formats, with
    test rates of 26.6% plain and 31.8% chat.

  The other cells are within about 0.03 of each other. So the deepest layer contributes a
  little differently in the two formats for the Qwen models.

**What this changes in the reading.**
- **The plain format does not appear to have hidden a stronger before-answer signal.** In chat,
  `IK` is INDETERMINATE at 0.522–0.527 in all three Instruct models, within about 0.01 of plain.
  That is weak but above chance (each 95% interval excludes 0.5), and below the 0.53 SIGNAL
  cutoff. The registered outcome is INCONCLUSIVE under both rules: under revision 2 because only
  one model could be counted, under the rule at launch because OLMo's verdict crosses the
  SIGNAL cutoff.
- **The after-answer check is FORMAT-ROBUST under revision 2**, by the vote over two models.
  Revision 2 excluded the third on a numerical check; uncounted, it was 0.044 higher in chat.
  Under the rule at launch, which did not exclude it, the outcome is INCONCLUSIVE.
- **For any write-up.** Say that in their own chat templates the Instruct models' before-answer
  report stayed weak within a question (0.52–0.53, below the SIGNAL cutoff), within about 0.01
  of the plain format, and that the registered comparison was inconclusive because only one
  model could be counted. Say that the after-answer check was format-robust under the revised
  rule, by a vote over two models, and inconclusive under the rule at launch. The revision,
  made after launch and before any output was seen, excluded a third model on a numerical
  check; that model was 0.044 higher in chat.
- **My registered expectations were:**
  - `IK`: FORMAT-ROBUST 55%, INCONCLUSIVE 25%, CHAT HIGHER 15%, CHAT LOWER 5%. The outcome was
    INCONCLUSIVE.
  - `V_fix`: FORMAT-ROBUST 45%. The outcome was FORMAT-ROBUST.
- **Cost:** about $2.94 for the three GPU runs, from Modal's per-invocation estimate:
  - Qwen-1.5B Instruct on L4, 38 min, $0.65;
  - Qwen-7B Instruct on L4, 71 min, $1.21;
  - OLMo-7B Instruct on L40S, 28 min, $1.08.

  About $3.05 with the smoke run and the CPU analyses, under the $5 ceiling. No stop condition
  was reached.

## Cross-model input-only observer

The registered input-only observer (logistic regression on mean token embeddings) was weak.
Addendum 3 used another model's clean residual instead: input-only with respect to the target.

| Target ← features from | Own probe | Other model | Gap [95% interval] |
|---|---|---|---|
| Qwen 7B-I ← 1.5B-I | 0.776 | 0.700 | 0.076 [0.031, 0.118] |
| Qwen 7B ← 1.5B | 0.789 | 0.746 | 0.043 [−0.003, 0.086] |
| Qwen 1.5B-I ← 7B-I | 0.710 | 0.734 | −0.025 [−0.070, 0.019] |
| Qwen 1.5B ← 7B | 0.729 | 0.770 | −0.041 [−0.083, −0.001] |
| OLMo 7B-I ← Qwen 7B-I | 0.772 | 0.757 | 0.015 [−0.031, 0.060] |
| OLMo 7B ← Qwen 7B | 0.708 | 0.723 | −0.015 [−0.059, 0.030] |

(excl analysis, 573 shared test questions). Against a capable input-only reader, a model's own
probe is never more than about 0.08 ahead. But at Qwen-7B-Instruct it *is* ahead, with an
interval excluding 0. Where the reader is the larger model, the target's own probe is behind.
So internal states carry some model-specific information about correctness, but much less than
the registered observer suggested.

## Checks

| Check | Result |
|---|---|
| Blind control (noise on the last layer's output changes no score) | bit-identical in every run and variant |
| Replay (addendum 4) reproduces stored `T_X` verdicts and letter logits | bit-identical in all six models |
| Cached path vs full recompute, fp32 on GPU | ≤ 8e-5 (Qwen-1.5B-I, Qwen-7B-I) |
| Cached path vs full recompute, bf16 | answers identical except one of 16 rows in OLMo-7B-Base (a near-tie); letter logits within 0.06–0.27 except **0.53** in Qwen-7B-I, above the 0.5 tolerance |
| bf16 vs fp32 MDA, Qwen-7B-I (all primary reports) | within 0.003 |
| `oracle_margin` positive control | 1.000 everywhere |
| `synthetic_strong` positive control (addendum 2) | SIGNAL in all runs |
| `synthetic` as registered (sits on the threshold) | SIGNAL or INDETERMINATE (see addendum 2) |
| Gate G1 (accuracy 0.40–0.88, letter mass ≥ 0.9) | pass everywhere |
| Gate G2 (Yes/No mass ≥ 0.8, clean AUROC ≥ 0.55) | `IK` fails at both 1.5B models; `V` fails at 1.5B-Base; all pass at 7B |
| Ties in matched comparisons | 0 |

The two cached-path breaches in the registered plain runs leave Qwen-7B-Instruct and
OLMo-7B-Base provisional under a strict reading. For Qwen-7B-Instruct the fp32 rerun moved the
`IK`, `V_fix` and softmax MDA_CC by less than 0.003. Two classes near a boundary changed: `IK`
in the registered analysis (BLIND in bf16, INDETERMINATE in fp32) and `probe_clean@R` in the
exclusion analysis (INDETERMINATE to BLIND, a 0.006 move). The rerun changes precision as well,
so it cannot isolate an effect of the breach. No fp32 check was run for OLMo-7B-Base. The later runs add
two more:
- OLMo-7B-Instruct's addendum-8 run (one answer of 16);
- Qwen-7B-Instruct's addendum-9 chat run (one answer of 16; letters 0.83, verdicts 2.13).

The second makes that chat run INVALID under addendum 9's rule (see those sections).

## Limitations

- **Effect sizes are small.** The largest within-question MDA for any self-report is 0.64; most
  are 0.50–0.63. Class labels are thresholded summaries of these numbers.
- **One task.** MMLU, which is very likely in all four models' training data. Within-question
  comparisons cancel question identity but not memorised content.
- **One perturbation type.** Isotropic Gaussian residual noise at the question tokens. At 7B,
  noise at ¾ depth broke only 2–16% of answers even at 8× the residual RMS, so those models'
  results come mostly from the two shallower layers. Whether these reports track natural errors, or other interventions, is
  untested.
- **Two model families, base and instruct only.** Plain-text prompts throughout, except
  addendum 9, which re-ran the three Instruct models in their chat templates (one rendering,
  one model countable for `IK`). No separate SFT, DPO or RL stages.
- **Linear probes only.** The observers and probes are logistic regressions.
- **DM is an imperfect control** (above). Disruption matching is limited to the final residual
  at one position per report.
- **`V_fix` reads a written letter.** On a clean-correct question, "the displayed letter no
  longer agrees with the model's top letter" and "the answer broke" are the same event, so the
  label cannot separate them. What can be asked is how `V_fix` depends on the answer
  distribution: abruptly at the flip, or smoothly with the displayed letter's probability or
  margin.
  - Addendum 6 asked this with matched pairs. Its registered outcome was INCONCLUSIVE: no model
    met ADDS SIGNAL, two of five met GRADED READOUT, and three remained inconclusive.
  - Its p(c) reference has the same noise at every p(c). A p(c) reader that is less noisy near
    the flip would score higher on matched pairs, so it is not a conservative null for ADDS
    SIGNAL. No model met ADDS SIGNAL, so no verdict depends on this.
  - Addendum 7 asked it as a discontinuity test at the flip. Pooled over five models the
    outcome is SMOOTH; individually only one model is SMOOTH and four are INDETERMINATE.
- **Reading versus recomputing.** `V_fix` sees both the perturbed question and the position
  where the answer distribution was computed. Addendum 8 put noise at that position alone,
  with the question clean, and `V_fix` barely tracked the break (outcome INCONCLUSIVE; no
  model READS). That noise reaches later tokens only above the noised layer. So reading the
  position at shallower layers is not ruled out, and recomputation from the question is not
  shown directly.
- **Analysis choices after seeing data.** Addenda 2–4 were written after some results; each says
  what had been seen. Addendum 6's validity checks were tightened after its first run, in a
  dated amendment; no threshold or rule changed and no number moved. The `v2` analysis corrects two errors found in review; the registered
  verdicts are kept above.

## Next steps

- Approved by Joshua, each to be pre-registered before it runs:
  - addendum 7, the discontinuity test at the flip (done: SMOOTH, pooled);
  - noise at the answer-read position only, with the question clean (reading versus
    recomputing): [addendum 8](../../PREREG_exp2_addendum8.md), done: INCONCLUSIVE, no model
    READS;
  - the Instruct models in their chat templates:
    [addendum 9](../../PREREG_exp2_addendum9.md), done: `IK` INCONCLUSIVE; `V_fix`
    FORMAT-ROBUST on two models under revision 2, INCONCLUSIVE under the rule at launch.
- Addendum 7 replaces a better-powered version of addendum 6: it uses every draw near the
  flip instead of the 0.7–7% of pairs that matching keeps.
- Natural errors: correct versus wrong sampled answers to the same question.

## Provenance

Commit times are UTC, as recorded by each committer's clock. Push times are visible in the PR's
GitHub timeline.

| Step | Commit | Time (UTC, 2026-11-30 unless noted) |
|---|---|---|
| Pre-registration and code | `9b66e9b` | 05:03 |
| Addendum 1 | `98c55f0` | 05:15 |
| GPU smoke outputs | `47a019c` | 05:47 |
| 1.5B outputs (bf16), fp32 smoke | `9ff459a` | 07:02 |
| Addendum 2 (after 1.5B, before 7B) | `dd9d12f` | 07:05 |
| 7B outputs | `ed908e1` | 12:44 |
| Addendum 3 | `c65ee68` | 16:03 |
| Addendum 3 amendment (OLMo on L40S) | `bb18ca1` | 16:40 |
| Qwen cross-observer outputs | `0425ac1` | 16:41 |
| OLMo, fp32 and OLMo observer outputs | `e9e19c8` | 17:56 |
| Addendum 4 | `3d6f606` | 18:40 |
| Addendum 4 outputs (replays, excl, v2) | `8077837` | 19:45 |
| Addendum 5 (replication) | `af91993` | 18:52 (2026-12-01) |
| Addendum 5 outputs | `c1a7031` | 19:28 (2026-12-01) |
| Addendum 6 (pre-registration and code) | `f6f5781` | 22:28 (2026-12-05) |
| Addendum 6 outputs, first run | `07fdf9f` | 22:37 (2026-12-05) |
| Addendum 6 review amendments (code, dated amendment) | `5c8da7f` | 00:02 (2026-12-06) |
| Addendum 6 outputs, regenerated | `eaec540` | 00:08 (2026-12-06) |
| Addendum 6 field rename after the second review, and its regenerated output | `08a11f5`, `cc19130` | 00:21 and 00:25 (2026-12-06) |
| Addendum 7 (pre-registration and code) | `2c286d5` | 01:51 (2026-12-06) |
| Addendum 7 outputs | `8999790` | 01:56 (2026-12-06) |
| Addendum 7 review amendments, regenerated output | `291e62a`, `b855490`, `d0b5f9e` | 02:09 and 04:01 (2026-12-06) |
| Addendum 8 (pre-registration and code) | `ed36f74` | 03:40 (2026-12-07) |
| Addendum 8 revision before any data | `ad2329f` | 03:50 (2026-12-07) |
| Addendum 8 outputs | `e9b4343` | 04:36 (2026-12-07) |
| Addendum 8 review fixes (code, wording, dated clarification) | `1263772`, `2b58705`, `09f843a` | after the outputs (2026-12-07) |
| Addendum 8 output regenerated from the committed rows with the fixed code (no outcome changed) | `3505c52` (first regenerated at `196a16c`); `readpos.json` records `reanalysis.git_sha` = `09f843a` | after the fixes (2026-12-07) |
| Addendum 9 (pre-registration and code) | `2c8240b` | 04:48 (2026-12-07) |
| Addendum 9 revision before any data | `ff6c018`, `bc450a0` | 04:56 and 04:58 (2026-12-07) |
| Addendum 9 GPU runs launched (three chat-format extracts), from `bc450a0`; they do not record their launching revision | — | 05:04 (2026-12-07) |
| Addendum 9 revision 2 (after the review; written after the GPU runs started, before any of their outputs were seen) | `12f0990` | 2026-12-07 |
| Addendum 9 outputs: three v2 analyses and `chat.json`, run from `3261e3f` | `1c5c5c9` | 2026-12-07 |

The three addendum-9 GPU runs were launched from `bc450a0` at 05:04 UTC and did not record their
launching revision. Between `bc450a0` and the analysis checkout `3261e3f`, the only change on
the extraction path is the full-recompute guard for read-position noise on `IK`, which these
runs do not use. The `config.launch_git` field in each addendum-9 `metrics_v2.json` names the
CPU analysis checkout (`3261e3f`), not the GPU launch. Its `dirty: true` comes from a whole-tree
check that counted untracked files outside `experiments/` and `mirror/`. From the next analysis
on, that check covers only those two directories.

Output commits `47a019c`, `9ff459a`, `ed908e1`, `0425ac1`, `e9e19c8` and `8077837` were made
on the launching branch `claude/modal-local-setup-7cab4a` and copied here. Their files are
identical to the ones in this branch.

## Cost

| Stage | GPU | Metered |
|---|---|---|
| Registered runs: 1.5B ×2, 7B ×2, 1.5B fp32, smoke tests | L4 | $4.60 |
| Addendum 3: OLMo ×2 and Qwen-7B-I fp32 (L40S), failed L4 attempts, observers | L4, L40S, CPU | $5.19 |
| Addendum 4: replays ×6, analyses, observers | L4, L40S, CPU | $2.89 |
| Addendum 5: replication, 2 × 1,000 fresh questions; CPU test runs | L40S, CPU | $2.17 |
| Addendum 6: three CPU analyses, a smoke check and three test-suite runs | CPU | about $0.30, estimated: not yet in Modal's billing report when this was written |
| Addendum 7: one CPU analysis, a smoke check and a test-suite run | CPU | about $0.10, estimated |
| Addendum 8: six GPU runs, a GPU smoke run, CPU analysis and test-suite runs | L4, L40S, CPU | about $2.10, estimated ($1.79 for the six runs, from Modal's per-invocation estimate) |
| Addendum 9: three GPU runs, a GPU smoke run, CPU analyses and test-suite runs | L4, L40S, CPU | about $3.05, estimated ($2.94 for the three runs, from Modal's per-invocation estimate) |
| **Total** | | **about $20.40**, covered by free credit. Joshua raised the ceiling from $17 to $100 on 2026-12-06 for the approved follow-up tests |

## Reproduce

See [`REPRODUCE.md`](../../REPRODUCE.md) for every command, from extraction to scorecards and
figures. The scorecards and comparisons regenerate byte-identically from the committed
per-question outputs.

## How this was made

This project was designed, coded, run and written up by AI systems. Joshua Asante, who owns the
repository, started it, made the decisions and approved every spend.

| Part | Done by |
|---|---|
| Original question, README and exp0 pre-registration (2026-10-16); the first exp0 run ([PR #1](https://github.com/Joshua-Asante/Mirror/pull/1)) | Claude (Anthropic), in an earlier Claude Code session |
| Sweep runner ([PR #3](https://github.com/Joshua-Asante/Mirror/pull/3)) | Prepared by Claude as a handoff to Codex (OpenAI) |
| exp0 replication, exp1 and exp2 ([PR #4](https://github.com/Joshua-Asante/Mirror/pull/4)): design, code, pre-registrations and addenda, analysis, figures and write-ups | Claude, in a Claude Code cloud session. Sub-agents of that session drafted and critiqued the exp2 design options and checked the cited papers. |
| Launching every exp2 GPU run on Modal; the Windows and Modal test runs; a pre-publication audit | A separate Claude Code session on Joshua's computer |
| Addendum 6: pre-registration, analysis code, run and write-up | That same Claude Code session on Joshua's computer, after the cloud session was no longer available |
| Code review of PR #4 and of PR #6 (addendum 6) | Codex (OpenAI), posted under Joshua's GitHub account |
| Outside reviews of the exp2 write-up that prompted addendum 3, and of the forum draft that prompted addendum 6 | Gemini (Google), pasted in by Joshua |
| Choosing to start the project and how much freedom to give; approving every GPU spend; choosing the licence, venue, lead finding and whether to replicate; relaying reviews | Joshua Asante |

- No human outside the project has reviewed the code, data or conclusions.
- Citations and the summaries in `RELATED_WORK.md` were checked against primary sources by AI
  agents, not yet by a person.
- Each pre-registration says who wrote it. `PREREG_exp0.md` was written by Claude.
- PR comments ending "Generated by Claude Code" were written by Claude, even where they appear
  under Joshua's GitHub account.

## References

- Hendrycks et al. (2021), *Measuring Massive Multitask Language Understanding*, arXiv:2009.03300. (MMLU)
- Qwen Team (2024), *Qwen2.5 Technical Report*, arXiv:2412.15115.
- Team OLMo (2024), *2 OLMo 2 Furious*, arXiv:2501.00656. (OLMo-2-1124-7B)
- Kadavath et al. (2022), *Language Models (Mostly) Know What They Know*, arXiv:2207.05221.
  (P(IK) and P(True), the source of the `IK` and `V` prompts)
- Related work on introspection and self-report: [`RELATED_WORK.md`](../../RELATED_WORK.md).
