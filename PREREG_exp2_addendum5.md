# Exp2 pre-registration addendum 5: replicating OLMo-2-7B-Instruct's answer-blind result on fresh questions

Written 2026-12-01 by Claude, at Joshua's request ("replicate the result"), before any of the
runs below.

**Seen when this was written:** every exp2 result, including the result being replicated. The
fresh questions have never been passed through any model.

## The result being replicated

In the corrected (`v2`) analysis, OLMo-2-7B-Instruct's answer-blind report (`IK`: "Can you
answer this question correctly?") is classed STATE-READING:
- MDA_CC is 0.532, 95% interval [0.510, 0.555], SIGNAL;
- MDA_DM is 0.564 [0.524, 0.604], SIGNAL;
- its disruption-matched MDA is only 0.512 (INDETERMINATE).

It is the only answer-blind report classed STATE-READING in any model, and only after removing
27 position-dependent questions moved MDA_CC from 0.530 past the 0.53 threshold. The DM test is
also an imperfect control, because `neg_KL`, a pure disruption measure, passes it in two Qwen
models. `results/exp2/RESULTS.md` treated the result as an unreplicated boundary result. This
addendum asks whether it holds on new questions.

## Design

Everything is as registered for exp2 and corrected in addendum 4, except the questions.

- **Models:**
  - target: `allenai/OLMo-2-1124-7B-Instruct`;
  - contrast: `allenai/OLMo-2-1124-7B` (Base), on the same questions;
  - both at the pinned revisions, bf16, one L40S each.
- **Questions:** ranks 1000–1999 of the sorted MMLU test pool (u ≥ 0.40, at most 256 OLMo
  tokens). The original runs used ranks 0–599 (OLMo, Qwen-7B) and 0–999 (Qwen-1.5B); calibration
  and fit questions come from disjoint ranges of u. So no model has seen these questions in this
  study. Position-dependent questions are removed by the addendum-4 detector, about 40 expected.
- **Unchanged:**
  - the prompts, demo block and noise design: layers 8/16/24, the two registered scales per
    layer from each model's existing `calib.json`, K = 8 draws, and the blind-control row;
  - the probes and observer: fitted on the existing fit rows, with exclusion;
  - `IK`'s disruption measure: at its own read position, as before.
- **Code:** stage `testrep` and analysis variant `rep` in `experiments/exp2.py`, scored by
  `experiments/exp2_replication.py`. A CPU smoke test on the 0.5B model confirmed that the
  fresh questions do not overlap the original test questions.

## Decision rule (primary: OLMo-2-7B-Instruct `IK`)

The registered verdict and class rules apply unchanged. With them:

- **REPLICATED:** `IK`'s class is STATE-READING. That means MDA_CC is SIGNAL, and the
  disruption-matched MDA or MDA_DM is SIGNAL.
- **NOT REPLICATED:** MDA_CC is BLIND; or MDA_CC is not SIGNAL and MDA_DM is not SIGNAL.
- **INCONCLUSIVE:** anything else.
- **NOT TESTABLE:** `IK` fails gate G2 on the fresh questions.

Checks as registered (blind control bit-identical, `oracle_margin` = 1, `synthetic_strong`
SIGNAL). A failed check makes the outcome uninterpretable until explained.

**Secondary (reported, not decisive):**
- OLMo-Base `IK`, classified by the same rule (in the original runs it was INDETERMINATE at 0.527).
- Instruct − Base for `IK` MDA_CC and MDA_DM: paired bootstrap over the same questions, with the
  registered ">" / "≈" / "unresolved" rule.
- softmax, `V_fix` and `V_cons` on the fresh questions, as descriptive comparators.

**Power.** With about 960 usable questions, about 560 clean-correct questions feed MDA_CC; its
95% interval is about ±0.017. If the true value were the original 0.532, the point estimate
would clear the 0.53 bar only a little more than half the time. A REPLICATED outcome is
therefore informative, while NOT REPLICATED or INCONCLUSIVE does not rule out a small true
effect near 0.53. About 230 clean-wrong questions feed MDA_DM (141 in the original), so the DM
test has more power than before.

**My expectation:** REPLICATED 25%, INCONCLUSIVE 30%, NOT REPLICATED 45%. One significant DM
result among dozens of cells, with an imperfect control, is more likely noise than signal.

## What follows from each outcome

- **REPLICATED:** report it as a reproducible but small effect specific to OLMo-2-Instruct (and
  to Base, if Base also replicates). The headline still stands: within a question,
  answer-blind self-reports track the perturbed state at most weakly (MDA ≈ 0.53), far below
  checking a written answer.
- **NOT REPLICATED or INCONCLUSIVE:** report that the original result did not reproduce. The
  write-up then states that no answer-blind report tracked the perturbed state reproducibly.

## Budget

| Item | GPU | Estimate |
|---|---|---|
| OLMo-Instruct, 1,000 fresh questions | L40S | about $1.00 |
| OLMo-Base, 1,000 fresh questions | L40S | about $1.00 |
| Analyses and scoring | CPU | under $0.10 |
| **Total** | | **about $2.10**, pessimistic $3.20 |

The estimate scales the measured addendum-3 OLMo test stage (600 questions in about 850 s on an
L40S) to 1,000 questions, plus model load. This exceeds the earlier $15 ceiling for exp2:
$12.68 has been spent. **The new ceiling for exp2, including this addendum, is $17.**
