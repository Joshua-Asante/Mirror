# Exp2 pre-registration addendum 8: does the fixed-letter check read the answer-time state, or recompute it?

Written 2026-12-06 by Claude (the cloud session that wrote addenda 1–5 and 7), before any data
for this design existed. Joshua approved this test as part of a three-test package ("Approve
core package"), relayed by the local Claude session that runs Modal.

**Seen when this was written:** every exp2 result in `results/exp2/RESULTS.md`, including
addendum 7. In particular:
- `V_fix` changes smoothly through the flip, pooled over five models;
- `V_cons` steps at the flip in seven of eight sets.

**Not seen:** any output of this design. The code is new, and no model has been run with it.

## The question

In every exp2 run so far, noise was added at the question (ITEM) tokens. The `V_fix` branch is
one sequence:

    ... Answer: c
    Is the answer above correct? Answer Yes or No.
    Verdict:

Its tokens attend both to the perturbed question and to the position where the answer
distribution is read (":", branch token 1). So `V_fix` tracking the break could mean either of
two things:

1. it **reads the answer-time state** at that position; or
2. it **recomputes** from the perturbed question, reaching the same perturbed conclusion by a
   parallel route.

The registered design cannot separate these. This addendum perturbs the answer-read position
only and leaves the question clean:
- **The question is clean.** It is computed once and shared by all rows of an item.
- **Where the noise goes.** Gaussian noise is added to the output of layer j at branch token 1,
  in every letter branch (`T_A`..`T_D`). It is never added to `IK`, which has no answer
  position.
- **What then changes.** The letter distribution read at that position changes, so some
  answers break. The verdict tokens come after it and attend to its keys and values at the
  layers above j.
- **Why this separates the two.** Recomputing from the clean question gives the clean answer,
  so a recomputing check has no reason to track the break. If `V_fix` (written letter = the
  clean letter `c`) still ranks intact draws above broken ones within a question, it must be
  using the state at the answer-read position.

This is the project's question in its sharpest form for these models: does the self-report
read an internal state, or only what it can recompute from the input?

## Design (fixed)

**Models.** All six: Qwen2.5-1.5B and 7B, OLMo-2-7B, Base and Instruct. They are run in bf16
on the original test items (1,000 for 1.5B, 600 for 7B), with the addendum-4 exclusion of
position-dependent questions.

**Cells, unchanged from the registered design:**
- layers at ¼, ½ and ¾ depth;
- two noise scales per layer, at the registered break-rate targets of 15% and 30%;
- K = 8 draws per cell, a clean row and a blind row.

**Calibration (new, by the registered rule moved to the answer-read position):**
- **Base scale.** m_j is the median, over the 200 calibration items, of the RMS of the clean
  residual r_j at branch token 1.
- **Break rates.** These are measured on a grid of 2^−3 … 2^6 × m_j (two draws each) on the
  calibration items.
- **Scales.** An isotonic fit of break rate against log2(scale), interpolated to the targets.
- **Unreachable targets.** If a target cannot be reached, the grid end is used and a flag is
  recorded, as in the registered calibration.
- **Seeds.** Noise is drawn per (item, cell, draw) with its own seeds: the registered seeds
  plus 8000.
- **Batching.** The grid runs as one pass per layer (a clean row plus 10 scales × 2 draws, 21
  rows), so no batch is larger than the registered test stage's 50 rows. A draw depends only
  on (seed, item, cell, draw), so the split changes no draw.

**Blind row.** Noise is added to the *last* layer's output at the read position. This reaches
the letter logits but no later token, because keys and values come from layer inputs. So it
changes letters but must leave every verdict unchanged.

**Disruption.** δ is recorded in the same pass at each report's own read position: the last
verdict token for `V_fix` and `V_cons`, and the answer position for softmax. These are the v2
definitions.

**Code.** The following are tested on tiny Qwen2 and Olmo2 models with the real tokenizers
(`tests/test_readpos.py`):
- `mirror/llm.py` (`branch_noise`, `share_item`, `capture_read_layers`);
- `experiments/exp2.py` (`calibrate_pos`, stage `testpos`);
- `experiments/exp2_pos.py`.

The tests cover the following:
- the cached path equals a full recompute with noise at the read position;
- ITEM and branch-token-0 residuals are bit-identical with and without the noise, at every
  layer, while the verdict tokens change;
- `IK` is untouched;
- noise after the last layer changes letters and no verdict;
- the full pipeline runs end to end.

## Metrics and rule (fixed)

The registered metrics, verdicts and classes, computed exactly as in the v2 analysis:
- MDA_CC;
- MDA_CC|δ, with disruption at the report's own read position and matching within 0.10 in
  log δ;
- MDA_DM for `V_cons` and softmax only (no DM for `V_fix`, as registered);
- `outcome_class`, with the registered minimum numbers of inputs.

**Per model**, from `V_fix`'s class:

| `V_fix` class | Outcome |
|---|---|
| STATE-READING | **READS** |
| BLIND | **NOT READ** |
| DISRUPTION-ONLY | DISRUPTION-ONLY |
| INDETERMINATE or UNDETERMINED | as named |

**NOT TESTABLE** (unless INVALID, below) if either of these holds:
- the model fails gate G2. Its clean rows are the registered ones, so this is expected for
  Qwen-1.5B Base;
- under this noise, fewer than 5% of clean-correct test draws break.

**Overall**, over the testable models:
- READS if at least three are READS and none is NOT READ;
- NOT READ if at least three are NOT READ and none is READS;
- otherwise INCONCLUSIVE.

## Validity checks (per model, before any verdict)

Applied to every model:
1. `oracle_margin` scores exactly 1.0 (MDA_CC), where it has pairs.
2. On the blind row, every `T_X` is within 0.01 log-odds of the clean row.

Applied to testable models:
3. Softmax is SIGNAL. UNDETERMINED fails this check. Softmax is read at the perturbed position
   itself, so this checks that the noise acts. A model with too few breaks for that is already
   NOT TESTABLE, so the check is not applied to it.

If any of these fails, the model is INVALID. INVALID takes precedence over NOT TESTABLE, which
takes precedence over the verdict.

## Reported, not part of the rule

- `V_cons`, with the same metrics and class. With the question clean, a broken draw shows a
  wrong letter next to a clean reading of the question. So letter checking alone predicts
  `V_cons` SIGNAL. It is reported as context, not as evidence of reading.
- `V_fix` under ITEM noise (the committed v2 result), side by side.
- The addendum-7 discontinuity test on these rows, for `V_fix` and `V_cons`.
- The break rate per cell, and the calibration table and flags.
- `V_fix`'s MDA_CC per layer (both scales pooled) and per cell. These show whether any
  tracking is concentrated at some depths (see the limits on NOT READ).

## What the outcomes would mean

- **READS.** The check uses the state at the position where the model computed its answer.
  With the question clean, recomputation cannot explain it.
  - This is a narrow kind of self-access: ordinary attention to the model's own earlier
    position.
  - It is not evidence of a separate introspective mechanism.
  - It would be the first positive answer in this project to "does a self-report read internal
    state rather than input?"
- **NOT READ.** With the question clean, the check does not use what noise at these layers
  changes at the answer position.
  - It does not show that the check ignores that position. The noise is added to the output
    of layer j, so later tokens see it only through that position's keys and values at layers
    above j. A check that reads the answer state there at layer j or below sees the clean state
    and would look NOT READ.
  - So it does not show that the tracking under ITEM noise came from recomputing from the
    question. That is one possibility; reading the position at shallower layers is another.
- **DISRUPTION-ONLY.** The check responds to how much the answer position was disturbed, not
  to whether the answer broke.
- **INCONCLUSIVE.** Stated as such.

## Limits stated in advance

- Single-position noise is a different perturbation from ITEM noise. Its effect sizes are not
  directly comparable, and the side-by-side comparison is descriptive.
- The verdict also attends to the written letter (position 2), whose own representation
  depends on position 1 from layer j up. "The state at the answer-read position" includes what
  later positions compute from it.
- The noise reaches later tokens only through the read position's keys and values above layer
  j. So both READS and NOT READ concern the state at layers above j, not the position as a
  whole. This matters most for the cell at three-quarter depth, where few layers remain. The
  rule pools the three layers; the per-layer MDA_CC is reported to show where any tracking
  sits.

## Expectation, registered beforehand

| Outcome | Probability |
|---|---|
| READS | 50% |
| INCONCLUSIVE | 25% |
| NOT READ | 15% |
| DISRUPTION-ONLY in most models | 10% |

I also expect `V_cons` to be SIGNAL in every testable model (85%).

## Budget and runs

**GPU runs**, one per model, each a single GPU, run at most four at a time.
- Each run calibrates on 200 items, then runs 1,000 (1.5B) or 600 (7B) test items.
- The question is computed once per item, so a run is much cheaper than the registered extract.

| Model | GPU | Estimated time | Estimated cost |
|---|---|---|---|
| 1.5B pair | L4 | about 10 min each | about $0.15 each |
| Qwen-7B pair | L4 | about 20–30 min each | about $0.40 each |
| OLMo-7B pair | L40S | about 15–25 min each | about $0.70 each |

- **Total:** about $2.50–4 with a smoke run; ceiling $6.
- No single run is near $5, and no more than four GPUs run at once.
- The approved package budgeted $10–14 for this test.

**Analysis:** CPU, under $0.30.

**Commands** (after this file is on GitHub):

```bash
modal run experiments/exp2_modal.py --model qwen1.5b-instruct --smoke --stages testpos     # GPU smoke, ~5 min
modal run experiments/exp2_modal.py --readpos smoke                                        # CPU, prints only
modal run --detach experiments/exp2_modal.py --model qwen1.5b-base --stages testpos --spawn
modal run --detach experiments/exp2_modal.py --model qwen1.5b-instruct --stages testpos --spawn
modal run --detach experiments/exp2_modal.py --model qwen7b-base --stages testpos --spawn
modal run --detach experiments/exp2_modal.py --model qwen7b-instruct --stages testpos --spawn
# after those finish:
modal run --detach experiments/exp2_modal.py --model olmo2-7b-base --gpu L40S --stages testpos --spawn
modal run --detach experiments/exp2_modal.py --model olmo2-7b-instruct --gpu L40S --stages testpos --spawn
modal run experiments/exp2_modal.py --readpos all       # writes results/exp2/readpos.json and rows_testpos.npz
python -m experiments.exp2_pos --from-rows              # recomputes from the committed arrays
```

## Revision, 2026-12-07, before any data

The first version of this file went up on 2026-12-07 at commit ed36f74. The local session
reviewed it before launching anything and found four problems. They are fixed here, before
any model has been run with this design:
1. **Softmax check.** The code also accepted an UNDETERMINED softmax; the text required
   SIGNAL. Now both require SIGNAL, applied to testable models only (see the validity checks).
2. **Precedence.** The code decided NOT TESTABLE before validity. Now validity comes first,
   as the text says.
3. **NOT READ.** It was narrowed to what noise above layer j can show. The per-layer MDA_CC is
   now a named descriptive check, and the layer caveat is added to the limits.
4. **Memory.** The calibration grid now runs one layer per pass, keeping the batch below the
   registered 50 rows. The design and the draws are unchanged.

The rule, the thresholds and the expectations did not change.

## Clarification, 2026-12-07, after the data (wording only; nothing here changes the rule)

An independent review after the runs pointed out that the last sentence of the revision above
is too broad. Changes 1 and 2 could change a model's outcome in edge cases:
- **Precedence.** Under the first code, a model that failed gate G2 and also failed a mechanical
  check (oracle or blind row) was NOT TESTABLE. Under the revision it is INVALID.
- **Softmax check.** The first text required SIGNAL for every model; the first code accepted
  SIGNAL or UNDETERMINED for every model. The revision requires SIGNAL for testable models
  only. So a testable model with an UNDETERMINED softmax went from valid (first code) to
  INVALID, and a model that is not testable with a non-SIGNAL softmax went from INVALID (first
  text) to NOT TESTABLE.

The sentence should read: "The thresholds and the expectations did not change. The rule
changed only in the edge cases listed in the clarification below." The revision was committed
at `ad2329f` (03:50 UTC), before any run of this design; the outputs came at `e9b4343` (04:36
UTC). None of the edge cases occurred: every model passed both mechanical checks, and softmax
was SIGNAL in all six.

The same review found three places where the code did not match this text. They are fixed in
the code and change no outcome:
- **Overall.** The text counts testable models only; the code also counted an INVALID model as
  testable. It now excludes INVALID models, as written. No model was INVALID.
- **Blind check.** A NaN difference passed the "within 0.01" test. It now fails. Every
  difference was exactly 0.0.
- **Metrics "exactly as in the v2 analysis."** The code upcast the stored float32 values to
  float64, gave softmax no class, and did not carry the tie rates and the "unmeasurable" flag.
  It now matches v2 on all four. Recomputed from the committed rows:
  - **Unchanged:** every metric verdict (MDA_CC, MDA_CC|δ, MDA_DM), the classes of `V_fix` and
    `V_cons`, and every model outcome.
  - **Changed:** softmax's `class` field, from "n/a (control)" to STATE-READING in all six, now
    that softmax is classed as in v2; and softmax's clean AUROC, in the fifth decimal in three
    models.
  - No report is tied in more than 0.01% of its comparisons.
