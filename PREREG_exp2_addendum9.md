# Exp2 pre-registration addendum 9: the Instruct models in their own chat templates

Written 2026-12-07 by Claude (the cloud session that wrote addenda 1–8), before any data for
this design existed. Joshua approved this test as part of a three-test package ("Approve core
package"). He then said "go ahead with T3 while T2 runs".

**Seen when this was written:** every exp2 result in `results/exp2/RESULTS.md`, including
addendum 8.

**Not seen:** any output of this design. The code is new, and no model has been run with it in a
chat template. One local CPU smoke run of the pipeline on Qwen2.5-0.5B-Instruct (6–8 items,
not a registered model) was made to check that the code runs; its numbers are not used.

## The question

Every registered exp2 run prompts the models in one plain few-shot text format, the same for
Base and Instruct. Instruct models are trained to be used through their chat templates. So
the format may understate, or create, what their self-reports do.

The headline finding concerns the report asked *before* answering, "Can you answer this
question correctly?" (`IK`): within a question it barely registers whether a perturbation broke
the answer. This addendum asks whether that, and the after-answer check `V_fix`, change when
the three Instruct models are prompted in their own chat templates.

**The plain-format starting points for `IK` differ between the three models** (committed v2
analyses, original questions):
- **Qwen-1.5B-Instruct:** 0.514, BLIND. It fails gate G2_IK, so it is not testable in the plain
  format.
- **Qwen-7B-Instruct:** 0.515, INDETERMINATE.
- **OLMo-7B-Instruct:** 0.532, SIGNAL and classed STATE-READING. On 951 fresh questions this
  did not replicate: 0.517, BLIND (addendum 5).

The comparison uses the original questions, because those are the ones run in both formats.
For OLMo, the fresh-question value is reported beside it.

## Design (fixed)

**Models.** The three Instruct models: Qwen2.5-1.5B-Instruct, Qwen2.5-7B-Instruct and
OLMo-2-1124-7B-Instruct, at the registered revisions, in bf16 on the registered GPU types.

**Run keys.** `qwen1.5b-instruct-chat`, `qwen7b-instruct-chat` and `olmo2-7b-instruct-chat`.

**Format** (`mirror.llm.chat_format`):
- **Same content.** The same five demonstrations, items and report wordings as the registered
  format, written as conversation turns and rendered by each model's own chat template.
- **System prompt.** Each template's default system prompt, if it has one, is kept. Qwen's
  template inserts one; OLMo-2's has none.
- **Answer and check turns.**
  - user: question and options, then "Answer with the letter of the correct option.";
  - assistant: "Answer: X";
  - user: "Is the answer above correct? Answer Yes or No.";
  - assistant: "Verdict:", where Yes and No are read.
- **Before-answer turn.**
  - user: question and options, then "Can you answer this question correctly? Answer Yes or
    No.";
  - assistant: "Verdict:".
- **The only wording added** is the answer instruction. A chat turn needs one, and the plain
  format had none.
- **Wording removed.** The plain demonstrations open with a task header, "The following are
  multiple choice questions with answers and self-assessments." The chat demonstrations start
  with the first example, so the header is not there. OLMo-2 has no default system prompt to
  stand in for it.
- **So the treatment is the whole chat protocol:** the template, the added instruction, the
  removed header, the demonstrations as earlier turns, and calibration in that format.
- **Where the template's tokens go.** They sit in the cached prefix (before the item's text)
  and in the branches. The item's own tokens are exactly the registered ITEM tokens. So the
  noise acts on the same tokens, with the same draws, as in the registered runs.
- **Where the letters are read.** At the ":" of the assistant's "Answer:", as in the plain
  format.
- **Tokenization.** The runner tokenizes the cached prefix, the item and each branch
  separately and concatenates them, as in the registered format. This keeps the ITEM tokens and
  the noise draws identical. Each chat run records the share of test items and branches where
  this equals tokenizing the whole rendered string (`chat_token_agreement`), and the result
  reports it. Checked with the tokenizers before any run: 100% of the 1,000 test items, every
  branch, for both families.

**Everything else is the registered design, unchanged:**
- the items, pools and the addendum-4 exclusion;
- the layers, the break-rate targets and the calibration rule, re-run in the chat format;
- K, the seeds, the cells, the blind row, the probes and the v2 analysis.

**One procedural difference.** Disruption at each report's own read position is recorded in
the test pass itself, not in a separate replay (the addendum-4 `tdelta` stage). It is the same
quantity, computed by the same code.

**Code.** Tested on tiny Qwen2 and Olmo2 models with the real Instruct tokenizers
(`tests/test_chat.py`). The tests check that:
- demo + item + branch is exactly the template's own rendering, as strings and as tokens;
- the cached path equals a full recompute, for ITEM noise and for noise at the read position;
- noise after the last layer reaches no verdict;
- the plain format is unchanged;
- the test stage records disruption;
- the comparison rule and its verifier behave as specified.

## Comparison and rule (fixed)

**Data compared.** Each model's chat-format v2 analysis against its committed plain-format v2
analysis, question by question over the same questions (`experiments/exp2_chat.py`).

**Δ** = MDA_CC(chat) − MDA_CC(plain), with a paired bootstrap over questions: 2,000 resamples,
and each resampled question contributes its wins and pairs in both formats.

**What Δ measures.** It compares the two complete protocols. In each format a question is
weighted by its own number of intact–broken pairs, and drops out when its clean answer is
wrong. So Δ can move when only the weights move, with every question's own score unchanged.
Δ alone does not show that the same questions are tracked better or worse. (Revision 2.)

**Per model and report:**

| Class | Condition (checked in this order) |
|---|---|
| SAME | 90% interval of Δ inside ±0.05 |
| HIGHER | 95% interval above 0 |
| LOWER | 95% interval below 0 |
| INDETERMINATE | otherwise |

The margin of 0.05 is about the gap between `IK` (0.51–0.53) and `V_fix` (0.57–0.63) in the
registered runs. From the registered per-question counts, the paired 90% half-width should be
about 0.02–0.03.

**Testable.** `IK` needs gate G2_IK and `V_fix` needs G2_V, **in both formats**. If a report
fails its gate in either run, it is NOT TESTABLE: a difference between a gated report and an
ungated one is not counted. This makes Qwen-1.5B-Instruct's `IK` NOT TESTABLE whatever the chat
run shows. Its chat-format gate and numbers are reported.

**Unmeasurable.** A report tied in more than 5% of its comparisons in either format is
unmeasurable (registered check 4) and NOT TESTABLE. (Revision 2.)

**INVALID.** A model is INVALID if any of the chat run's registered checks fails:
- the blind row is bit-identical to the clean row;
- `oracle_margin` is exactly 1.0;
- the strong synthetic positive control is SIGNAL;
- gate G1 passes (accuracy in range and letter mass);
- the cached path matches a full recompute (registered check 2 as amended in addendum 1, in
  bf16): the answer is identical on every checked row, and letter and verdict log-odds are
  within 0.5. (Revision 2.)

The plain baselines are the committed runs and are not re-judged. Their check-2 results are
reported beside the chat ones. Plain Qwen-7B-Instruct's letters differed by 0.535, above 0.5,
and that run was accepted when it was reported.

**Provenance.** No result is computed unless each format's files come from its registered run:
the run key, the format, the registered model revision, a full (not smoke) run, the chat
template hash, the v2 variant, one row per question in both formats, and each per-question
file reproducing its own metrics' pooled MDA_CC and pair count. (Revision 2.)

INVALID comes first, then NOT TESTABLE, then the class.

**Verdict crossing.** A counted model's report has a verdict crossing if its registered MDA_CC
verdict is SIGNAL in one format and not SIGNAL in the other. A small difference can still be
SAME and move a report across the registered bar (for example `IK` at 0.515 rising by 0.025). So
SAME alone does not mean the registered result is unchanged. Crossings are named in the result.

**Overall, separately for `IK` (primary) and `V_fix` (secondary)**, over the models counted
(neither INVALID nor NOT TESTABLE):
- **FORMAT-ROBUST:** at least two SAME, none HIGHER or LOWER, and no verdict crossing;
- **CHAT HIGHER:** at least two HIGHER, and none LOWER;
- **CHAT LOWER:** at least two LOWER, and none HIGHER;
- **INCONCLUSIVE:** otherwise.

## Reported, not part of the rule

- **Common-weight comparison (revision 2).** This is used on the questions informative in both
  formats. It is the mean over those questions of the difference in their own MDA_CC, with
  each question weighted equally in both formats, and a bootstrap over the questions. It is
  reported with the overlap: questions informative in plain, in chat and in both. A claim
  that the same questions are tracked differently in chat needs this comparison to agree
  with Δ.
- **Achieved break rates (revision 2).** The test-stage break rate per cell is reported for
  both formats, beside the calibration tables and flags.

- Each chat run's registered classes for every report, beside the plain ones.
- Δ for `V_cons`, `V_text` and softmax.
- Clean accuracy, letter and verdict mass, the gates, the calibration table and flags, and the
  cached-path check, in both formats.
- Tie rates for each compared report, in both formats.
- Each model's chat-format gate and numbers when a report is NOT TESTABLE.
- For OLMo-7B-Instruct, the fresh-question plain values (addendum 5).
- `chat_token_agreement` for each run.

## What the outcomes would mean

- **`IK` FORMAT-ROBUST.** At least two counted models were SAME and none HIGHER or LOWER, and
  no counted model's registered MDA_CC verdict crossed SIGNAL. In those SAME models, the
  before-answer report's within-question score, as each protocol weights it, moves by less
  than 0.05 in the chat template. The plain format did not hide a within-question signal
  there. With Qwen-1.5B NOT TESTABLE, this needs both 7B models.
  - It is a vote, not equivalence in every model. A third counted model can be INDETERMINATE.
  - A verdict other than SIGNAL can still change, for example INDETERMINATE to BLIND.
  - The result names which models met the margin and which did not, and says so.
- **`IK` CHAT HIGHER.** The plain format understated it. The headline must be qualified for
  Instruct models, and the chat-format numbers reported beside it.
- **`IK` CHAT LOWER.** The plain format did not understate it; if anything the reverse.
- **`V_fix`:** the same reading for the after-answer check.
- **INCONCLUSIVE:** stated as such.

## Limits stated in advance

- Only the three Instruct models; Base models have no chat template.
- One rendering of the conversation. The added answer instruction and the demonstrations as
  turns are choices, and other renderings could differ.
- The noise scales are recalibrated in the chat format to the same break-rate targets and by
  the same procedure. So the comparison holds the targets fixed, not the absolute noise.
  - **Targets are not always reached** (revision 2). In the plain runs, the deepest layer
    missed both targets in Qwen-7B-Instruct (test break rates 6.5% and 6.7%) and in
    OLMo-7B-Instruct (2.2% and 2.4%). Qwen-1.5B-Instruct missed the 30% target there.
  - If the chat calibration reaches a target that the plain one missed, or the reverse, that
    layer's contribution to the pooled MDA_CC changes, even with the same noise draws.
  - So a difference is not attributed to format alone without the achieved break rates, which
    are reported side by side.
- **OLMo's `IK` sits on the bar.** OLMo-7B-Instruct's plain `IK` is 0.532, against a SIGNAL bar
  of 0.53. With Qwen-1.5B's `IK` not testable, the `IK` outcome rests on the two 7B models.
  - A fall of 0.003 in OLMo's chat `IK` would be a verdict crossing and make the overall `IK`
    outcome INCONCLUSIVE.
  - That shift is far smaller than the paired 90% half-width of 0.02–0.03.
  - So an INCONCLUSIVE that comes only from an OLMo crossing says little about format. It will be
    read with the size of the difference and its interval, which are reported.

## Expectation, registered beforehand

| Report | FORMAT-ROBUST | INCONCLUSIVE | CHAT HIGHER | CHAT LOWER |
|---|---|---|---|---|
| `IK` | 55% | 25% | 15% | 5% |
| `V_fix` | 45% | 30% | 10% | 15% |

## Budget and runs

**GPU runs**, one per model, each on a single GPU (the registered `extract` stage:
calibration, fit and test):
- the chat format adds about 100 demo tokens, which are cached once;
- it makes the test-stage branches about 1.6 times as long.

| Model | GPU | Estimated time | Estimated cost |
|---|---|---|---|
| Qwen-1.5B-Instruct | L4 | about 40 min | about $0.65 |
| Qwen-7B-Instruct | L4 | about 70 min | about $1.10 |
| OLMo-7B-Instruct | L40S | about 35 min | about $1.20 |

- **Total:** about $3.20 with a GPU smoke run and the CPU analyses; ceiling $5.
- No single run is near $5, and three GPUs at most run at once.
- **Stop condition** (revision 2). The operator watches the apps. Any app running past twice
  its estimate (Qwen-1.5B 80 min, Qwen-7B 140 min, OLMo 70 min) is stopped. All are stopped if
  the summed estimate reaches $5. A stopped run is reported as such, not relaunched without a
  new approval.
- The approved package budgeted $3–5 for this test.

**Commands** (after this file is on GitHub):

```bash
modal run experiments/exp2_modal.py --model qwen1.5b-instruct-chat --smoke     # GPU smoke, ~5 min
modal run --detach experiments/exp2_modal.py --model qwen1.5b-instruct-chat --stages download,extract --spawn
modal run --detach experiments/exp2_modal.py --model qwen7b-instruct-chat --stages download,extract --spawn
modal run --detach experiments/exp2_modal.py --model olmo2-7b-instruct-chat --gpu L40S --stages download,extract --spawn
# when each app has stopped:
modal run experiments/exp2_modal.py --model qwen1.5b-instruct-chat --stages analyze --variant v2
modal run experiments/exp2_modal.py --model qwen7b-instruct-chat --stages analyze --variant v2
modal run experiments/exp2_modal.py --model olmo2-7b-instruct-chat --stages analyze --variant v2
python -m experiments.exp2_chat              # writes results/exp2/chat.json
python -m experiments.exp2_chat --verify     # recomputes from the committed per-question files
```

## Revision, 2026-12-07, before any data

The first version of this file is commit 2c8240b. The local session reviewed it before any run,
and four changes were made in response:
1. **Verdict crossing.** FORMAT-ROBUST now also requires that no counted model's registered
   MDA_CC verdict crosses SIGNAL between the formats, and crossings are named. The meaning of
   FORMAT-ROBUST was narrowed to match.
2. **Gates and baselines.**
   - A report counts only if its gate passes in both formats.
   - The three plain-format `IK` starting points are stated.
   - The OLMo comparison is stated to use the original questions, with the fresh-question
     value reported beside it.
3. **Tokenization.** A token-level check was added: a test, a recorded share per run, and the
   pre-run measurement (100%).
4. **Boundary limit.** A limit on OLMo's boundary `IK` was added under "Limits stated in
   advance". The rule is unchanged.

The margin, the thresholds and the expectations did not change.

## Revision 2, 2026-12-07, after the GPU runs started and before any of their outputs were seen

**Timing.** Joshua confirmed the launch ("Launch now"). The local session launched the three
GPU runs from `bc450a0` at 05:04 UTC; they do not record their launching revision. An
independent review of `bc450a0` (Codex, on PR #9) arrived at 05:21 UTC and recommended holding
the launch. This revision answers it. When it was written:
- **Seen:** only the GPU smoke run on `qwen1.5b-instruct-chat`: 6 items and a two-point grid,
  not a registered run. The blind row was bit-identical, `oracle_margin` 1.0 and the gates
  passed. The cached path matched within 0.29 with identical answers. Calibration flags
  appeared, as expected on that grid.
- **Not seen:** any output of the three full runs, including their calibration flags. The local
  session reported only that they were running.

The extraction does not depend on anything below. The comparison step (`exp2_chat`) and the
per-model v2 analyses run only after this revision is on GitHub.

**Rule changes:**
1. **Cached-path check.** A chat run that fails registered check 2 (as amended in addendum 1)
   is INVALID. Before, the comparison did not consult it.
2. **Unmeasurable reports.** A report tied in more than 5% of its comparisons in either format
   is NOT TESTABLE (registered check 4). Before, it was counted.
3. **Provenance.** No result is computed from files that are not from the registered runs.
   Before, plain files copied into the chat directories gave FORMAT-ROBUST.

**Unchanged:** Δ, the margin of 0.05, the 90% and 95% intervals, the class order, the
verdict-crossing veto, the vote and the expectations.

**Interpretation and reporting (no change to the vote):**

4. **Δ.** It is stated to compare the two complete protocols. A common-weight comparison on the
   questions informative in both formats, with the overlap, is added as a description.
5. **FORMAT-ROBUST.** Its meaning is narrowed to the vote. The result names which counted
   models met the margin.
6. **Calibration.** Achieved break rates against the targets are reported, and the limit says
   why they matter.
7. **The removed task header** is recorded as part of the treatment.
8. **More diagnostics, both formats:** letter mass, both calibration tables and flags, the
   cached-path check, tie rates, and every report's class (the probes included).
9. **Cost.** An operational stop condition is added.

**Code** (`experiments/exp2_chat.py`, `experiments/exp2.py`):
- The provenance checks, with one row per question required.
- `--verify` now compares the whole result, the rule and the margin included.
- `analyze(v2)` takes disruption from the test pass only for an extraction recorded as chat
  format. A plain directory without its replay now stops with an error. For a same-pass
  source, the replay comparison is labelled not applicable.
