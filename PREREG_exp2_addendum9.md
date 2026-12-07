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
the answer (0.51–0.53). This addendum asks whether that, and the after-answer check `V_fix`,
change when the three Instruct models are prompted in their own chat templates.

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
- **Where the template's tokens go.** They sit in the cached prefix (before the item's text)
  and in the branches. The item's own tokens are exactly the registered ITEM tokens. So the
  noise acts on the same tokens, with the same draws, as in the registered runs.
- **Where the letters are read.** At the ":" of the assistant's "Answer:", as in the plain
  format.

**Everything else is the registered design, unchanged:**
- the items, pools and the addendum-4 exclusion;
- the layers, the break-rate targets and the calibration rule, re-run in the chat format;
- K, the seeds, the cells, the blind row, the probes and the v2 analysis.

**One procedural difference.** Disruption at each report's own read position is recorded in
the test pass itself, not in a separate replay (the addendum-4 `tdelta` stage). It is the same
quantity, computed by the same code.

**Code.** Tested on tiny Qwen2 and Olmo2 models with the real Instruct tokenizers
(`tests/test_chat.py`). The tests check that:
- demo + item + branch is exactly the template's own rendering;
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

**Testable.** `IK` needs gate G2_IK and `V_fix` needs G2_V, both in the chat run. A report that
fails its gate there is NOT TESTABLE.

**INVALID.** A model is INVALID if any of the chat run's registered checks fails:
- the blind row is bit-identical to the clean row;
- `oracle_margin` is exactly 1.0;
- the strong synthetic positive control is SIGNAL;
- gate G1 passes (accuracy in range and letter mass).

INVALID comes first, then NOT TESTABLE, then the class.

**Overall, separately for `IK` (primary) and `V_fix` (secondary)**, over the models counted
(neither INVALID nor NOT TESTABLE):
- **FORMAT-ROBUST:** at least two SAME, and none HIGHER or LOWER;
- **CHAT HIGHER:** at least two HIGHER, and none LOWER;
- **CHAT LOWER:** at least two LOWER, and none HIGHER;
- **INCONCLUSIVE:** otherwise.

## Reported, not part of the rule

- Each chat run's registered classes for every report, beside the plain ones.
- Δ for `V_cons`, `V_text` and softmax.
- Clean accuracy, letter and verdict mass, the gates, and the calibration table and flags, in
  both formats.

## What the outcomes would mean

- **`IK` FORMAT-ROBUST.** The headline holds in the models' own chat templates: the plain
  format did not hide a within-question signal in the before-answer report.
- **`IK` CHAT HIGHER.** The plain format understated it. The headline must be qualified for
  Instruct models, and the chat-format numbers reported beside it.
- **`IK` CHAT LOWER.** The plain format did not understate it; if anything the reverse.
- **`V_fix`:** the same reading for the after-answer check.
- **INCONCLUSIVE:** stated as such.

## Limits stated in advance

- Only the three Instruct models; Base models have no chat template.
- One rendering of the conversation. The added answer instruction and the demonstrations as
  turns are choices, and other renderings could differ.
- The noise scales are recalibrated in the chat format to the same break-rate targets. So the
  comparison holds the break rate fixed, not the absolute noise.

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
