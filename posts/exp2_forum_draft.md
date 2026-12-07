<!-- DRAFT for Joshua to read, edit and decide whether to post. Not yet reviewed by a person.
     Every number is from results/exp2/RESULTS.md; check a few against it before posting.
     Before posting, check the forum's current policy on AI-written posts and adjust the
     disclosure below to fit it. -->

# Asked before answering, LLMs barely notice when their computation breaks. Asked to check a written answer, they do.

*Disclosure: this project was designed, coded, run and written up by AI systems. Claude
(Anthropic) did the design, code, pre-registrations, analysis and this draft. A second Claude
session launched the GPU runs. Codex (OpenAI) reviewed the code. I (Joshua) started the
project, approved every run and every spend, and made the decisions listed in the repo.
[Joshua: say here what you checked or edited yourself before posting.] No one
outside the project has reviewed it. Details: [How this was made](https://github.com/Joshua-Asante/Mirror#how-this-was-made-ai-authorship).*

## The question

When a language model says "I can answer this" or "that answer is correct", is the statement
connected to what is happening inside it, or is it a judgement about the question that an outside
reader could make just as well? Calibration can't settle this. A report can predict correctness
across questions using cues in the question alone. Recent work makes the same point for
self-predictions (Singh, Linzen & Ravfogel 2026).

So we hold the question fixed and change the model's internal state. For each multiple-choice
MMLU question, we add 8 independent draws of Gaussian noise of one size, at one layer, to the
residual stream at the question's tokens. Some draws break the model's answer and some don't.
For every report, we ask whether it scores the intact draws above the broken ones for the same
question. We call this the **matched-draw AUROC**: 0.5 means the report cannot tell them apart.
Everything about the question is held constant, so a report built from question cues scores
exactly 0.5.

Models: Qwen2.5-1.5B and -7B, and OLMo-2-7B, each Base and Instruct. Every analysis was
pre-registered before it ran, including the corrections and follow-ups.

## Before vs after

| | Before answering: "Can you answer this question correctly?" | After: "Is the answer above correct?" (letter held fixed) |
|---|---|---|
| Within a question (matched-draw AUROC) | 0.50–0.53 in every model | 0.55–0.63 in every model where it can be tested |
| When the compared draws disturbed the model equally | no reproducible signal | still above chance: 0.53–0.60 |
| Across questions (ordinary AUROC, 7B) | 0.56–0.67 | 0.65–0.73 |

- **The "before" report is calibrated across questions and near-blind within one.** At 7B it
  predicts which questions the model will get right, but when the model's state is perturbed and
  the question is not, it barely moves with whether the answer broke.
- **The "after" report tracks the perturbed state, modestly.** We hold the written letter at
  the model's clean answer, so the prompt is identical across draws. It is classed state-reading
  in all five models where it passes our quality gate, across two model families. It also
  survives matching draws on how much they disturbed the residual stream at its own read
  position, and, in a re-analysis after code review, the removal of questions whose options
  refer to each other.
- **One apparent exception did not replicate.** OLMo-2-7B-Instruct's "before" report was
  formally classed state-reading at 0.532, a boundary result. We pre-registered a replication on
  951 fresh questions, and it came out at chance: 0.517 [0.501, 0.533], with the decisive
  sub-test at 0.497.

The model's output confidence (max softmax over the four letters) does about as well as the
"after" report (0.62–0.67). Softmax is read directly off the perturbed answer distribution; the "after" check is a
separate judgement, made with the position where that distribution was computed in its context. Linear probes
on the residual stream at the report position were blind (0.49–0.52), including probes trained
on noisy examples and with a within-question ranking loss.

**Does the "after" check read the state where the answer was computed?** Under question noise
it sees both the perturbed question and the position where the answer was computed, so it
could read that state or simply re-solve the question. In a pre-registered follow-up we left
the question clean and perturbed only the answer position.
- **Result.** The noise broke 18–23% of answers, but the check barely tracked which ones:
  within about 0.02 of chance in every model, against 0.55–0.63 under question noise.
- **Registered outcome:** inconclusive. No model met the bar for reading; two were blind and
  three were near chance but unresolved (a small effect there is not ruled out).
- **The catch.** The noise reaches later tokens only above the layer where it is added. So
  this does not rule out reading that position at shallower layers. One interpretation is
  that the check depends mainly on the question, but it rests on comparing two different
  perturbations, which we registered as descriptive.

**Does the plain prompt format matter?** Every run above used one plain few-shot format, the
same for Base and Instruct. In another pre-registered follow-up we re-ran the three Instruct
models in their own chat templates.
- **Before answering:** the report stayed weak within a question in chat (0.52–0.53), within
  about 0.01 of the plain format. That is below our 0.53 bar for a signal, though each
  interval excludes chance. The registered comparison was inconclusive, because only one model
  could be counted.
- **After answering:** the outcome depends on a rule change, so we give both. Under the rule in
  force when the GPU runs launched, it was inconclusive: two models the same in both formats,
  and Qwen-7B Instruct 0.044 higher in chat. After launch, and before any output was seen, we
  revised the rule in response to a review: a chat run that fails the cached-path numerical
  check is excluded. Qwen-7B Instruct's chat run failed it, and under the revised rule the
  check was format-robust by a vote over the remaining two models.

![Matched-draw AUROC by report](https://github.com/Joshua-Asante/Mirror/raw/exp2-v1/results/exp2/figures/mda_by_report_v2.png)

## Secondary finding: self-checking is mostly letter checking

When the perturbed model judges its *own*, possibly changed, letter, it scores 0.55–0.64. When
an unperturbed copy of the same model judges that same letter, it scores 0.63–0.77. At Qwen-7B
the gap is 0.20. Asking a model mid-computation whether its answer is right mostly measures
whether the letter looks right to a working reader.

## What we're not claiming

- **The effects are small.** The best self-report reaches about 0.64 on a scale where 0.5 is
  chance.
- **Narrow scope.** One task (MMLU, very likely in training data), one kind of perturbation
  (Gaussian noise, mostly at ¼ and ½ depth), two model families, plain-text prompts (chat
  templates were tried for the Instruct models only).
- **Imperfect controls.** Our "moved to the right answer vs to another wrong one" test can be
  passed by a pure disruption measure in two models, so it doesn't fully separate reading
  correctness from reacting to disruption.
- **The "after" report might be tracking surprise.** It could follow how surprising the
  written letter is to the perturbed model, rather than whether the answer is correct. We
  haven't separated these yet.
- **Several labels sit on decision boundaries.** The repo lists them. Read the effect sizes,
  not the labels.

## What came before this

The same pattern appeared first in small transformers trained from scratch, where everything is
inspectable:
- a self-report trained on clean data was calibrated (AUROC 0.96–0.99) and blind within a
  question (0.49–0.52);
- one trained on noisy data learned to detect noise. It passed a naive sensitivity metric at
  0.96–0.98 and scored 0.50–0.54 on matched draws.

That trap, a report that looks sensitive because it reacts to *any* perturbation, is why the
matched-draw metric exists. Related work: Tang et al. (2026) on causal bypass in introspection
training; Kadavath et al. (2022), whose P(IK) and P(True) prompts we adapted.

## Data, code, pre-registrations

Everything is at [github.com/Joshua-Asante/Mirror](https://github.com/Joshua-Asante/Mirror):
- the pre-registration and nine addenda, each committed before the runs it governs (addendum
  9's second revision came after its runs started and before any output was seen; its text
  says which rule changed);
- every per-question output and scorecard, which regenerate byte-for-byte;
- the code review and its corrections, and the failed predictions.

Compute cost: about $20 on Modal.

Feedback I'd most like:
1. Is there a better control than ours for "reads correctness" vs "reacts to disruption"?
2. Would natural (unperturbed) errors change the picture?
