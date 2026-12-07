# mirror

An introspection lab for small transformers.

**Question:** when a model reports on itself ("I'll get this right", "I used
this cue"), is the report connected to the model's internal state, or is it a
plausible story learned from the inputs?

Large models can't answer this about themselves from the inside. Here we train
small models from scratch, where the internals are fully known. We give them a
self-report channel, then **intervene on their internals without changing the
input**. A report that reads internal state should move with the intervention;
one that only learned which inputs are hard cannot.

## Method

1. Tasks where internal ground truth is controllable (what the model computes,
   which cue it uses, whether it will be right).
2. Report mechanisms of increasing "selfness": an external observer that sees
   only the input, linear probes at each layer, the model's own output
   confidence, and later a self-report emitted by the model as tokens.
3. Faithfulness tests by intervention: noise, ablation and activation patching.
4. Every experiment is pre-registered in a `PREREG_*.md` committed before it runs.
   Results, including failed predictions, land in `results/`.

## Experiments

| ID | Question | Status |
|---|---|---|
| exp0 | Can a report be calibrated on clean data yet blind to the model's actual state? | [done](results/exp0/RESULTS.md): yes. On clean data an input-only observer matches the final-layer probe (P2). Under intervention the probe is no better than a random direction, and a probe trained on noise only learns to detect noise. |
| exp1 | Does the model's own token-level self-report read its state? Can training under intervention make it, and does that transfer? | [done](results/exp1/RESULTS.md): clean-trained reports are calibrated and blind; noise-trained reports learn noise detection (naive sensitivity 0.96–0.98, matched-draw AUROC 0.50–0.54). A ranking loss gave real discrimination and transfer in seed 0 only; seeds 1–2 did not replicate it. |
| exp2 | Do real LLMs' native verbal self-reports track their own perturbed answer state? | [done](results/exp2/RESULTS.md): asked *before* answering ("can you answer this?"), the self-report barely registers whether a perturbation broke the answer (0.50–0.53; the one boundary exception did not replicate on fresh questions). Asked *after*, to check a written answer, it does, modestly (0.55–0.63, state-reading in every testable model, robust to the review corrections). Whether it registers the flip itself, or is a graded readout of how the displayed letter stands in the perturbed answer distribution, is unresolved: a pre-registered test (addendum 6) was inconclusive, with no model meeting its bar for added signal, two of five meeting its bar for a graded readout, and three remaining inconclusive; a discontinuity test at the flip (addendum 7) found it changes smoothly through the flip, with no step, pooled over five models (individually, one model smooth and four indeterminate), while the model's check on its *own* letter does step: it scores the gold letter above an equally probable wrong one (why is unresolved). With the question clean and only the answer position perturbed (addendum 8), the check barely tracks whether the answer broke (within about 0.02 of chance; inconclusive by the registered rule: no model meets the bar for reading that state, two are blind to it, and three are unresolved, where a small effect is not ruled out), so this test gives no evidence that it reads the answer-time state rather than the question; the contrast with question noise is descriptive, since the two perturbations differ. In their own chat templates (addendum 9), the Instruct models' before-answer report stayed weak (0.52–0.53: below the SIGNAL cutoff, though above chance; within about 0.01 of the plain format; inconclusive by the registered rule, with only one model countable). The after-answer check was format-robust under the revised rule, by a vote over two models, and inconclusive under the rule in force at launch: the revision, made after the GPU runs started and before any output was seen, excluded a third model on a numerical check, and that model was 0.044 higher in chat. Self-checking is mostly letter checking. Qwen2.5 1.5B/7B and OLMo-2-7B, Base and Instruct. |

## Reproducing

Full instructions, including exp2 on Modal: [REPRODUCE.md](REPRODUCE.md).


```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements.txt
python -m pytest -q
python -m experiments.exp0 --seed 0 --out results/exp0/seed0   # ~3 min on 4 CPU cores
```

Prior work, checked against primary sources by AI agents (not yet by a person): [RELATED_WORK.md](RELATED_WORK.md).

Code: `mirror/` (task, a hand-written transformer with residual-stream hooks, reports,
interventions, metrics) and `experiments/` (one runner per experiment, plus figures).

## How this was made: AI authorship

This project was designed, coded, run and written up by AI systems. Joshua Asante, who owns the
repository, started it, made the decisions and approved every spend.

| Part | Done by |
|---|---|
| Original question, README and exp0 pre-registration (2026-10-16); the first exp0 run ([PR #1](https://github.com/Joshua-Asante/Mirror/pull/1)) | Claude (Anthropic), in an earlier Claude Code session |
| Sweep runner ([PR #3](https://github.com/Joshua-Asante/Mirror/pull/3)) | Prepared by Claude as a handoff to Codex (OpenAI) |
| exp0 replication, exp1 and exp2 ([PR #4](https://github.com/Joshua-Asante/Mirror/pull/4)): design, code, pre-registrations and addenda, analysis, figures and write-ups | Claude, in a Claude Code cloud session. Sub-agents of that session drafted and critiqued the exp2 design options and checked the cited papers. |
| Launching every exp2 GPU run on Modal; the Windows and Modal test runs; a pre-publication audit | A separate Claude Code session on Joshua's computer |
| exp2 addendum 6: pre-registration, analysis code, run and write-up | That same Claude Code session on Joshua's computer, after the cloud session was no longer available |
| Code review of PR #4 and of PR #6 (exp2 addendum 6) | Codex (OpenAI), posted under Joshua's GitHub account |
| Outside reviews of the exp2 write-up that prompted addendum 3, and of the forum draft that prompted addendum 6 | Gemini (Google), pasted in by Joshua |
| Choosing to start the project and how much freedom to give; approving every GPU spend; choosing the licence, venue, lead finding and whether to replicate; relaying reviews | Joshua Asante |

- No human outside the project has reviewed the code, data or conclusions.
- Citations and the summaries in `RELATED_WORK.md` were checked against primary sources by AI
  agents, not yet by a person.
- Each pre-registration says who wrote it. `PREREG_exp0.md` was written by Claude.
- PR comments ending "Generated by Claude Code" were written by Claude, even where they appear
  under Joshua's GitHub account.

## License

MIT; see [LICENSE](LICENSE).
