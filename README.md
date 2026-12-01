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
| exp2 | Do real LLMs' native verbal self-reports track their own perturbed answer state? | [done](results/exp2/RESULTS.md): across questions the reports predict correctness; within a question they barely track it. The answer-blind report ("can you answer this?") scores 0.50–0.53 everywhere. Checking a fixed written answer (0.55–0.63) and softmax confidence (0.62–0.67) track the perturbed state modestly. A model checking its own perturbed answer does worse than an unperturbed copy judging the same letter. Qwen2.5 1.5B/7B and OLMo-2-7B, Base and Instruct. |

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

## License

MIT; see [LICENSE](LICENSE).
