# Related work (checked 2026-11-30)

Each entry was opened at its primary source (arXiv abstract page, and full text where noted)
by an AI checking agent. No person has yet read each source against these summaries; do that
before citing any claim below. Findings are paraphrased from the papers; anything not opened is
not listed. This list started from an LLM-written literature summary, and the corrections to
that summary are recorded at the end.

## Models, data and prompt sources

Checked against the arXiv API on 2026-12-01: title, first author and date.

- **Hendrycks et al. (2021), "Measuring Massive Multitask Language Understanding"**,
  arXiv:2009.03300. MMLU, the exp2 dataset.
- **Qwen Team (2024), "Qwen2.5 Technical Report"**, arXiv:2412.15115. The Qwen2.5 models.
- **Team OLMo (2024), "2 OLMo 2 Furious"**, arXiv:2501.00656. The OLMo-2-1124-7B models.
- **Kadavath et al. (2022), "Language Models (Mostly) Know What They Know"**, arXiv:2207.05221.
  It introduces P(IK) and P(True) self-evaluation, which exp2's `IK` and `V` prompts adapt.

## Closest to exp0 (is a calibrated report reading the model, or the input?)

- **Singh, Linzen & Ravfogel, "Can LLMs Introspect? A Reality Check"**, arXiv:2605.26242
  (COLM 2026 per the arXiv comment). Classifiers that see only the input match models'
  in-context predictions of labels derived from their own hidden states. Models also cannot
  reliably tell internal activation tampering from input manipulation, which the authors read as
  generic anomaly detection. *exp0's P2 (input-only observer matches the final-layer probe) and
  its noise-detection finding are the same two points in a toy setting.*
- **Ashuach et al., "Masked by Consensus"**, arXiv:2604.12373. Correctness probes on a model's
  own representations show no advantage over probes on peer models' representations, except on
  items where models disagree.
- **Xiao et al., "Generalized Correctness Models"**, arXiv:2509.24988. An LLM predicts the
  correctness of its own outputs about as well as an unrelated LLM does.
- **Wang, Hong & Bagci**, arXiv:2608.17124. A conventional correctness probe "appears accurate
  only because of question-identity leakage, which vanishes under question-grouped evaluation";
  they define a leakage-free within-question ranking measure. *Matched-draw AUROC is the
  intervention-side version of this idea: hold the input fixed and rank within it.*
- **Taubenfeld et al., "Confidence Improves Self-Consistency in LLMs"**, arXiv:2502.06233, and
  **Zhou et al.**, arXiv:2610.00296. Both separate between-question from within-question
  confidence evaluation and find confidence much weaker within a question.
- **Cao et al., "LLMs Know When They Know, but Do Not Act on It"**, arXiv:2605.14186. Confidence
  helps allocate effort across problems but varies little across attempts within a problem
  (median within-problem s.d. 0.048 vs 0.270 across problems).

## Closest to exp1 (can training make a self-report track internal state, and does it transfer?)

- **Tang et al., "Interventional Training Reduces Causal Bypass in In-Context Introspection"**,
  arXiv:2610.38911. Plain supervised fine-tuning of introspectors gives "causal bypass": high
  accuracy on naturally occurring values but near-chance tracking of counterfactually injected
  ones. Training on perturbed values fixes most of it, generalises across token positions, but
  "not to neurons or layers unseen during training". *This is exp1's question (C-clean vs
  C-int, then held-out families) on real LMs and low-level signals; exp1 asks it for a
  correctness report in a model trained from scratch.*
- **Hahami, Sinha & Jain, "Introspection Fine-Tuning"**, arXiv:2607.14111. Fine-tuning small
  Llama models to localise injected perturbations works with concept steering vectors (Llama-1B
  localisation 9.6% → 60.6%) and barely with Gaussian noise (14.9%; no gain at 3B/8B). The
  authors *conjecture* that models overfit the noise distribution; they do not test it.
- **Fonseca Rivera & Africa, "Steering Awareness"**, arXiv:2511.21399, and **Li et al.,
  "Training Language Models to Explain Their Own Computations"**, arXiv:2511.08579. Fine-tuned
  self-reports of steering vectors and of patching outcomes that generalise to held-out
  concepts and queries.

## Mechanism and training stage (relevant to an LLM-scale exp2)

- **Lindsey, "Emergent Introspective Awareness in Large Language Models"**, arXiv:2601.01828
  (Anthropic web release October 2025). Claude models sometimes notice and name injected
  concepts, about 20% of trials at the best layer and strength; described as highly unreliable.
- **Macar et al., "Mechanisms of Introspective Awareness"**, arXiv:2603.21396 (ICML 2026).
  In Gemma3-27B, injection detection runs through MLPs near 70% depth, and that circuit is
  absent in the base model. Across OLMo-3.1-32B checkpoints, only the DPO stage gives accurate
  discrimination. Ablating refusal directions raises detection from 10.8% to 63.8% while false
  positives rise from 0% to 7.3%. Detection and identification use largely distinct mechanisms.
- **Lederman & Mahowald, "Emergent Introspection in AI is Content-Agnostic"**,
  arXiv:2603.05414. In Qwen3-235B and Llama 3.1 405B, detection is far more frequent than
  correct identification (Qwen: up to 53.9% vs 13.9%), and wrong guesses default to common
  concrete words (74.8% of Qwen's wrong identifications are "apple").
- **Kumaran et al., "How do LLMs Compute Verbal Confidence"**, arXiv:2603.17839 (ICML 2026).
  Confidence is computed during answer generation, cached at the first post-answer position and
  retrieved at the verbalisation site.
- **Seo et al., "ADVICE"**, arXiv:2510.10913. Identifies answer-independence, the failure to
  condition confidence on the model's own answer, as a primary driver of overconfidence.
- **Miao & Ungar, "Closing the Confidence-Faithfulness Gap"**, arXiv:2603.25052. Probe
  directions for accuracy and for verbalised confidence are nearly orthogonal (cosine < 0.04),
  and become opposed when the model answers and rates confidence in one pass (peak +0.26 →
  −0.63, at different layers).

## What this means for mirror

- exp0's two headline points are **convergent with Singh et al.**, not new. What exp0 adds is a
  fully controlled demonstration, and a concrete trap: a probe *trained under intervention*
  passes a naive sensitivity metric while a matched-draw control shows it is blind.
- exp1 overlaps **Tang et al.** in design. Its distinct pieces are the correctness target (a
  property of the whole computation, not one neuron or feature), training from scratch, the
  within-input ranking loss, and transfer across intervention *mechanisms* (noise → patching,
  ablation) rather than across sites.
- Matched-draw AUROC belongs to the same family as the within-question measures of Wang et al.
  and Taubenfeld et al.

## Corrections to the summary this list started from

- Lederman & Mahowald is dated March 2026, not November 2026, and its title does not mention
  stress tests. No "~80% identification failure" figure appears in it.
- Macar et al.: false positives do increase under refusal-direction ablation (0% → 7.3%), so
  "zero false-positive increase" is wrong. The circuit analysis is on Gemma3-27B only; the
  SFT-vs-DPO result is behavioural and on OLMo-3.1-32B.
- Tang et al. describe "overlapping but distinct attention heads", not separate gating and
  endogenous heads, and say interventional training fixes "most of" the bypass.
- Hahami et al.'s noise-overfitting explanation is a one-sentence conjecture.
- The summary described exp1 as feeding the answer back before the report (`problem = answer ?`).
  exp1 does not: the report position follows `=` directly and never sees the answer token.
