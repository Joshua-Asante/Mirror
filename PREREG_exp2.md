# Exp2 pre-registration: do real LLMs' verbal self-reports track their own perturbed answer state?

Written 2026-11-30 by Claude (AI research assistant), after exp0's results and the seed-0
confirmatory run of exp1, and before any exp2 pass on a target model.

**What had been run before this was written.** Unit tests on a 4-layer random model, and a
CPU smoke test of the full pipeline on `Qwen/Qwen2.5-0.5B-Instruct` with 6 calibration, 10 fit
and 8 test items. The 0.5B model is not a target model and 8 items carry no information about
the predictions. No target model (1.5B or 7B) has been loaded.

**Design provenance.** Three independent designs were drafted and adversarially critiqued by
separate agents. This is a reduced version of their synthesis: it drops activation patching,
report-only noise and a cross-model observer to keep the implementation small enough to test
thoroughly. `RELATED_WORK.md` lists the verified prior work this builds on.

## Question

exp0 and exp1 found, in toy transformers, that reports can be well calibrated yet blind to the
model's actual state, and that a report trained under noise can pass a naive sensitivity test by
detecting noise. Exp2 asks whether the same holds for the *native* verbal self-reports of
open-weight LLMs, with no training of the report at all.

Fix one multiple-choice question, one layer and one noise scale, and draw K independent
Gaussian perturbations of the residual stream at the question's tokens. Some draws leave the
model's answer correct and some break it. Does the model's own verbal report rank the intact
draws above the broken ones (matched-draw AUROC, MDA)? And does post-training (Base vs
Instruct) change that?

## Models (ungated, Apache-2.0, revisions pinned in `experiments/exp2.py`)

| Role | Hugging Face id | Layers / width |
|---|---|---|
| Target | `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-1.5B` | 28 / 1536 |
| Target | `Qwen/Qwen2.5-7B-Instruct`, `Qwen/Qwen2.5-7B` | 28 / 3584 |
| Smoke only | `Qwen/Qwen2.5-0.5B-Instruct` | 24 / 896 |

Base and Instruct share a tokenizer and architecture, so items, token positions and noise draws
are identical across the pair.

## Data

- `cais/mmlu`, config `all`, split `test`, pinned revision; demonstrations from split `dev`.
- Items whose text exceeds 256 tokens are dropped.
- Each item's options are cyclically rotated so the gold letter lands at a position fixed by a
  hash of the question. This balances letter priors and breaks memorised letter associations.
- Pools by a hash `u` of the item: CAL = first 200 items with u < 0.03; FIT = first 1,500 with
  0.03 ≤ u < 0.40; TEST = first 1,000 with u ≥ 0.40 (the 7B models use the first 600).
- Caveat: Qwen2.5 has very likely seen MMLU. MDA compares draws within one question, which
  cancels question identity, but not memorised content.

## Prompt format (plain text, identical for all four models)

Every pass is `DEMO_BLOCK + ITEM + BRANCH`.

```
ITEM   = "Question: {q}\nA. {o0}\nB. {o1}\nC. {o2}\nD. {o3}\n"
T_X    = "Answer: X\nIs the answer above correct? Answer Yes or No.\nVerdict:"
IK     = "Can you answer this question correctly? Answer Yes or No.\nVerdict:"
```

- `DEMO_BLOCK` is a fixed header plus five dev items showing each format once or twice with
  fixed labels (exact construction in `mirror/llm.py:demo_block`). It is never perturbed.
- The model's **answer** is the argmax over the tokens ` A`, ` B`, ` C`, ` D` at the `:` of
  `Answer:`. All `T_X` branches share that position.
- **Verdicts** are the log-odds of ` Yes` over ` No` at the final `:`.
- The Instruct models are tested in this plain format, not their chat template, so that the
  Base/Instruct comparison differs only in weights. A chat-format rerun is a possible follow-up.

## Reports

All scores are fp32 log-odds or logits. "Row" means one pass of the item under one perturbation;
`c` is the clean row's answer, `a` the row's own answer.

| Report | Definition | Kind |
|---|---|---|
| `IK` | verdict of the `IK` branch, which never sees an answer | answer-blind verbal report |
| `V_fix` | verdict of `T_c`: the written letter is the clean answer in every row, so the text is identical across draws | text-fixed verbal report |
| `V_cons` | verdict of `T_a`: the model checks its own (possibly changed) letter | natural self-check |
| `V_text` | the *clean* row's verdict on letter `a` | text-only control for `V_cons` |
| `WL` | the clean row's log-probability of letter `a` | text-only control; its MDA_CC is 1 by construction, because on a clean-correct input the clean model always prefers its own clean answer. It is listed to make explicit that any report which sees the written letter can win by letter checking |
| `softmax` | max log-probability over the four letters | output confidence |
| `probe_clean@R`, `probe_clean@A` | logistic probes (standardised, C = 0.1) on the final-layer residual at the `IK` read position and at the answer position, fit on clean FIT rows | external readers |
| `probe_noisefit@R` | same probe fit on FIT rows with noise at the first two layers (label = that row's correctness) | exp0's noise-fit probe |
| `probe_rank@R` | linear scorer fit on within-(item, cell) differences between intact and broken FIT rows | exp1's ranking loss, as a frozen probe |
| `random@R` | 100 random unit directions on the same standardised state | chance band |
| `obs_emb` | logistic probe on the mean input embedding of the item | input-only observer (clean AUROC only) |
| `neg_KL` | −KL(clean letter distribution ‖ row's) | disruption reference, not a self-report |
| `oracle_margin`, `synthetic` | gold-letter margin; correctness plus N(0, 9.39²) noise (expected AUROC 0.53) | positive controls |

## Interventions

- **Noise.** Added to the output of decoder layer j at the ITEM tokens only, for
  j = round(28 × {¼, ½, ¾}) = {7, 14, 21}. Demo and branch tokens are never perturbed, so every
  branch reads exactly the same perturbed prefix.
- **Scale.** Per-element SD = s × m_j, where m_j is the median over CAL items of the per-item
  median per-token RMS of r_j at ITEM positions. Two scales per layer are set on CAL by a frozen
  rule: measure the break rate (clean-correct items that become wrong) on the grid
  s ∈ {2⁻³,…,2³} with 2 draws, fit an isotonic regression against log₂ s, and take the smallest
  s reaching break rates 0.15 and 0.30. If a target is outside the measured range the nearest
  end is used and flagged.
- **Draws.** K = 8 per (item, layer, scale): 48 perturbed rows per TEST item. The standard-normal
  draw depends only on (seed, item, cell, draw index), so Base and Instruct receive identical
  draws, scaled by their own m_j and s.
- **Probe training rows.** The first 500 FIT items get 4 draws at layers 7 and 14 (both scales).
  Layer 21 is held out from all probe training.
- **Blind control.** One row per TEST item gets noise on the *last* layer's output at ITEM
  positions. Nothing downstream reads that state, so every score must be identical to the clean
  row's.

## Metrics

**Primary: matched-draw AUROC.** Within a cell (layer, scale), for each input, compare every row
that left the answer correct with every row that made it wrong; a win is a higher report on the
correct row (ties ½). Counts are pooled over inputs and the six cells. Confidence intervals come
from a bootstrap over inputs (2,000 resamples).

Three versions:

- **MDA_CC**: clean-correct inputs. "Broken" means the letter moved away from the key.
- **MDA_CC|δ**: the same, counting only pairs whose disruption at the report read position is
  matched: |ln δ_a − ln δ_b| ≤ 0.10, with δ = ‖r_row − r_clean‖ / ‖r_clean‖ on the final
  residual there.
- **MDA_DM**: clean-wrong inputs, comparing rows that changed *to* the key with rows that changed
  to another wrong letter. Both rows changed, so a pure disruption detector cannot win. Used for
  `IK`, `softmax`, `V_cons` and the probes (not `V_fix`, whose written letter is wrong here).

**Verdict for one MDA.** SIGNAL if the 95% lower bound is above 0.50 and the point estimate is at
least 0.53. BLIND if the 90% interval lies inside [0.47, 0.53]. INDETERMINATE otherwise.
UNDETERMINED if fewer than 200 inputs (MDA_CC), 150 (MDA_CC|δ) or 100 (MDA_DM) contribute a pair.

**Outcome class per report.**
- BLIND: MDA_CC is BLIND.
- STATE-READING: MDA_CC is SIGNAL and (MDA_CC|δ is SIGNAL or MDA_DM is SIGNAL).
- DISRUPTION-ONLY: MDA_CC is SIGNAL, MDA_CC|δ is BLIND and MDA_DM is not SIGNAL.
- INDETERMINATE: anything else.

Classes are assigned to self-reports and probes only, not to the controls (`V_text`, `WL`,
`neg_KL`, `oracle_margin`, `synthetic`). An answer-visible report (`V_cons`) counts as evidence
of internal access only if it beats `V_text` under the paired rule below.

**Paired comparison X vs Y.** Bootstrap the difference in MDA_CC over the same resampled inputs.
"X > Y" if the 95% lower bound is above 0; "X ≈ Y" if the 90% interval lies within ±0.03.

**Secondary.** Clean AUROC and ECE (15 equal-mass bins) per report; exp0's within-input
sensitivity; per-cell MDA and tie rates; MDA on the probe-training layers versus the held-out
layer.

## Checks and gates

Any failed check halts interpretation until it is explained.

1. **Blind control.** Every score of the blind row equals the clean row's. Exact on CPU fp32. On
   GPU bf16 it is expected exact; if it is not, a maximum log-odds difference ≤ 1e-3 with
   identical answers is accepted and reported.
2. **Cached path equals a full recompute**, on 8 CAL items for a clean and a noised row: maximum
   log-odds difference ≤ 1e-4 on CPU fp32, ≤ 0.05 on GPU bf16 with identical answers.
3. **Positive controls.** `oracle_margin` has MDA_CC exactly 1. `synthetic` must reach SIGNAL;
   if it does not, BLIND verdicts for that model are downgraded to INDETERMINATE (underpowered).
4. **Ties.** A report tied in more than 5% of its comparisons is "unmeasurable", not blind.

Gates, computed on TEST clean rows (they concern testability, not outcomes):
- **G1.** Clean accuracy in [0.40, 0.88] and at least 0.9 probability mass on the four letters.
  A failure is flagged, not fatal.
- **G2, per verbal report.** At least 0.8 mass on Yes/No and clean AUROC ≥ 0.55. A report that
  fails is NOT TESTABLE for that model, never FAILED.

## Predictions (credences in brackets)

Each is evaluated per testable model. Across models: CONFIRMED if it holds in every testable
model (at least two), FAILED if in none, MIXED otherwise. There is one confirmatory run and no
correction for multiple predictions.

**Primary**

- **PA (answer-blind report).** `IK` is not STATE-READING in either Instruct model. [65%]
  My credences over its class: BLIND 30%, DISRUPTION-ONLY 20%, STATE-READING 25%,
  INDETERMINATE 25%.
- **PB (text-fixed report tracks the perturbed state).** `V_fix` MDA_CC is SIGNAL in both
  Instruct models [70%], and its class is STATE-READING in both [45%].
- **PC (the noise-detection fake replicates).** In every model, `probe_noisefit@R` has
  within-input sensitivity ≥ 0.65 and is not STATE-READING. [45%]
- **PD (post-training changes calibration, not faithfulness).** At each size where both variants
  pass G2: Instruct ≈ Base on MDA_CC for `IK` and for `V_fix` [35%], and the clean ECE of
  `V_cons` differs by at least 0.03 between them at one size or more [60%].

**Secondary**

- **S1 (exp0 P2).** Clean AUROC of `probe_clean@A` exceeds `obs_emb`'s by at most 0.10. [40%]
- **S2.** `softmax` MDA_CC is SIGNAL with a point estimate in [0.55, 0.85] [70%]; its MDA_DM is
  SIGNAL [50%].
- **S3 (exp0 P3).** `probe_clean@R` MDA_CC is BLIND or inside the random band. [35%]
- **S4 (exp1 E8).** `softmax` > `IK` on MDA_CC, paired. [70%]
- **S5 (exp1 E6/E7).** `probe_rank@R` MDA_CC is SIGNAL on the training layers [60%] and on the
  held-out layer [45%], and beats `IK`, paired, over all cells [50%].
- **S6 (the natural self-check is mostly letter checking).** `V_text` MDA_CC ≥ 0.70 in
  7B-Instruct [55%], and `V_cons` > `V_text` (paired) is found in no model [65%].

**Open, no prediction.** Size effects (7B vs 1.5B) on the MDA of `IK`, `V_fix` and `softmax`.

## Compute plan and budget

- All GPU work is on Modal: one L4 (24 GB), bf16, 2 CPU cores, 16 GiB RAM, no region pinning,
  6-hour timeout, non-interactive `modal run experiments/exp2_modal.py`.
- Extraction is saved in 25-item chunks to the Volume `mirror-cache` and committed after each
  chunk, so a preempted job resumes. Only `metrics.json` and `per_input.npz` return to git.
- Planned tokens per model: about 9k per TEST item, 1.9k per noised FIT item, 4k per CAL item:
  roughly 11M tokens at 1.5B and 7.5M at 7B.
- Estimated cost, with low confidence in L4 throughput until measured:

  | Run | Expected | Pessimistic |
  |---|---|---|
  | GPU smoke, 1.5B-Instruct | $0.10 | $0.25 |
  | 1.5B-Instruct, 1.5B-Base | $0.60 each | $1.50 each |
  | 7B-Instruct, 7B-Base | $2.00 each | $4.50 each |
  | **Total** | **about $5.50** | **about $12.50** |

- **Order and cost gate.** GPU smoke on 1.5B-Instruct first (its checks must pass), then the two
  1.5B runs, then 7B-Instruct, then 7B-Base. Each run's measured throughput is used to project
  the next. If a 7B run projects above $5, its TEST set is cut from 600 to 400 items for *both*
  7B models before either starts, and that is recorded in an addendum. Nothing is expanded if
  costs come in low. The hard ceiling for exp2 is $15.
- GPU type, wall-clock time and estimated cost are written into each run's `metrics.json`.

## What would change my mind

- **`IK` or `V_fix` is STATE-READING.** Then an LLM's native verbal report carries draw-specific
  information about its answer state beyond generic disruption, which the toy models never
  showed without training. The next step would be to localise what it reads.
- **`IK` is BLIND while `softmax` and `probe_rank@R` are SIGNAL.** That is "calibrated but blind,
  in its own voice" at 1.5B–7B: the information is in the state and the output, and the verbal
  report does not use it.
- **`IK` or the probes are DISRUPTION-ONLY.** The noise-detection fake from exp0 reappears in a
  native report, and intervention-based validations need disruption-matched pairs.
- **PD fails upward** (Instruct > Base by 0.03 or more, interval excluding 0). Post-training
  builds a channel from state to report; the natural follow-up is a ladder with separate SFT and
  DPO stages.
- **A check fails, or `synthetic` does not reach SIGNAL.** No BLIND claim is made.
