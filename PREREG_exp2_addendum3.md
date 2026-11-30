# Exp2 pre-registration addendum 3: cross-model observer, a second model family, 7B in full precision

Written 2026-11-30 by Claude, after all of exp2's registered results were in
([`results/exp2/RESULTS.md`](results/exp2/RESULTS.md)) and before any of the runs below. These
follow-ups were prompted by an outside review of that write-up. Everything here is exploratory
relative to `PREREG_exp2.md`, whose verdicts are not changed by it. The predictions below are
made knowing the registered results.

## 1. Cross-model input-only observer (CPU only)

**Why.** S1 failed: the final-layer probe beat the input-only observer by 0.11–0.22. That
observer was weak (logistic regression on mean token embeddings), so the failure may only show
that the baseline was poor.

**What.** For a target model T and a feature model F, fit the same logistic probe (C = 0.1) on F's
clean final-layer residual at the answer position, to predict *T's* clean correctness. F never
sees T's computation, so with respect to T this is a function of the input only. Compare it with
T's own probe on T's residual at the same position (`probe_clean@A`), refit identically.

- Fit items are FIT and FIT-NOISE clean rows; test items are T's TEST items. Items are aligned
  by id, a hash of question and options.
- The gap is AUROC(own probe) − AUROC(cross observer) on the shared test items, with a paired
  bootstrap over items (2,000 resamples).
- Code: `experiments/exp2_observer.py`.

**Pairs.**
- Qwen size pairs, same variant, both ways: 7B-Instruct ← 1.5B-Instruct, 7B-Base ← 1.5B-Base,
  1.5B-Instruct ← 7B-Instruct, 1.5B-Base ← 7B-Base.
- OLMo, once it has run: OLMo-Instruct ← Qwen-7B-Instruct, OLMo-Base ← Qwen-7B-Base.

**Predictions.**
- **X1.** The gap is at most 0.10 for every Qwen pair. [60%]
- **X2.** The gap is at most 0.10 for both OLMo pairs. [55%]

Rule: per pair on the point estimate; across pairs, CONFIRMED if all, FAILED if none, MIXED
otherwise. Intervals are reported.

## 2. A second model family: OLMo-2-7B Base and Instruct

**Models.** `allenai/OLMo-2-1124-7B` and `allenai/OLMo-2-1124-7B-Instruct` (SFT, then DPO, then
RLVR), ungated, Apache-2.0, safetensors, revisions pinned in `experiments/exp2.py`.

**Setup.** Identical to the registered exp2 protocol, applied unchanged:
- same items, prompts and demo block;
- noise layers at {¼, ½, ¾} of depth, i.e. {8, 16, 24} of 32, with the blind control at layer 32;
- the same calibration rule, K = 8 and TEST = 600.

The OLMo-2 tokenizer encodes ` A`–` D`, ` Yes` and ` No` as single tokens and keeps `Answer:`
followed by the letter in the layout the runner requires (checked locally; a unit test runs the
tree runner on a tiny random OLMo-2 with this tokenizer). Gates G1 and G2 and all checks apply
as registered; a report failing G2 is NOT TESTABLE.

**Predictions** (each evaluated with the registered verdict rules):
- **O1.** `IK` is not STATE-READING in OLMo-Instruct [65%]; its class is BLIND [50%].
- **O2.** `V_fix` MDA_CC is SIGNAL in OLMo-Instruct [65%]; its class is STATE-READING [50%].
- **O3.** `V_cons` < `V_text` (paired) in both OLMo models. [70%]
- **O4.** Instruct ≈ Base on MDA_CC for `IK` and for `V_fix` (90% interval within ±0.03). [35%]
- **O5.** `softmax` MDA_CC is SIGNAL in both OLMo models. [75%]

## 3. Qwen2.5-7B-Instruct in full precision

**Why.** In the registered bf16 run, 7B-Instruct's cached-path check exceeded its 0.5
tolerance (0.53 on letter logits), leaving that model's verdicts provisional under a strict
reading.

**What.** The same run in fp32, on an L40S (48 GB; 7B in fp32 does not fit an L4). Same items
and noise draws. The registered bf16 run remains the confirmatory one.

**Predictions.**
- **F0 (check).** Cached path equals full recompute within 1e-3, and the blind control is
  bit-identical.
- **F1.** bf16 − fp32 MDA_CC is "≈" (90% interval within ±0.03) for `IK`, `V_fix` and
  `softmax` [80%], and the classes of `IK` and `V_fix` are the same in both runs [85%].

If F0 holds and F1 holds, the tolerance breach is resolved. If F1 fails, 7B-Instruct's bf16
verdicts are reported as numerically fragile, and the fp32 verdicts are reported beside them.

## Budget

| Item | GPU | Estimate |
|---|---|---|
| Cross-model observer | CPU | under $0.10 |
| OLMo-2-7B Base and Instruct | L4 | $1.60–2.50 |
| Qwen2.5-7B-Instruct fp32 | L40S | $2–3 |
| **Total** | | **about $4–6** |

The ceiling for this addendum is $10. Spend before it: $4.60.

## Amendment (2026-11-30, before any OLMo-2 TEST data): OLMo-2 runs on an L40S

The first OLMo-2-7B-Instruct attempt ran out of memory on the L4 during calibration, before
any FIT or TEST pass. OLMo-2-7B uses full multi-head attention (32 key-value heads, against 4 in
Qwen2.5-7B), so the per-row KV cache that the tree runner repeats for every noise row is about 8×
larger: roughly 10–12 GB for 43–50 rows of about 440 tokens, on top of 14.6 GB of weights.

Both OLMo-2 runs therefore move to an L40S (48 GB). Nothing else changes: same code, batch
composition, rows, items and noise draws. Splitting rows into sub-batches was rejected, because
the blind-control and identity checks compare rows within one batch.

Seen at this point: the cross-model observer results for the four Qwen pairs (section 1) and
the out-of-memory traceback. No OLMo-2 result has been produced.

Revised budget for this addendum: the observer (under $0.10), failed L4 attempts (about $0.30),
two L40S OLMo runs (about $1–2 each), and Qwen-7B fp32 on L40S ($2–3). Total about $5–8, under
the $10 ceiling.
