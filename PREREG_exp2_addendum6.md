# Exp2 pre-registration addendum 6: is the fixed-letter check more than a readout of the model's confidence in that letter?

Written 2026-12-05 by Claude, at Joshua's request ("pre-register the first test and run it"),
before the analysis below was run on any model's data. The author is the Claude Code session on
Joshua's computer that launched the Modal runs. The cloud session that wrote the earlier addenda
was no longer available.

**Seen when this was written:** every exp2 result in `results/exp2/RESULTS.md` at the `exp2-v1`
tag. In particular: `V_fix` MDA_CC is 0.55–0.63 and softmax MDA_CC is 0.62–0.67.

**Not seen:** any statistic that relates `V_fix` to per-row letter probabilities. Those
probabilities are on the Modal volume, not in git, and no analysis in this study has used them
this way.

**Design history.** A first design used only matched pairs and the registered SIGNAL/BLIND
rule. Running it on synthetic data (`tests/test_pcmatch.py`; no model data) showed it could not
tell apart the readers it was meant to separate, so the references and the regression below
were added before this file was first committed.

## The question

`V_fix` asks "Is the answer above correct?" with the written letter held at the model's clean
answer `c`. It is the one self-report classed STATE-READING in every testable model, and it is
the "after" half of the lead finding.

An outside review of the forum draft (Gemini, relayed by Joshua) raised a simpler reading: with
the letter fixed, `V_fix` may only reflect whether `c` still agrees with what the perturbed
model would now answer. `RESULTS.md` lists a version of this as a limitation: `V_fix` could be
tracking how surprising the written letter is to the perturbed model.

Two points fix what can be tested.

1. **"Agrees with the current answer" is the outcome itself.** On a clean-correct question,
   `c` is the gold letter. A draw is "broken" exactly when the perturbed model's top letter is
   no longer `c`. So "the displayed letter disagrees with the current top letter" and "the
   answer broke" are the same event. No analysis of these data can separate them, and the
   letter distribution at the answer position determines the outcome exactly.
2. **What can be asked is how `V_fix` depends on that letter distribution.** Three simple
   readers bracket the possibilities:
   - a **p(c) reader**: a noisy function of the probability the perturbed model gives the
     displayed letter;
   - a **margin reader**: a noisy function of how far `c` is ahead of, or behind, the best
     other letter;
   - an **outcome reader**: a noisy copy of whether `c` is still the top letter, with no
     further dependence on the probabilities.

The first two are graded readouts of the model's confidence in the displayed letter. The third
is what a report would look like if it registered the break itself, sharply, even between two
draws that give `c` the same probability.

## Design

No new model runs. The analysis reads the stored per-row outputs of the `test` stage (all six
bf16 models) and of the `testrep` stage (the two OLMo models, addendum 5).

- **Item sets.** As in the corrected analysis: position-dependent questions removed
  (addendum 4). Only clean-correct questions enter, as for MDA_CC.
- **Pairs.** As for MDA_CC: within one question and one cell (layer × scale, 8 draws), every
  intact draw is paired with every broken draw.
- **Matching.** A pair is kept when the two draws' `log p(c)` differ by at most 0.10, where
  `p(c)` is the perturbed model's probability on `c` among the four letters at the answer
  position. This is the same rule and tolerance as the registered disruption matching.
- **Primary statistic.** `MDA_pc`: the matched-draw AUROC of `V_fix` on the kept pairs, with
  the registered bootstrap over questions (2,000 resamples, seed 0) and the registered
  `verdict` rule. The minimum is 100 informative questions, as for the registered DM test.
- **References.** Three reference reports are built from the same rows: `log p(c)`, the
  margin `log p(c) − log p(best other letter)`, and the 0/1 outcome, each plus Gaussian noise.
  - The noise scale of each is set by bisection so that its *unmatched* MDA_CC equals
    `V_fix`'s in that model. Each reference is therefore as accurate overall as `V_fix`.
  - Each is averaged over 20 noise draws (seed `P["seed"] + 6`).
  - Each gets its own `MDA_pc` on the same kept pairs, and a paired bootstrap interval for
    `V_fix` minus the reference.
- **Testability.** A model is testable when it passes the registered gate G2 for `V`,
  computed here as in the main analysis. Qwen2.5-1.5B Base is expected to fail it.

**What the synthetic check showed** (900 simulated questions; no model data):

| Simulated reader, unmatched MDA_CC ≈ 0.6 | `MDA_pc` |
|---|---|
| p(c) reader | about 0.50 |
| margin reader | about 0.52–0.53 |
| outcome reader | about 0.60, the same as unmatched |

So matched pairs separate an outcome reader from the two graded readers, and cannot separate
the two graded readers from each other at this accuracy. The regression below does that.

**Validity checks.** A model's outcome is INVALID if either fails:
- `oracle_margin` (gold logit minus best other logit) must score exactly 1.0 on the kept pairs.
- The unmatched MDA_CC of `V_fix` computed by this code must equal the committed value in
  `metrics_excl.json` (or `metrics_rep.json`) to within 1e-9.

## Decision rule

**Per model** (testable models only):

| Condition | Outcome |
|---|---|
| `MDA_pc` is SIGNAL, **and** the 95% interval of `V_fix` − p(c) reader is above 0 | **ADDS SIGNAL** |
| `MDA_pc` is not SIGNAL, **and** the 95% interval of `V_fix` − outcome reader is below 0 | **GRADED READOUT** |
| anything else, including fewer than 100 informative questions | INCONCLUSIVE |

- **GRADED READOUT** means: at equal probability on the displayed letter, `V_fix` does not
  separate intact from broken draws the way a report that registered the break would. Its
  within-question signal is consistent with a graded readout of the model's confidence in that
  letter.
- **ADDS SIGNAL** means: `V_fix` separates intact from broken draws even at equal probability
  on the displayed letter, by more than a p(c) reader of the same accuracy would.

**Overall**, across the testable models' original test sets (five expected):

- **ADDS SIGNAL** if at least three models are ADDS SIGNAL and none is GRADED READOUT.
- **GRADED READOUT** if at least three models are GRADED READOUT and none is ADDS SIGNAL.
- **INCONCLUSIVE** otherwise. INVALID models count as INCONCLUSIVE.

The two OLMo models' fresh questions (addendum 5) are scored by the same per-model rule and
reported beside the overall outcome as a confirmation set. They do not enter the overall rule.

## Secondary, descriptive: p(c) reader or margin reader?

Reported with intervals and no decision rule.

- **Competitor weight.** Within each cell, with cell means removed, regress `V_fix` on
  `log p(c)` and `log p(best other letter)`, pooled over clean-correct questions, with a
  bootstrap over questions. The weight is −(coefficient on the other letter) / (coefficient on
  `c`).
  - It is about 0 for a p(c) reader and about 1 for a margin reader. On the synthetic data it
    returned 0.00 [−0.08, 0.09] and 1.03 [0.84, 1.29] for the two.
  - A second fit adds a quadratic term in `log p(c)`, to check that curvature in `log p(c)` is
    not being read as a competitor effect.
  - The same regression is run on the model's own p(c)-reader and margin-reader references, to
    show what it returns on that model's rows.
- **Reading.** An interval that excludes 0 and is positive says `V_fix` also tracks the
  competing letter: a graded form of "does the displayed letter still agree with the current
  answer". An interval that includes 0 and is narrow says the probability on the displayed
  letter is enough.

**Also reported:**
- `MDA_pc` of `log p(c)` itself on the kept pairs: the most that could leak through the window.
- Everything above with the tolerance widened to 0.25, as a sensitivity analysis.
- The same matched statistic for `V_cons`, matched on the log-probability of the letter it is
  shown (the row's own top letter).
- Kept pairs, informative questions, and the mean `log p(c)` gap in kept pairs.

## Limits, stated in advance

- **Matched pairs are near-ties.** An intact draw has `c` as its top letter and a broken draw
  does not, so two draws can share `p(c)` only when `c` and a competitor are close. The primary
  test therefore speaks to that regime, and may keep only a few percent of pairs.
- **No outcome shows introspection.** The letter distribution determines the outcome exactly,
  so a report that reads that distribution well enough could reach ADDS SIGNAL with no separate
  self-monitoring.
- **GRADED READOUT does not make `V_fix` uninformative.** It still tracks the perturbed state
  within a question. The outcome says where that signal comes from.
- **The references are simple.** Each is one quantity plus Gaussian noise on a log scale.
  `V_fix` may depend on the letter distribution in some other way.
- **The regression is linear in log-probabilities** and descriptive.
- **No multiplicity correction** across models; the overall rule needs three to agree.

**My expectation:** overall GRADED READOUT 50%, INCONCLUSIVE 35%, ADDS SIGNAL 15%. Softmax
confidence already tracks the break at least as well as `V_fix`, which suggests `V_fix` reads
the same letter distribution with more noise. For the competitor weight I expect a positive
value, between a p(c) reader and a margin reader, in most models (60%).

## What follows from each outcome

- **GRADED READOUT:** the write-up says the "after" report behaves as a graded readout of the
  model's confidence in the letter it is shown, and reports whether that readout also weighs
  the competing letter. The before/after contrast is then: a report with the answer in view
  inherits the answer computation's signal, and a report without it has none. Neither is
  evidence of separate self-monitoring.
- **ADDS SIGNAL:** the write-up says `V_fix` separates intact from broken draws even at equal
  probability on the displayed letter, with the limit above.
- **INCONCLUSIVE:** the write-up keeps the current limitation and adds the estimates, their
  intervals and the number of matched pairs.

In every case the registered and corrected verdicts stay as they are. This addendum adds an
analysis; it re-scores nothing.

## Code and budget

- **Code:** `experiments/exp2_pcmatch.py`, launched with
  `modal run experiments/exp2_modal.py --pcmatch all`, which writes
  `results/exp2/pc_matched.json`.
- **Before the registered run,** the code is exercised only on synthetic data
  (`tests/test_pcmatch.py`) and on the 8-question smoke output (`--pcmatch smoke`), whose
  numbers are not reported.
- **Budget:** CPU only, one call of a few minutes plus a smoke call and a test-suite run.
  Estimate under $0.30. Exp2 has spent $14.85; the ceiling stays at $17.

## Amendments after code review (2026-12-05)

Made after the first registered run (`07fdf9f`) and after its results had been seen, in
response to Codex's review of PR #6. They change no threshold and no part of the decision rule.
The text above is left as it was first committed.

1. **Correction: matched pairs are not necessarily near-ties.** The "Limits" section above says
   two draws can share `p(c)` only when `c` and a competitor are close. That is wrong. With four
   letters, (0.40, 0.20, 0.20, 0.20) is intact and (0.40, 0.58, 0.01, 0.01) is broken; they
   match exactly on `p(c)`, and in neither is `c` close to its competitor. Matching guarantees
   similar probability on the displayed letter and nothing more. The analysis now reports the
   displayed letter's margin over its best competitor in the kept pairs (`kept_pair_margins`),
   so that any statement about close contests rests on data. This amendment first called that
   quantity the "top-two gap". A second review pointed out that the two differ when the
   displayed letter ranks third or fourth on a broken draw; the wording and the field name
   (`displayed_letter_margin_abs`) were corrected on 2026-12-06.
2. **Validity check tightened: the baseline comes from git.** The first run compared the
   unmatched `V_fix` MDA_CC with a metrics file on the Modal volume, which can change, and
   skipped the check silently if the file was missing. The launcher now reads the committed
   `metrics_excl.json` or `metrics_rep.json` at git HEAD and passes the value in. A set with no
   baseline, or a mismatch, is INVALID. The check is applied before both the primary verdict and
   the 0.25-tolerance sensitivity verdict.
3. **Validity check added: each reference must reach `V_fix`'s accuracy.** A reference is
   calibrated only if the two ends of the noise range bracket `V_fix`'s unmatched MDA_CC and
   the accuracy it achieves is within 0.002 of it. If the p(c) reader or the outcome reader is
   not calibrated, the outcome is INVALID, because the rule would be comparing `V_fix` with a
   weaker or stronger reader.
4. **The competitor regression is provisional.** A nonlinear response to `p(c)` alone can leave
   an association with the best other letter even after the quadratic adjustment. The
   regression is reported as an association under two stated adjustments, not as a mechanism.
5. **The output is regenerated** with the amended code. The first run's output stays in git
   history at `07fdf9f`.
