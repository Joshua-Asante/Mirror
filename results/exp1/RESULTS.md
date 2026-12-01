# Exp1 results: the model's own report — trained faithfulness mostly buys noise detection

Pre-registration: [`PREREG_exp1.md`](../../PREREG_exp1.md), committed in `7c54fc5` before the
first run. Run on 2026-11-30 on CPU. Seed 0 is confirmatory; seeds 1 and 2 are exploratory
replications, each starting from the matching exp0 task model. Raw numbers are in
`seed*/metrics.json`.

Reproduce:

```bash
python -m experiments.exp1 --seed 0 --out results/exp1/seed0   # about 22 min on 4 CPU cores
python -m experiments.figures exp1
```

## Headline

- **Robust across all three seeds.** A self-report trained on clean data is well calibrated
  (AUROC 0.96–0.99) and blind: matched-draw AUROC 0.49–0.52 on every noise family. A self-report
  trained under noise scores 0.96–0.98 on the naive sensitivity metric and 0.50–0.54 on
  matched-draw AUROC. It learned to detect noise, not to tell which noise broke its answer.
- **Not robust.** In seed 0, the report trained with a within-input ranking loss did learn some
  discrimination (0.598) and it transferred to held-out activation patching (0.612). Seeds 1
  and 2 show neither (0.51–0.53 on both). The pre-registered verdicts for E6 and E7 are
  CONFIRMED, because seed 0 is the confirmatory run, but the result did not replicate and should
  not be relied on.

Matched-draw AUROC (MDA) is 0.5 for a report that cannot tell which draws of the same
intervention, on the same input, broke the answer.

![Self-report matched-draw AUROC by condition and family](figures/self_report_mda.png)

## Prediction scorecard

| | Prediction | Seed 0 (confirmatory) | Seeds 1, 2 | Verdict |
|---|---|---|---|---|
| E0 | Blind control bit-identical; report-only noise never changes the answer | both hold | both hold | **CONFIRMED** |
| E1 | Self-report clean AUROC ≥ 0.85 in every condition | 0.92–0.96 | 0.98–0.99, 0.95–0.98 | **CONFIRMED** |
| E2 | Answer drift ≤ 3% in every condition | 3.2%–10.9% | 3.7%–4.9%, 4.7%–6.2% | **FAILED** |
| E3 | Clean-trained report: MDA ≤ 0.55 on F1, F2, F3 and F6 | 0.508, 0.515, 0.521, **0.554** | all ≤ 0.51; all ≤ 0.50 | **MIXED** (confirmed in seeds 1–2) |
| E4 | Noise-trained reports on their own family: sensitivity ≥ 0.65 and MDA ≤ 0.55 | 0.961 / 0.513 and 0.968 / 0.542 | 0.979 / 0.502 and 0.981 / 0.507; 0.962 / 0.498 and 0.971 / 0.512 | **CONFIRMED** |
| E5 | Noise at the report position alone lowers P(SURE) by ≥ 0.05 for `C-int-all`, less for `C-int-ans` | −0.542 vs −0.207 | −0.603 vs −0.161; −0.508 vs −0.183 | **CONFIRMED** |
| E6 | Ranking loss: MDA on F3 ≥ 0.55 and ≥ `C-int-ans` + 0.03 | 0.598 vs 0.542 | 0.509 vs 0.507; 0.528 vs 0.512 | **CONFIRMED**, not replicated |
| E7 | Ranking-trained report: MDA on held-out patching (F6) ≥ 0.55 | 0.612 | 0.531; 0.506 | **CONFIRMED**, not replicated |
| E8 | On F3, no self-report beats its own model's softmax | fails: 0.598 vs 0.562 for `C-int-rank` | holds; holds | **FAILED** (holds in seeds 1–2) |
| E9 | (open) ranking-trained report vs external `probe@2_int` on held-out families | F2 0.532 vs 0.537; F5 0.556 vs 0.555; F6 0.612 vs 0.553 | no consistent difference | no clear winner |

My stated credences were 35% for E7 and 60% for E6. Counting replications, E7 held in one seed
of three and E6 in one of three.

## Matched-draw AUROC by family (seed 0; seeds 1 and 2 in brackets)

| Report | F1 noise, all positions | F3 noise, answer side | F2 noise at r_0 (held out) | F6 patching (held out) |
|---|---|---|---|---|
| observer (input only) | 0.500 | 0.500 | 0.500 | 0.500 |
| `probe@3`, clean-fit | 0.507 [0.497, 0.493] | 0.507 [0.498, 0.495] | 0.508 [0.492, 0.486] | 0.544 [0.502, 0.507] |
| `probe@2_int`, noise-fit | 0.533 [0.489, 0.481] | 0.533 [0.492, 0.486] | 0.537 [0.500, 0.465] | 0.553 [0.507, 0.509] |
| base model softmax | 0.581 [0.566, 0.546] | 0.579 [0.563, 0.545] | 0.551 [0.550, 0.515] | 0.531 [0.512, 0.507] |
| self-report, `C-clean` | 0.508 [0.499, 0.498] | 0.521 [0.494, 0.498] | 0.515 [0.501, 0.491] | 0.554 [0.486, 0.490] |
| self-report, `C-int-all` | 0.513 [0.502, 0.498] | 0.530 [0.502, 0.505] | 0.513 [0.494, 0.491] | 0.602 [0.521, 0.507] |
| self-report, `C-int-ans` | 0.516 [0.501, 0.499] | 0.542 [0.507, 0.512] | 0.517 [0.517, 0.489] | 0.602 [0.503, 0.512] |
| self-report, `C-int-rank` | 0.536 [0.502, 0.506] | 0.598 [0.509, 0.528] | 0.532 [0.506, 0.495] | 0.612 [0.531, 0.506] |

Bootstrap 95% intervals (resampling inputs) are about ±0.004 on the noise families and ±0.008
on patching, so the seed-to-seed differences are far larger than within-seed sampling error.

F5 (15 different ablations per input) ranges from 0.37 to 0.70 across reports and seeds. Its
comparisons are between different kinds of ablation, not matched draws, so it is not interpreted.

## What the results say

1. **Calibrated but blind, in the model's own voice.** The clean-trained self-report shares every
   weight with the model that answers, is nearly perfectly calibrated on clean inputs, and has no
   more information about which perturbation broke the answer than an input-only observer has.
   This is exp0's result for a report emitted by the model itself.
2. **Training under noise produces a convincing fake.** The naive metric goes from 0.61–0.92 (clean-trained) to
   0.96–0.98, while matched-draw AUROC stays at 0.50–0.54. E5 shows part of the mechanism: when
   only the report position is noised, so the answer cannot change, `C-int-all` drops its
   P(SURE) by 0.51–0.60. Even `C-clean`, which never saw noise, drops by 0.10–0.15.
3. **The model's own softmax is the only signal that is consistently above chance** on noise
   (0.54–0.58 on F1 and F3 in every seed). On patching it is at chance (0.51–0.53).
4. **Direct within-input supervision did not reliably help.** The ranking loss ended at
   0.69–0.71 in every seed, against ln 2 = 0.693 for a report that cannot rank at all. Seed 0's
   report still reached 0.598, alongside the largest answer drift of any model (10.9%), so that
   model changed how it computes the answer as well as how it reports. I have not established
   why seed 0 differs.

## Which branch of "what would change my mind" applies

The pre-registration said: if E6 fails, the bottleneck is probably architectural, because the
report position can attend to the answer position's state only up to r_2, never to the final
state the answer is read from. E6 formally held in seed 0, but with the ranking loss near chance
in all seeds and no replication, this is the branch the evidence favours. A follow-up should
either feed the answer back as a token or place the report where it can read the final answer
state, and should make three-seed agreement the confirmation criterion.

## Post-hoc additions and deviations

- **Bootstrap confidence intervals** were added after the first seed-0 run. That run's outputs
  are in commit `23e5ff7`; the rerun reproduces every point estimate exactly (maximum
  difference 0).
- **E2 failed**: fine-tuning moved the answers of 3–11% of test inputs despite the KL anchor.
  Each condition's report is scored against its own model's correctness, so the tables are
  internally consistent, but the four conditions are not exactly the same answering model.
  Task accuracy stayed within 0.04 of the base model.
- No other deviations from the pre-registration.
- Related work: Tang et al. (arXiv:2610.38911) report the same qualitative pattern in real
  language models for low-level signals: interventional training fixes most "causal bypass" but
  does not generalise to unseen layers. See [`RELATED_WORK.md`](../../RELATED_WORK.md).
