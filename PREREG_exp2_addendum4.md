# Exp2 pre-registration addendum 4: corrections from code review

Written 2026-11-30 by Claude, after a review of PR #4 by the repository owner, and before any of
the corrected analyses below were computed on real data.

**Seen when this was written:** all registered and addendum-3 results; the list of test items
flagged as position-dependent (their ids and options, not their effect on any estimate); and
the corrected pipeline's output on the 8-item CPU smoke test. Nothing else.

## 1. Position-dependent answer options

**The problem.** exp2 rotates each item's options so the gold letter lands at a hash-determined
position (to balance letter priors and break memorised letter associations). For items whose
options refer to other options by position or letter, rotation changes their meaning. For
example, item `69c633fa6c4d7433`'s keyed option "both b and c" moves from D to A, while the
statements it refers to move to C and D, so the correctness label is unreliable for every draw
of that item.

**The fix.** Such items are excluded from FIT, FIT-NOISE and TEST in a corrected analysis.
- **Detector:** `mirror/position_dependent.py` flags any option that refers to other options:
  letter combinations ("both b and c", "A and C", "neither a nor b"); above / below / these /
  following ("all of the above", "none of these", "both of these"); bare "both" / "all" / "none";
  and "option B".
- **Coverage:** it flags 44 of the 1,000 test items. All were read by hand. One,
  `721579e9449e5b47`, is a false positive (its letters name propositions in the question) and
  is allowlisted, leaving 43.
- **Deliberately broad.** "All of these" and "none of these" keep their meaning under rotation in
  most cases, but are excluded too, so the corrected set contains no option whose meaning depends
  on the others.
- **Unchanged:** calibration (noise scales were set on CAL items, including some flagged ones).
  Scales only set noise levels, so they stay as registered.

## 2. Disruption measured at the right position

**The problem.** The disruption-matched stratum (MDA_CC|δ), which decides between STATE-READING
and DISRUPTION-ONLY, matched pairs on δ = ‖r_row − r_clean‖ / ‖r_clean‖ at the read position
of `IK` for every report. For reports read elsewhere, two draws could match there and differ
where the report is actually read. This affects PB′ (`V_fix` STATE-READING) and O2's second
clause directly, and the classes of `softmax`, `V_cons` and `probe_clean@A`.

**The fix.**
- A new GPU stage, `tdelta`, replays every TEST row with exactly the same items, rows and noise
  draws. It records δ in fp32 at the answer read position and at the last token of each
  `T_A`–`T_D` branch. It also recomputes the letter logits and `T_X` verdicts and checks them
  against the stored ones; identical shapes on the same GPU type should reproduce them exactly.
- The corrected analysis matches each report on δ at its own read position:
  - `IK` and the probes at the report position: δ at the `IK` read position, as before;
  - `softmax`, `probe_clean@A` and the controls: δ at the answer position;
  - `V_fix`: δ at the end of the `T_c` branch (the clean answer's branch);
  - `V_cons`: δ at the end of the `T_a` branch (the row's own answer's branch).

## Analyses and how they are reported

| Variant | Items | δ position | Needs |
|---|---|---|---|
| `registered` | all | `IK` read position | (as committed) |
| `excl` | position-dependent items removed | `IK` read position | CPU only |
| `v2` | position-dependent items removed | each report's own read position | `tdelta` replay (GPU) |

- **Which runs get which variants:** all four registered Qwen runs and both OLMo runs get `excl`
  and `v2`. The Qwen-7B-Instruct fp32 run gets `excl` only, because F1 compares only MDA_CC and
  class, and is evaluated `excl` against `excl`. The cross-model observers are rerun with
  exclusion.
- **Rules:** every prediction is rescored under `excl` and under `v2` with the registered
  decision rules, unchanged.
- **Reporting:** the registered verdicts stay on record. Where a corrected verdict differs, both
  are reported; the `v2` verdict is treated as the better estimate. The change from `registered`
  to `excl` shows the effect of the exclusion, and from `excl` to `v2` the effect of the δ
  correction.

## Budget

`tdelta` replays only the test rows, without the `IK` branch, which is about 90% of the original
test-stage compute.

| Run | GPU | Estimate |
|---|---|---|
| Qwen 1.5B Base and Instruct | L4 | about $0.30 each |
| Qwen 7B Base and Instruct | L4 | about $0.50 each |
| OLMo-2-7B Base and Instruct | L40S | about $0.50 each |
| Analyses | CPU | under $0.20 |
| **Total** | | **about $2.70**, pessimistic $4.50 |

Ceiling $6. Spend before this addendum: $9.79.
