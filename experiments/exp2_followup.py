"""Score PREREG_exp2_addendum3.md (exploratory follow-ups) from results/exp2.

    python -m experiments.exp2_compare && python -m experiments.exp2_followup
"""
from __future__ import annotations

import json
import os

from experiments.exp2_score import combine, gated, is_class, is_verdict, read_json, result, testable, write_json

ROOT = "results/exp2"


def _load(name):
    p = os.path.join(ROOT, name)
    return read_json(p) if os.path.exists(p) else None


def main(corrected: bool = False):
    """corrected (addendum 4): position-dependent items excluded; v2 disruption for OLMo."""
    out = {"corrected": corrected}
    C = _load("comparisons_v2.json" if corrected else "comparisons.json") or {}

    # X: cross-model observer
    sx = "_excl" if corrected else ""
    for key, fname in (("X1", f"cross_observer_qwen{sx}.json"), ("X2", f"cross_observer_olmo{sx}.json")):
        d = _load(fname)
        if d is None:
            out[key] = {"verdict": "NOT RUN"}
            continue
        pm = {pair: v["gap"] <= 0.10 for pair, v in d.items()}
        out[key] = {"per_model": pm, "gaps": {pair: {"gap": v["gap"], "ci95": v["gap_ci95"], "own": v["auroc_own_probe_A"],
                                    "cross": v["auroc_cross_observer"], "n_test": v["n_test"]} for pair, v in d.items()},
                    "verdict": combine(pm)}

    # O: OLMo-2 replication
    mv = "metrics_v2.json" if corrected else "metrics.json"
    I, B = _load(f"olmo2-7b-instruct/{mv}"), _load(f"olmo2-7b-base/{mv}")
    w = C.get("within_model", {})
    if I is None or B is None:
        out["O"] = {"verdict": "NOT RUN"}
    else:
        R = lambda d, k: d["reports"][k]
        o = {}
        o["O1_not_state_reading"] = result({"olmo2-7b-instruct": gated(I, ["IK"], is_class(R(I, "IK")["class"], not_target="STATE-READING"))})
        o["O1_blind"] = result({"olmo2-7b-instruct": gated(I, ["IK"], is_class(R(I, "IK")["class"], target="BLIND"))})
        o["O2_signal"] = result({"olmo2-7b-instruct": gated(I, ["V_fix"], is_verdict(R(I, "V_fix")["mda_cc"], "SIGNAL"))})
        o["O2_state_reading"] = result({"olmo2-7b-instruct": gated(I, ["V_fix"], is_class(R(I, "V_fix")["class"], target="STATE-READING"))})
        o["O3"] = result({m: gated(d, ["V_cons", "V_text"], w[m]["V_cons - V_text"]["verdict"] == "<")
                          for m, d in (("olmo2-7b-instruct", I), ("olmo2-7b-base", B))})
        diffs = C["instruct_minus_base"]["olmo2-7b"]  # KeyError if exp2_compare was not rerun
        o["O4"] = result({r: (diffs[r]["verdict"] == "≈") if (testable(I, r) and testable(B, r)) else None for r in ("IK", "V_fix")})
        o["O5"] = result({m: is_verdict(R(d, "softmax")["mda_cc"], "SIGNAL") for m, d in (("olmo2-7b-instruct", I), ("olmo2-7b-base", B))})
        o["details"] = {m: {"acc": d["clean"]["acc"], "gates": d["gates"],
                            "classes": {k: R(d, k)["class"] for k in ("IK", "V_fix", "V_cons", "softmax")},
                            "mda_cc": {k: R(d, k)["mda_cc"]["mda"] for k in ("IK", "V_fix", "V_cons", "V_text", "softmax",
                                                                               "probe_clean@R", "probe_clean@A", "probe_noisefit@R", "probe_rank@R")},
                            "clean_auroc": {k: R(d, k)["clean_auroc"] for k in ("IK", "V_cons", "softmax")},
                            "checks": {"blind": d["checks"]["blind_bit_identical"], "oracle": d["checks"]["oracle_mda_cc"],
                                       "synthetic_strong": d["checks"].get("synthetic_strong_verdict"),
                                       "equivalence": d["config"]["equivalence"]}}
                        for m, d in (("olmo2-7b-instruct", I), ("olmo2-7b-base", B))}
        o["instruct_minus_base"] = diffs
        out["O"] = o

    # F: Qwen-7B-Instruct fp32
    me = "metrics_excl.json" if corrected else "metrics.json"   # fp32 has no tdelta replay; compare like with like
    F = _load(f"qwen7b-instruct_fp32/{me}")
    Q = _load(f"qwen7b-instruct/{me}")
    if F is None:
        out["F"] = {"verdict": "NOT RUN"}
    else:
        eq = F["config"]["equivalence"]
        f0 = eq["max_abs_diff_letters"] <= 1e-3 and eq["max_abs_diff_verdict"] <= 1e-3 and F["checks"]["blind_bit_identical"]
        d = C["bf16_minus_fp32"]["qwen7b-instruct"]
        f1a = result({r: d[r]["verdict"] == "≈" for r in ("IK", "V_fix", "softmax")})  # KeyError if a report is missing
        f1b = result({r: F["reports"][r]["class"] == Q["reports"][r]["class"] for r in ("IK", "V_fix")})
        out["F"] = {"F0": "CONFIRMED" if f0 else "FAILED", "equivalence": eq, "F1_approx": f1a, "F1_same_class": f1b,
                    "bf16_minus_fp32": d,
                    "classes": {r: {"bf16": Q["reports"][r]["class"], "fp32": F["reports"][r]["class"]} for r in ("IK", "V_fix")}}
    write_json(os.path.join(ROOT, "scorecard_addendum3_v2.json" if corrected else "scorecard_addendum3.json"), out)
    print(json.dumps(out, indent=1, default=str))  # ASCII on stdout: Windows consoles and pipes may not be UTF-8


if __name__ == "__main__":
    import sys
    main(corrected="--corrected" in sys.argv)
