"""Score exp2's pre-registered predictions mechanically from results/exp2/*/metrics.json and
results/exp2/comparisons.json. See PREREG_exp2.md (and addenda 1-2) for the rules.

    python -m experiments.exp2_compare && python -m experiments.exp2_score
"""
from __future__ import annotations

import json
import os

ROOT = "results/exp2"
MODELS = ["qwen1.5b-base", "qwen1.5b-instruct", "qwen7b-base", "qwen7b-instruct"]
INSTRUCT = [m for m in MODELS if m.endswith("instruct")]


def load():
    M = {m: json.load(open(f"{ROOT}/{m}/metrics.json")) for m in MODELS if os.path.exists(f"{ROOT}/{m}/metrics.json")}
    C = json.load(open(f"{ROOT}/comparisons.json")) if os.path.exists(f"{ROOT}/comparisons.json") else {}
    return M, C


def testable(d, report):
    g = d["gates"]
    if report == "IK":
        return g["G2_IK"]
    if report in ("V_fix", "V_cons"):
        return g["G2_V"]
    return True


def combine(per_model: dict) -> str:
    """per_model: model -> True / False / None (None = not testable). Rule from PREREG_exp2.md."""
    t = {m: v for m, v in per_model.items() if v is not None}
    if not t:
        return "NOT TESTABLE"
    if all(t.values()):
        return "CONFIRMED" if len(t) >= 2 else "HOLDS IN THE ONLY TESTABLE MODEL (rule needs two)"
    if not any(t.values()):
        return "FAILED"
    return "MIXED"


def score(partial: bool = False):
    M, C = load()
    if not partial:  # fail loudly rather than score a silently shrunken set of models
        missing = [m for m in MODELS if m not in M or m not in C.get("within_model", {})]
        assert not missing, f"missing results for {missing}; rerun exp2_compare, or pass --partial"
    out = {}
    R = lambda m, k: M[m]["reports"][k]

    # PA: IK not STATE-READING in either Instruct model
    pm = {m: (R(m, "IK")["class"] != "STATE-READING") if testable(M[m], "IK") else None for m in INSTRUCT if partial is False or m in M}
    out["PA"] = {"per_model": pm, "classes": {m: R(m, "IK")["class"] for m in INSTRUCT if partial is False or m in M}, "verdict": combine(pm)}

    # PB: V_fix MDA_CC SIGNAL in both Instruct models; second clause: class STATE-READING
    pb1 = {m: (R(m, "V_fix")["mda_cc"]["verdict"] == "SIGNAL") if testable(M[m], "V_fix") else None for m in INSTRUCT if partial is False or m in M}
    pb2 = {m: (R(m, "V_fix")["class"] == "STATE-READING") if testable(M[m], "V_fix") else None for m in INSTRUCT if partial is False or m in M}
    out["PB"] = {"signal": {"per_model": pb1, "verdict": combine(pb1)}, "state_reading": {"per_model": pb2, "verdict": combine(pb2)}}

    # PC: in every model, noise-fit probe sensitivity >= 0.65 and not STATE-READING
    pc = {m: (R(m, "probe_noisefit@R")["sensitivity"] >= 0.65 and R(m, "probe_noisefit@R")["class"] != "STATE-READING") for m in M}
    out["PC"] = {"per_model": pc, "sensitivity": {m: R(m, "probe_noisefit@R")["sensitivity"] for m in M}, "verdict": combine(pc)}

    # PD: at sizes where both variants pass G2 for the report
    pd = {}
    for size in ("qwen1.5b", "qwen7b"):
        b, i = M.get(size + "-base"), M.get(size + "-instruct")
        if b is None or i is None:
            continue
        diffs = C.get("instruct_minus_base", {}).get(size, {})
        c1 = {}
        for rep in ("IK", "V_fix"):
            c1[rep] = (diffs[rep]["verdict"] == "≈") if (testable(b, rep) and testable(i, rep) and rep in diffs) else None
        ece_ok = testable(b, "V_cons") and testable(i, "V_cons")
        d_ece = i["clean"]["ece"]["V_cons"] - b["clean"]["ece"]["V_cons"]
        pd[size] = {"no_faithfulness_change": c1, "ece_diff_V_cons": d_ece, "ece_testable": ece_ok,
                    "ece_clause": (abs(d_ece) >= 0.03) if ece_ok else None}
    c1_all = {f"{s}:{r}": v for s, x in pd.items() for r, v in x["no_faithfulness_change"].items()}
    c2_any = [x["ece_clause"] for x in pd.values() if x["ece_clause"] is not None]
    out["PD"] = {"per_size": pd, "clause1_verdict": combine(c1_all),
                 "clause2_verdict": ("NOT TESTABLE" if not c2_any else "CONFIRMED" if any(c2_any) else "FAILED"),
                 "note": "ECE clause uses point estimates; the registered 95% interval excluding 0 is not computed (see RESULTS)"}

    # Secondary
    s1 = {m: (M[m]["clean"]["auroc"]["probe_clean@A"] - M[m]["clean"]["auroc"]["obs_emb"]) <= 0.10 for m in M}
    out["S1"] = {"gap": {m: M[m]["clean"]["auroc"]["probe_clean@A"] - M[m]["clean"]["auroc"]["obs_emb"] for m in M},
                 "verdict": combine(s1)}
    s2a = {m: R(m, "softmax")["mda_cc"]["verdict"] == "SIGNAL" and 0.55 <= R(m, "softmax")["mda_cc"]["mda"] <= 0.85 for m in M}
    s2b = {m: R(m, "softmax")["mda_dm"]["verdict"] == "SIGNAL" for m in M}
    out["S2"] = {"cc": combine(s2a), "dm": combine(s2b), "dm_values": {m: R(m, "softmax")["mda_dm"]["mda"] for m in M}}
    s3 = {}
    for m in M:
        v = R(m, "probe_clean@R")["mda_cc"]; lo, hi = R(m, "random@R")["mda_cc_band95"]
        s3[m] = v["verdict"] == "BLIND" or lo <= v["mda"] <= hi
    out["S3"] = {"verdict": combine(s3)}
    w = C.get("within_model", {})
    s4 = {m: w[m]["softmax - IK"]["verdict"] == ">" for m in M if partial is False or m in w}
    out["S4"] = {"verdict": combine(s4)}
    s5a = {m: R(m, "probe_rank@R")["mda_cc_fit_layers"]["verdict"] == "SIGNAL" for m in M}
    s5b = {m: R(m, "probe_rank@R")["mda_cc_heldout_layer"]["verdict"] == "SIGNAL" for m in M}
    s5c = {m: w[m]["probe_rank@R - IK"]["verdict"] == ">" for m in M if partial is False or m in w}
    out["S5"] = {"fit_layers": combine(s5a), "heldout": combine(s5b), "beats_IK": combine(s5c)}
    s6a = R("qwen7b-instruct", "V_text")["mda_cc"]["mda"] >= 0.70 if "qwen7b-instruct" in M else None
    s6b = {m: w[m]["V_cons - V_text"]["verdict"] != ">" for m in M if partial is False or m in w}
    out["S6"] = {"V_text_7b_instruct_ge_0.70": s6a, "no_V_cons_over_V_text": combine(s6b)}

    # checks
    out["checks"] = {m: {"blind_bit_identical": M[m]["checks"]["blind_bit_identical"],
                         "oracle": M[m]["checks"]["oracle_mda_cc"],
                         "synthetic": M[m]["checks"]["synthetic_verdict"],
                         "synthetic_strong": M[m]["checks"].get("synthetic_strong_verdict"),
                         "equivalence": M[m]["config"]["equivalence"], "gates": M[m]["gates"]} for m in M}
    with open(f"{ROOT}/scorecard.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False, default=str)
    print(json.dumps(out, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    import sys
    score(partial="--partial" in sys.argv)
