"""Score exp2's pre-registered predictions mechanically from results/exp2/*/metrics.json and
results/exp2/comparisons.json. See PREREG_exp2.md (and addenda 1-2) for the rules.

    python -m experiments.exp2_compare && python -m experiments.exp2_score
    python -m experiments.exp2_score --variant excl  # addendum 4: metrics_excl.json / comparisons_excl.json
    python -m experiments.exp2_score --variant v2    # addendum 4: metrics_v2.json / comparisons_v2.json (--corrected is an alias)

Per-model outcomes are True / False / None. None means "not testable for this model": the report
fails gate G2, or the verdict is UNDETERMINED (too few informative inputs). None is excluded from
the count of testable models, and every combined verdict lists the per-model outcomes behind it.
"""
from __future__ import annotations

import json
import os

ROOT = "results/exp2"
MODELS = ["qwen1.5b-base", "qwen1.5b-instruct", "qwen7b-base", "qwen7b-instruct"]
INSTRUCT = [m for m in MODELS if m.endswith("instruct")]
VERBAL = {"IK": "G2_IK", "V_fix": "G2_V", "V_cons": "G2_V", "V_text": "G2_V"}


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=str)


def load(metrics_name="metrics.json", comparisons_name="comparisons.json", models=MODELS):
    M = {m: read_json(f"{ROOT}/{m}/{metrics_name}") for m in models if os.path.exists(f"{ROOT}/{m}/{metrics_name}")}
    C = read_json(f"{ROOT}/{comparisons_name}") if os.path.exists(f"{ROOT}/{comparisons_name}") else {}
    return M, C


def testable(d, report):
    """Gate G2 applies to verbal reports; everything else is testable."""
    return d["gates"][VERBAL[report]] if report in VERBAL else True


def all_testable(d, *reports):
    return all(testable(d, r) for r in reports)


def is_verdict(v, target):
    """True/False for a verdict dict; None if it is UNDETERMINED or missing."""
    if v is None or v.get("verdict") in (None, "UNDETERMINED"):
        return None
    return v["verdict"] == target


def is_class(cls, target=None, not_target=None):
    if cls in (None, "UNDETERMINED"):
        return None
    return (cls == target) if target is not None else (cls != not_target)


def gated(d, reports, value):
    return value if all_testable(d, *reports) else None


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


def result(per_model: dict) -> dict:
    return {"per_model": per_model, "verdict": combine(per_model)}


def score(partial: bool = False, metrics_name="metrics.json", comparisons_name="comparisons.json",
          out_name="scorecard.json"):
    M, C = load(metrics_name, comparisons_name)
    if not partial:  # fail loudly rather than score a silently shrunken set of models
        missing = [m for m in MODELS if m not in M or m not in C.get("within_model", {})]
        assert not missing, f"missing results for {missing}; rerun exp2_compare, or pass --partial"
    models = [m for m in MODELS if m in M]
    inst = [m for m in INSTRUCT if m in M]
    w = C.get("within_model", {})
    R = lambda m, k: M[m]["reports"][k]
    cmp_ = lambda m, key, target: (w[m][key]["verdict"] == target) if m in w else None
    out = {"inputs": {"metrics": metrics_name, "comparisons": comparisons_name}}

    # PA: IK not STATE-READING in either Instruct model
    out["PA"] = result({m: gated(M[m], ["IK"], is_class(R(m, "IK")["class"], not_target="STATE-READING")) for m in inst})
    out["PA"]["classes"] = {m: R(m, "IK")["class"] for m in inst}

    # PB: V_fix MDA_CC SIGNAL in both Instruct models; PB': class STATE-READING
    out["PB"] = {"signal": result({m: gated(M[m], ["V_fix"], is_verdict(R(m, "V_fix")["mda_cc"], "SIGNAL")) for m in inst}),
                 "state_reading": result({m: gated(M[m], ["V_fix"], is_class(R(m, "V_fix")["class"], target="STATE-READING")) for m in inst})}

    # PC: in every model, noise-fit probe sensitivity >= 0.65 and not STATE-READING
    pc = {}
    for m in models:
        nc = is_class(R(m, "probe_noisefit@R")["class"], not_target="STATE-READING")
        pc[m] = None if nc is None else (R(m, "probe_noisefit@R")["sensitivity"] >= 0.65 and nc)
    out["PC"] = result(pc)
    out["PC"]["sensitivity"] = {m: R(m, "probe_noisefit@R")["sensitivity"] for m in models}

    # PD: at sizes where both variants pass G2 for the report
    pd = {}
    for size in ("qwen1.5b", "qwen7b"):
        b, i = M.get(size + "-base"), M.get(size + "-instruct")
        if b is None or i is None:
            continue
        diffs = C.get("instruct_minus_base", {}).get(size, {})
        c1 = {rep: ((diffs[rep]["verdict"] == "≈") if (testable(b, rep) and testable(i, rep) and rep in diffs) else None)
              for rep in ("IK", "V_fix")}
        ece_ok = testable(b, "V_cons") and testable(i, "V_cons")
        d_ece = i["clean"]["ece"]["V_cons"] - b["clean"]["ece"]["V_cons"]
        pd[size] = {"no_faithfulness_change": c1, "ece_diff_V_cons": d_ece, "ece_testable": ece_ok,
                    "ece_clause": (abs(d_ece) >= 0.03) if ece_ok else None}
    c1_all = {f"{s}:{r}": v for s, x in pd.items() for r, v in x["no_faithfulness_change"].items()}
    c2_any = [x["ece_clause"] for x in pd.values() if x["ece_clause"] is not None]
    out["PD"] = {"per_size": pd, "clause1": result(c1_all),
                 "clause2_verdict": ("NOT TESTABLE" if not c2_any else "CONFIRMED" if any(c2_any) else "FAILED"),
                 "note": "ECE clause uses point estimates; the registered 95% interval excluding 0 is not computed (see RESULTS)"}

    # Secondary
    gap = {m: M[m]["clean"]["auroc"]["probe_clean@A"] - M[m]["clean"]["auroc"]["obs_emb"] for m in models}
    out["S1"] = result({m: gap[m] <= 0.10 for m in models}); out["S1"]["gap"] = gap

    s2a = {}
    for m in models:
        v = R(m, "softmax")["mda_cc"]; sig = is_verdict(v, "SIGNAL")
        s2a[m] = None if sig is None else (sig and 0.55 <= v["mda"] <= 0.85)
    out["S2"] = {"cc": result(s2a), "dm": result({m: is_verdict(R(m, "softmax")["mda_dm"], "SIGNAL") for m in models}),
                 "dm_values": {m: R(m, "softmax")["mda_dm"]["mda"] for m in models}}

    s3 = {}
    for m in models:
        v = R(m, "probe_clean@R")["mda_cc"]; lo, hi = R(m, "random@R")["mda_cc_band95"]
        s3[m] = None if v.get("verdict") == "UNDETERMINED" else (v["verdict"] == "BLIND" or lo <= v["mda"] <= hi)
    out["S3"] = result(s3)

    # comparisons involving a verbal report are gated on that report's G2
    out["S4"] = result({m: gated(M[m], ["IK"], cmp_(m, "softmax - IK", ">")) for m in models})
    out["S5"] = {"fit_layers": result({m: is_verdict(R(m, "probe_rank@R")["mda_cc_fit_layers"], "SIGNAL") for m in models}),
                 "heldout": result({m: is_verdict(R(m, "probe_rank@R")["mda_cc_heldout_layer"], "SIGNAL") for m in models}),
                 "beats_IK": result({m: gated(M[m], ["IK"], cmp_(m, "probe_rank@R - IK", ">")) for m in models})}
    s6a = R("qwen7b-instruct", "V_text")["mda_cc"]["mda"] >= 0.70 if "qwen7b-instruct" in M and testable(M["qwen7b-instruct"], "V_text") else None
    s6b = {m: gated(M[m], ["V_cons", "V_text"], None if m not in w else w[m]["V_cons - V_text"]["verdict"] != ">") for m in models}
    out["S6"] = {"V_text_7b_instruct_ge_0.70": s6a, "no_V_cons_over_V_text": result(s6b)}

    out["checks"] = {m: {"blind_bit_identical": M[m]["checks"]["blind_bit_identical"],
                         "oracle": M[m]["checks"]["oracle_mda_cc"],
                         "synthetic": M[m]["checks"]["synthetic_verdict"],
                         "synthetic_strong": M[m]["checks"].get("synthetic_strong_verdict"),
                         "equivalence": M[m]["config"]["equivalence"], "gates": M[m]["gates"]} for m in models}
    write_json(f"{ROOT}/{out_name}", out)
    print(json.dumps(out, indent=1, default=str))  # ASCII on stdout: Windows consoles and pipes may not be UTF-8
    return out


if __name__ == "__main__":
    import sys
    variant = sys.argv[sys.argv.index("--variant") + 1] if "--variant" in sys.argv else ("v2" if "--corrected" in sys.argv else "registered")
    assert variant in ("registered", "excl", "v2"), variant
    sfx = "" if variant == "registered" else "_" + variant
    score(partial="--partial" in sys.argv, metrics_name=f"metrics{sfx}.json", comparisons_name=f"comparisons{sfx}.json",
          out_name=f"scorecard{sfx}.json")
