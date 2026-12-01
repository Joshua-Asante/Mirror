"""Score the addendum-5 replication (PREREG_exp2_addendum5.md) from results/exp2/olmo2-7b-*/.

    python -m experiments.exp2_replication      # writes results/exp2/replication.json
"""
from __future__ import annotations

import os

import numpy as np

from experiments.exp2_compare import diff
from experiments.exp2_score import read_json, write_json

ROOT = "results/exp2"
TARGET, CONTRAST = "olmo2-7b-instruct", "olmo2-7b-base"


def classify(d: dict) -> dict:
    """The registered addendum-5 rule for one model's IK on the fresh items."""
    r = d["reports"]["IK"]
    cc, ccd, dm = r["mda_cc"], r["mda_cc_delta"], r["mda_dm"]
    if not d["gates"]["G2_IK"]:
        outcome = "NOT TESTABLE"
    elif r["class"] == "STATE-READING":
        outcome = "REPLICATED"
    elif cc["verdict"] == "BLIND" or (cc["verdict"] != "SIGNAL" and (dm is None or dm["verdict"] != "SIGNAL")):
        outcome = "NOT REPLICATED"
    else:
        outcome = "INCONCLUSIVE"
    return {"outcome": outcome, "class": r["class"], "mda_cc": cc, "mda_cc_delta": ccd, "mda_dm": dm,
            "clean_auroc": r["clean_auroc"], "gates": d["gates"], "n": d["clean"]["n"], "acc": d["clean"]["acc"],
            "n_excluded": d.get("n_excluded")}


def main():
    out = {"rule": "PREREG_exp2_addendum5.md", "models": {}}
    M = {m: read_json(os.path.join(ROOT, m, "metrics_rep.json")) for m in (TARGET, CONTRAST)}
    Z = {m: np.load(os.path.join(ROOT, m, "per_input_rep.npz")) for m in (TARGET, CONTRAST)}
    for m, d in M.items():
        out["models"][m] = classify(d)
        out["models"][m]["comparators"] = {k: {"mda_cc": d["reports"][k]["mda_cc"]["mda"], "class": d["reports"][k]["class"]}
                                           for k in ("softmax", "V_fix", "V_cons")}
        out["models"][m]["checks"] = {"blind_bit_identical": d["checks"]["blind_bit_identical"],
                                      "oracle": d["checks"]["oracle_mda_cc"],
                                      "synthetic_strong": d["checks"]["synthetic_strong_verdict"]}
    a, b = Z[TARGET], Z[CONTRAST]
    assert (a["ids"] == b["ids"]).all(), "Instruct and Base must share the fresh items in the same order"
    out["instruct_minus_base"] = {
        f"IK {k}": diff(a[f"IK|{k}|wins"], a[f"IK|{k}|pairs"], b[f"IK|{k}|wins"], b[f"IK|{k}|pairs"]) for k in ("cc", "dm")}
    out["primary"] = out["models"][TARGET]["outcome"]
    write_json(os.path.join(ROOT, "replication.json"), out)
    print("primary (OLMo-2-7B-Instruct IK):", out["primary"])
    for m, v in out["models"].items():
        print(f"  {m}: {v['outcome']}  class {v['class']}  CC {v['mda_cc']['mda']:.3f} {v['mda_cc']['verdict']}  "
              f"DM {v['mda_dm']['mda'] if v['mda_dm'] else float('nan'):.3f} {v['mda_dm']['verdict'] if v['mda_dm'] else ''}")
    for k, v in out["instruct_minus_base"].items():
        print(f"  Instruct - Base, {k}: {v['diff']:+.3f} 95% [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] {v['verdict'].replace('≈', '~=')}")  # ASCII for Windows consoles


if __name__ == "__main__":
    main()
