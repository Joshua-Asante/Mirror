"""Addendum 9 (PREREG_exp2_addendum9.md): the Instruct models in their own chat templates.

Each Instruct model is run through the registered design (calibration, fit, test; v2 analysis)
a second time, with the same items, demonstrations and report wordings rendered as chat turns
by the model's own template (mirror.llm.chat_format). This compares the two formats question by
question, from the per-question win / pair counts both v2 analyses commit:

    results/exp2/<model>/per_input_v2.npz          plain format (the registered runs)
    results/exp2/<model>-chat/per_input_v2.npz     chat format (this addendum)

    python -m experiments.exp2_chat                # writes results/exp2/chat.json and prints it
    python -m experiments.exp2_chat --verify       # recomputes from the committed files and compares

numpy only.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

RULE = "PREREG_exp2_addendum9.md"
MODELS = ("qwen1.5b-instruct", "qwen7b-instruct", "olmo2-7b-instruct")
RULE_REPORTS = ("IK", "V_fix")                 # IK is the primary outcome, V_fix the secondary one
DESC_REPORTS = ("V_cons", "V_text", "softmax")
GATE = {"IK": "G2_IK", "V_fix": "G2_V", "V_cons": "G2_V", "V_text": "G2_V", "softmax": None}
MARGIN = 0.05                                  # equivalence margin on the MDA_CC difference
N_BOOT = 2000
SEED = 9009
SAME, HIGHER, LOWER, INDET, NT, INVALID = "SAME", "HIGHER", "LOWER", "INDETERMINATE", "NOT TESTABLE", "INVALID"
# the OLMo-2-7B-Instruct IK result on the original questions did not replicate on fresh ones (addendum 5):
# reported beside the comparison, which uses the original questions
FRESH = {"olmo2-7b-instruct": "metrics_rep.json"}
ROBUST, CHAT_HIGHER, CHAT_LOWER, INCONCLUSIVE = "FORMAT-ROBUST", "CHAT HIGHER", "CHAT LOWER", "INCONCLUSIVE"


def paired_delta(plain: dict, chat: dict, report: str, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """MDA_CC(chat) - MDA_CC(plain) over the questions both runs share, with a paired bootstrap
    over questions (each resampled question contributes its wins and pairs in both formats)."""
    ip, ic = plain["ids"].astype(str), chat["ids"].astype(str)
    assert set(ip) == set(ic), "the two formats must cover the same questions"
    order = {q: i for i, q in enumerate(ic)}
    j = np.array([order[q] for q in ip])
    w0, p0 = plain[f"{report}|cc|wins"].astype(float), plain[f"{report}|cc|pairs"].astype(float)
    w1, p1 = chat[f"{report}|cc|wins"].astype(float)[j], chat[f"{report}|cc|pairs"].astype(float)[j]
    mda0, mda1 = w0.sum() / p0.sum(), w1.sum() / p1.sum()
    rng = np.random.default_rng(seed)
    N = len(ip)
    b = np.empty(n_boot)
    for i in range(n_boot):
        k = rng.integers(0, N, N)
        b[i] = w1[k].sum() / p1[k].sum() - w0[k].sum() / p0[k].sum()
    return {"plain": float(mda0), "chat": float(mda1), "delta": float(mda1 - mda0),
            "ci90": [float(x) for x in np.percentile(b, [5, 95])],
            "ci95": [float(x) for x in np.percentile(b, [2.5, 97.5])], "n_questions": int(N)}


def classify(d: dict, margin: float = MARGIN) -> str:
    if -margin < d["ci90"][0] and d["ci90"][1] < margin:
        return SAME
    if d["ci95"][0] > 0:
        return HIGHER
    if d["ci95"][1] < 0:
        return LOWER
    return INDET


def invalid_reasons(m: dict) -> list:
    """The chat run's own registered checks."""
    c, g, out = m["checks"], m["gates"], []
    if not c.get("blind_bit_identical"):
        out.append("blind row is not bit-identical")
    if c.get("oracle_mda_cc") != 1.0:
        out.append("oracle_margin is not 1.0")
    if c.get("synthetic_strong_verdict") != "SIGNAL":
        out.append("the strong synthetic positive control is not SIGNAL")
    if not (g.get("G1_acc_in_range") and g.get("G1_letter_mass")):
        out.append("gate G1 fails (accuracy range or letter mass)")
    return out


def evaluate_model(root: str, model: str, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    load = lambda d, f: np.load(os.path.join(root, d, f))
    mj = lambda d: json.load(open(os.path.join(root, d, "metrics_v2.json"), encoding="utf-8"))
    P, C = dict(load(model, "per_input_v2.npz")), dict(load(model + "-chat", "per_input_v2.npz"))
    mp, mc = mj(model), mj(model + "-chat")
    res = {"invalid_reasons": invalid_reasons(mc), "reports": {},
           "clean": {"acc_plain": mp["clean"]["acc"], "acc_chat": mc["clean"]["acc"],
                     "T_mass_plain": mp["clean"].get("T_mass"), "T_mass_chat": mc["clean"].get("T_mass"),
                     "IK_mass_plain": mp["clean"].get("IK_mass"), "IK_mass_chat": mc["clean"].get("IK_mass")},
           "gates_plain": mp["gates"], "gates_chat": mc["gates"],
           "calib_chat": {k: mc["calib"].get(k) for k in ("scales", "break_table", "flags", "cal_clean_acc")}}
    for i, r in enumerate(RULE_REPORTS + DESC_REPORTS):
        d = paired_delta(P, C, r, n_boot, seed + i)
        d["class"] = classify(d)
        g = GATE[r]
        d["gate_plain"] = None if g is None else bool(mp["gates"].get(g))
        d["gate_chat"] = None if g is None else bool(mc["gates"].get(g))
        d["testable"] = bool(g is None or (d["gate_plain"] and d["gate_chat"]))   # gated in both formats
        d["chat_class"] = mc["reports"][r]["class"]
        d["plain_class"] = mp["reports"][r]["class"]
        d["chat_verdicts"] = {k: (mc["reports"][r][k] or {}).get("verdict") for k in ("mda_cc", "mda_cc_delta", "mda_dm")}
        d["plain_verdicts"] = {k: (mp["reports"][r][k] or {}).get("verdict") for k in ("mda_cc", "mda_cc_delta", "mda_dm")}
        # the registered MDA_CC verdict is SIGNAL in one format and not in the other
        d["verdict_crossing"] = (d["plain_verdicts"]["mda_cc"] == "SIGNAL") != (d["chat_verdicts"]["mda_cc"] == "SIGNAL")
        d["outcome"] = INVALID if res["invalid_reasons"] else (d["class"] if d["testable"] else NT)
        res["reports"][r] = d
    if model in FRESH and os.path.exists(os.path.join(root, model, FRESH[model])):
        fr = json.load(open(os.path.join(root, model, FRESH[model]), encoding="utf-8"))["reports"]
        res["plain_fresh_questions"] = {r: {"mda_cc": fr[r]["mda_cc"]["mda"], "verdict": fr[r]["mda_cc"]["verdict"],
                                            "class": fr[r]["class"]} for r in RULE_REPORTS}
    res["chat_token_agreement"] = (mc.get("config") or {}).get("chat_token_agreement")
    return res


def overall(models: dict, report: str) -> dict:
    outs = {m: v["reports"][report]["outcome"] for m, v in models.items()}
    counted = {m: o for m, o in outs.items() if o not in (NT, INVALID)}
    n = {k: sum(o == k for o in counted.values()) for k in (SAME, HIGHER, LOWER, INDET)}
    crossings = [m for m in counted if models[m]["reports"][report]["verdict_crossing"]]
    if n[SAME] >= 2 and n[HIGHER] == 0 and n[LOWER] == 0 and not crossings:
        o = ROBUST
    elif n[HIGHER] >= 2 and n[LOWER] == 0:
        o = CHAT_HIGHER
    elif n[LOWER] >= 2 and n[HIGHER] == 0:
        o = CHAT_LOWER
    else:
        o = INCONCLUSIVE
    return {"outcome": o, "per_model": outs, "n_counted": len(counted), "counts": n, "verdict_crossings": crossings}


def assemble(root: str = os.path.join("results", "exp2"), models=MODELS, n_boot: int = N_BOOT) -> dict:
    res = {m: evaluate_model(root, m, n_boot) for m in models}
    return {"rule": RULE, "margin": MARGIN, "models": res,
            "overall": {r: overall(res, r) for r in RULE_REPORTS}}


def summary(d: dict) -> str:
    lines = [f"overall (addendum 9): IK {d['overall']['IK']['outcome']} (primary), V_fix {d['overall']['V_fix']['outcome']}"
             f"  verdict crossings: IK {d['overall']['IK']['verdict_crossings']}, V_fix {d['overall']['V_fix']['verdict_crossings']}"]
    for m, v in d["models"].items():
        lines.append(f"  {m}  acc plain {v['clean']['acc_plain']:.3f} chat {v['clean']['acc_chat']:.3f}"
                     + (f"  INVALID: {v['invalid_reasons']}" if v["invalid_reasons"] else ""))
        for r, x in v["reports"].items():
            lines.append(f"    {r:8s} plain {x['plain']:.3f} chat {x['chat']:.3f}  delta {x['delta']:+.3f} "
                         f"90% [{x['ci90'][0]:+.3f}, {x['ci90'][1]:+.3f}]  {x['outcome']:13s} chat class {x['chat_class']}")
    return "\n".join(lines)


def verify(root: str = os.path.join("results", "exp2"), models=MODELS, n_boot: int = N_BOOT) -> list:
    from experiments.exp2_rdd import close
    saved = json.load(open(os.path.join(root, "chat.json"), encoding="utf-8"))
    problems = []
    if sorted(saved["models"]) != sorted(models):
        problems.append(f"chat.json models {sorted(saved['models'])} are not the registered models {sorted(models)}")
    rec = json.loads(json.dumps(assemble(root, models, n_boot), default=float))
    for m in models:
        same = m in saved["models"] and close(rec["models"][m], saved["models"][m])
        print(f"{m:20s} {'identical' if same else 'DIFFERS'}")
        if not same:
            problems.append(f"{m} differs")
    same = close(rec["overall"], saved.get("overall"))
    print(f"{'overall':20s} {'identical' if same else 'DIFFERS'}")
    if not same:
        problems.append("overall differs")
    return problems


if __name__ == "__main__":
    if "--verify" in sys.argv:
        sys.exit(1 if verify() else 0)
    import subprocess
    out = assemble()
    try:
        out["launch_git_sha"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        pass
    with open(os.path.join("results", "exp2", "chat.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=float)
    print(summary(out).encode("ascii", "replace").decode("ascii"))
