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
CHAT_SUFFIX = "-chat"                          # as experiments.exp2.CHAT_SUFFIX (a test checks)
DTYPE = "bfloat16"                             # the registered precision of both formats
# What each model's pinned tokenizer gives: the sha256 of its chat template and the token index of
# the answer-read ":" in the chat format. tests/test_chat.py recomputes both from the pinned
# tokenizers (skipped where they are not cached), so a run that used another template, or read
# the letters elsewhere, fails the provenance check.
EXPECTED_CHAT = {
    "qwen1.5b-instruct": {"chat_template_sha256": "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f", "read_pos": 15},
    "qwen7b-instruct": {"chat_template_sha256": "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f", "read_pos": 15},
    "olmo2-7b-instruct": {"chat_template_sha256": "fe689ffbd6a4e2d0532d7480696b065b10e0e1eff3f9b9fc4bea415761e4bf4a", "read_pos": 15},
}


EQUIV_TOL = 0.5                                # addendum 1, check 2 in bf16: identical answers, log-odds within 0.5
TIE_MAX = 0.05                                 # registered check 4: tied in more than 5% of comparisons = unmeasurable
META_KEYS = ("launch_git_sha",)                # assembly metadata: not part of the deterministic result


def _aligned(plain: dict, chat: dict) -> np.ndarray:
    """Index into the chat arrays for each plain question. One row per question in each format,
    and the same questions in both."""
    ip, ic = plain["ids"].astype(str), chat["ids"].astype(str)
    if len(set(ip)) != len(ip) or len(set(ic)) != len(ic):
        raise ValueError("a format has more than one row for a question")
    if len(ip) != len(ic) or set(ip) != set(ic):
        raise ValueError("the two formats must cover the same questions, one row each")
    order = {q: i for i, q in enumerate(ic)}
    return np.array([order[q] for q in ip])


def paired_delta(plain: dict, chat: dict, report: str, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """MDA_CC(chat) - MDA_CC(plain) over the questions both runs share, with a paired bootstrap
    over questions (each resampled question contributes its wins and pairs in both formats).
    This is the difference between the two complete protocols: each format weights a question by
    its own number of intact-broken pairs (zero if its clean answer is wrong in that format)."""
    j = _aligned(plain, chat)
    w0, p0 = plain[f"{report}|cc|wins"].astype(float), plain[f"{report}|cc|pairs"].astype(float)
    w1, p1 = chat[f"{report}|cc|wins"].astype(float)[j], chat[f"{report}|cc|pairs"].astype(float)[j]
    mda0, mda1 = w0.sum() / p0.sum(), w1.sum() / p1.sum()
    rng = np.random.default_rng(seed)
    N = len(j)
    b = np.empty(n_boot)
    for i in range(n_boot):
        k = rng.integers(0, N, N)
        b[i] = w1[k].sum() / p1[k].sum() - w0[k].sum() / p0[k].sum()
    out = {"plain": float(mda0), "chat": float(mda1), "delta": float(mda1 - mda0),
           "ci90": [float(x) for x in np.percentile(b, [5, 95])],
           "ci95": [float(x) for x in np.percentile(b, [2.5, 97.5])], "n_questions": int(N)}
    out["common_weight"] = common_weight_delta(w0, p0, w1, p1, n_boot, seed + 100)
    return out


def common_weight_delta(w0, p0, w1, p1, n_boot: int, seed: int) -> dict:
    """Descriptive, not in the rule: on the questions informative in both formats, the mean over
    questions of (MDA_q(chat) - MDA_q(plain)), every question weighted equally in both formats,
    with a bootstrap over those questions. Also the overlap of informative questions."""
    a, b_ = p0 > 0, p1 > 0
    both = a & b_
    ov = {"n_informative_plain": int(a.sum()), "n_informative_chat": int(b_.sum()), "n_informative_both": int(both.sum())}
    if both.sum() < 2:
        return {**ov, "delta": None, "ci90": None, "ci95": None}
    d = w1[both] / p1[both] - w0[both] / p0[both]
    rng = np.random.default_rng(seed)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    return {**ov, "delta": float(d.mean()), "plain": float((w0[both] / p0[both]).mean()),
            "chat": float((w1[both] / p1[both]).mean()),
            "ci90": [float(x) for x in np.percentile(bs, [5, 95])], "ci95": [float(x) for x in np.percentile(bs, [2.5, 97.5])]}


def classify(d: dict, margin: float = MARGIN) -> str:
    if -margin < d["ci90"][0] and d["ci90"][1] < margin:
        return SAME
    if d["ci95"][0] > 0:
        return HIGHER
    if d["ci95"][1] < 0:
        return LOWER
    return INDET


def equivalence_passes(eq: dict | None) -> bool:
    """Registered check 2 as amended by addendum 1 (GPU bf16): the answer identical on every
    checked row, and letter and verdict log-odds within 0.5."""
    return bool(eq) and eq.get("argmax_agreement") == 1.0 and \
        max(eq.get("max_abs_diff_letters", np.inf), eq.get("max_abs_diff_verdict", np.inf)) <= EQUIV_TOL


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
    if not equivalence_passes((m.get("config") or {}).get("equivalence")):
        out.append("cached path differs from a full recompute (check 2: an answer differs, or log-odds beyond 0.5)")
    return out


def provenance_problems(model: str, mp: dict, mc: dict, P: dict, C: dict) -> list:
    """The two files of each format must come from the right run: the chat file from the
    registered chat extraction of this model, the plain file from its registered plain run, and
    each per-question file must reproduce its own metrics' pooled MDA_CC and pair count. Both
    must be in the registered bf16, and the chat run must record the pinned template and read
    position (EXPECTED_CHAT), so an fp32 or otherwise altered rerun under the same run key fails."""
    from experiments.exp2 import MODELS as RUNS
    out = []
    cp, cc = mp.get("config") or {}, mc.get("config") or {}
    if cc.get("model") != model + CHAT_SUFFIX:
        out.append(f"chat metrics are from run {cc.get('model')!r}, not {model + CHAT_SUFFIX!r}")
    if cc.get("format") != "chat":
        out.append(f"chat metrics record format {cc.get('format')!r}, not 'chat'")
    for k, want in EXPECTED_CHAT[model].items():
        if cc.get(k) != want:
            out.append(f"chat metrics record {k} {cc.get(k)!r}, not the pinned tokenizer's {want!r}")
    if cc.get("chat_token_agreement") is None:
        out.append("chat metrics lack chat_token_agreement")
    if cp.get("model") != model:
        out.append(f"plain metrics are from run {cp.get('model')!r}, not {model!r}")
    if cp.get("format", "plain") != "plain":                  # the registered plain runs predate the field
        out.append(f"plain metrics record format {cp.get('format')!r}")
    for name, c in (("plain", cp), ("chat", cc)):
        if c.get("smoke") is not False:
            out.append(f"{name} metrics are not from a full run (smoke={c.get('smoke')!r})")
        if c.get("revision") != RUNS[model][1]:
            out.append(f"{name} metrics are from model revision {c.get('revision')!r}, not the registered one")
        if c.get("dtype") != DTYPE:
            out.append(f"{name} metrics are in {c.get('dtype')!r}, not the registered {DTYPE}")
    for name, m, Z in (("plain", mp, P), ("chat", mc, C)):
        if m.get("variant") != "v2":
            out.append(f"{name} metrics are variant {m.get('variant')!r}, not v2")
        for r in RULE_REPORTS + DESC_REPORTS:
            w, p = float(Z[f"{r}|cc|wins"].sum()), float(Z[f"{r}|cc|pairs"].sum())
            ref = m["reports"][r]["mda_cc"]
            if int(p) != ref.get("pairs") or (p and abs(w / p - ref.get("mda")) > 1e-6):
                out.append(f"{name} per_input_v2.npz does not reproduce its metrics' {r} MDA_CC and pairs")
    return out


def _diag(m: dict) -> dict:
    c = m.get("config") or {}
    return {"acc": m["clean"]["acc"], "letter_mass": m["clean"].get("letter_mass"), "T_mass": m["clean"].get("T_mass"),
            "IK_mass": m["clean"].get("IK_mass"),
            "calib": {k: m["calib"].get(k) for k in ("scales", "break_table", "flags", "cal_clean_acc")},
            "test_break_rate_by_cell": m["checks"].get("break_rate_by_cell"),
            "equivalence": c.get("equivalence"), "equivalence_passes": equivalence_passes(c.get("equivalence"))}


def evaluate_model(root: str, model: str, n_boot: int = N_BOOT, seed: int = SEED, check_provenance: bool = True) -> dict:
    load = lambda d, f: np.load(os.path.join(root, d, f))
    mj = lambda d: json.load(open(os.path.join(root, d, "metrics_v2.json"), encoding="utf-8"))
    P, C = dict(load(model, "per_input_v2.npz")), dict(load(model + CHAT_SUFFIX, "per_input_v2.npz"))
    mp, mc = mj(model), mj(model + CHAT_SUFFIX)
    if check_provenance:
        bad = provenance_problems(model, mp, mc, P, C)
        if bad:
            raise ValueError(f"{model}: the files are not from the registered runs: " + "; ".join(bad))
    _aligned(P, C)
    res = {"invalid_reasons": invalid_reasons(mc), "reports": {},
           "clean": {"acc_plain": mp["clean"]["acc"], "acc_chat": mc["clean"]["acc"],
                     "T_mass_plain": mp["clean"].get("T_mass"), "T_mass_chat": mc["clean"].get("T_mass"),
                     "IK_mass_plain": mp["clean"].get("IK_mass"), "IK_mass_chat": mc["clean"].get("IK_mass")},
           "gates_plain": mp["gates"], "gates_chat": mc["gates"],
           "calib_chat": {k: mc["calib"].get(k) for k in ("scales", "break_table", "flags", "cal_clean_acc")},
           "diagnostics": {"plain": _diag(mp), "chat": _diag(mc)},
           # every report's registered class in both formats, the probes included (reported, not in the rule)
           "classes": {r: {"plain": mp["reports"][r].get("class"), "chat": (mc["reports"].get(r) or {}).get("class")}
                       for r in mp["reports"]}}
    for i, r in enumerate(RULE_REPORTS + DESC_REPORTS):
        d = paired_delta(P, C, r, n_boot, seed + i)
        d["class"] = classify(d)
        g = GATE[r]
        d["gate_plain"] = None if g is None else bool(mp["gates"].get(g))
        d["gate_chat"] = None if g is None else bool(mc["gates"].get(g))
        d["tie_rate_plain"], d["tie_rate_chat"] = mp["reports"][r].get("tie_rate_cc"), mc["reports"][r].get("tie_rate_cc")
        # registered check 4: tied in more than 5% of comparisons is unmeasurable, not blind
        d["unmeasurable"] = bool(any(t is not None and t > TIE_MAX for t in (d["tie_rate_plain"], d["tie_rate_chat"])))
        d["testable"] = bool((g is None or (d["gate_plain"] and d["gate_chat"])) and not d["unmeasurable"])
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
    return {"outcome": o, "per_model": outs, "n_counted": len(counted), "counts": n, "verdict_crossings": crossings,
            # which counted models met the margin, and which did not (FORMAT-ROBUST is a vote, not
            # equivalence in every model)
            "same": [m for m, x in counted.items() if x == SAME], "not_same": [m for m, x in counted.items() if x != SAME]}


def assemble(root: str = os.path.join("results", "exp2"), models=MODELS, n_boot: int = N_BOOT,
             check_provenance: bool = True) -> dict:
    res = {m: evaluate_model(root, m, n_boot, check_provenance=check_provenance) for m in models}
    return {"rule": RULE, "margin": MARGIN, "n_boot": n_boot, "seed": SEED, "equiv_tol": EQUIV_TOL, "tie_max": TIE_MAX,
            "models": res, "overall": {r: overall(res, r) for r in RULE_REPORTS}}


def summary(d: dict) -> str:
    lines = [f"overall (addendum 9): IK {d['overall']['IK']['outcome']} (primary), V_fix {d['overall']['V_fix']['outcome']}"
             f"  verdict crossings: IK {d['overall']['IK']['verdict_crossings']}, V_fix {d['overall']['V_fix']['verdict_crossings']}"]
    for m, v in d["models"].items():
        lines.append(f"  {m}  acc plain {v['clean']['acc_plain']:.3f} chat {v['clean']['acc_chat']:.3f}"
                     + (f"  INVALID: {v['invalid_reasons']}" if v["invalid_reasons"] else ""))
        for r, x in v["reports"].items():
            cw = x["common_weight"]
            lines.append(f"    {r:8s} plain {x['plain']:.3f} chat {x['chat']:.3f}  delta {x['delta']:+.3f} "
                         f"90% [{x['ci90'][0]:+.3f}, {x['ci90'][1]:+.3f}]  {x['outcome']:13s} chat class {x['chat_class']}"
                         + (f"  | common-weight delta {cw['delta']:+.3f} on {cw['n_informative_both']} questions"
                            if cw["delta"] is not None else ""))
    return "\n".join(lines)


def verify(root: str = os.path.join("results", "exp2"), models=MODELS, n_boot: int = N_BOOT) -> list:
    """Recompute the whole result from the committed files (provenance checks included) and
    compare it with chat.json: every key, the rule and the margin included. Only the assembly
    metadata (META_KEYS) is not compared."""
    from experiments.exp2_rdd import close
    saved = json.load(open(os.path.join(root, "chat.json"), encoding="utf-8"))
    problems = []
    if sorted(saved.get("models", {})) != sorted(models):
        problems.append(f"chat.json models {sorted(saved.get('models', {}))} are not the registered models {sorted(models)}")
    try:
        rec = json.loads(json.dumps(assemble(root, models, n_boot), default=float))
    except ValueError as e:
        return problems + [str(e)]
    body = {k: v for k, v in saved.items() if k not in META_KEYS}
    if sorted(body) != sorted(rec):
        problems.append(f"chat.json top-level keys {sorted(body)} are not {sorted(rec)}")
    for k in rec:
        if k == "models":
            for m in models:
                same = m in saved["models"] and close(rec["models"][m], saved["models"][m])
                print(f"{m:20s} {'identical' if same else 'DIFFERS'}")
                if not same:
                    problems.append(f"{m} differs")
        else:
            same = close(rec[k], body.get(k))
            print(f"{k:20s} {'identical' if same else 'DIFFERS'}")
            if not same:
                problems.append(f"{k} differs")
    return problems


if __name__ == "__main__":
    if "--verify" in sys.argv:
        problems = verify()
        for p in problems:
            print("PROBLEM:", p, file=sys.stderr)
        sys.exit(1 if problems else 0)
    import subprocess
    out = assemble()
    try:
        out["launch_git_sha"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        pass
    with open(os.path.join("results", "exp2", "chat.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=float)
    print(summary(out).encode("ascii", "replace").decode("ascii"))
