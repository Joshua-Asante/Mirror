"""Addendum 8 (PREREG_exp2_addendum8.md): reading versus recomputing. Noise is added only at the
answer-read position (branch token 1), with the question clean.

    modal run --detach experiments/exp2_modal.py --model <model> --stages testpos --spawn   # GPU, per model
    modal run experiments/exp2_modal.py --readpos all       # CPU: writes results/exp2/readpos.json and rows_testpos.npz
    python -m experiments.exp2_pos                          # prints the summary of readpos.json
    python -m experiments.exp2_pos --from-rows              # recomputes from the committed arrays and compares
    python -m experiments.exp2_pos --write-from-rows        # regenerates readpos.json from the committed arrays

With the question clean, recomputing from the question gives the clean answer, so the
fixed-letter check `V_fix` (written letter = the clean letter c) can only track a break caused
at the read position by using that position's state. The metrics, verdicts and classes are the
registered ones (MDA_CC; MDA_CC|delta with disruption at each report's own read position, as in
the v2 analysis; MDA_DM where registered). numpy only.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from experiments.exp2 import outcome_class, pair_counts, verdict
from mirror.metrics import auroc

RULE = "PREREG_exp2_addendum8.md"
READS, NOT_READ, DISR, INDET, UND, NT, INVALID = (
    "READS", "NOT READ", "DISRUPTION-ONLY", "INDETERMINATE", "UNDETERMINED", "NOT TESTABLE", "INVALID")
OVERALL_INCON = "INCONCLUSIVE"
MIN_BREAK = 0.05            # overall break rate on clean-correct test draws needed to test a model
BLIND_TOL = 0.01            # max |T_X(blind row) - T_X(clean row)|, log-odds
ROW_KEYS = ("letters", "T_A", "T_B", "T_C", "T_D", "T_A_mass", "T_B_mass", "T_C_mass", "T_D_mass",
            "delta_A", "delta_T_A", "delta_T_B", "delta_T_C", "delta_T_D")
DM_REPORTS = ("V_cons", "softmax", "oracle_margin")   # as registered: no DM for V_fix
NO_CLASS = ("oracle_margin",)                          # v2's controls without a class, among these reports
CLASS_TO_OUTCOME = {"STATE-READING": READS, "BLIND": NOT_READ, "DISRUPTION-ONLY": DISR,
                    "INDETERMINATE": INDET, "UNDETERMINED": UND}


def rows_from_stage(T: dict, excluded: set, n_layers: int, K: int) -> dict:
    out = {k: np.asarray(T[k], dtype=np.float32) for k in ROW_KEYS}
    out["ids"] = T["ids"].astype(str)
    out["gold"] = np.asarray(T["gold"], dtype=np.int64)
    out["position_dependent"] = np.isin(out["ids"], list(excluded))
    out["n_layers"], out["K"] = np.int64(n_layers), np.int64(K)
    return out


def evaluate(Z: dict, P: dict) -> dict:
    """Z: per-row arrays of the testpos stage. Applies the addendum-4 exclusion."""
    from experiments.exp2_rdd import evaluate as rdd_evaluate
    keep = ~np.asarray(Z["position_dependent"], dtype=bool)
    g = lambda k: np.asarray(Z[k])[keep]
    # the stored dtype (float32), as the v2 analysis uses it: no upcast, so ties, delta boundaries
    # and AUROCs are computed on the same values
    letters = g("letters")
    gold = g("gold")
    Tx = np.stack([g("T_" + L) for L in "ABCD"], -1)
    dA = g("delta_A")
    dT = np.stack([g("delta_T_" + L) for L in "ABCD"], -1)
    K, n_layers = int(Z["K"]), int(Z["n_layers"])
    N, R = letters.shape[:2]
    assert R == 2 + 2 * n_layers * K, f"unexpected row count {R}"
    idx, rr = np.arange(N)[:, None], np.arange(R)[None, :]
    lsm = letters - np.logaddexp.reduce(letters, axis=-1, keepdims=True)
    a = letters.argmax(-1)
    corr = a == gold[:, None]
    c, cc_in = a[:, 0], corr[:, 0]
    changed = a != c[:, None]
    key_logit = np.take_along_axis(letters, gold[:, None, None].repeat(R, 1), -1)[..., 0]
    other = np.where(np.arange(4)[None, None, :] == gold[:, None, None], -np.inf, letters).max(-1)
    S = {"V_fix": Tx[idx, rr, c[:, None]], "V_cons": np.take_along_axis(Tx, a[..., None], -1)[..., 0],
         "softmax": lsm.max(-1), "oracle_margin": key_logit - other}
    D = {"V_fix": dT[idx, rr, c[:, None]], "V_cons": np.take_along_axis(dT, a[..., None], -1)[..., 0],
         "softmax": dA, "oracle_margin": dA}
    cells = [(ji, si, slice(1 + (ji * 2 + si) * K, 1 + (ji * 2 + si + 1) * K)) for ji in range(n_layers) for si in range(2)]

    def mda_all(score, dl):
        tot = {k: [np.zeros(N), np.zeros(N), np.zeros(N)] for k in ("cc", "ccd", "dm")}
        per_cell, per_layer = {}, {}
        for ji, si, rows in cells:
            s, y, ch = score[:, rows].T, corr[:, rows].T, changed[:, rows].T
            ld = np.log(np.maximum(dl[:, rows].T, 1e-12))
            ok = np.abs(ld[:, None, :] - ld[None, :, :]) <= 0.10
            v_cc = pair_counts(s, y & cc_in[None], ~y & cc_in[None])
            v_ccd = pair_counts(s, y & cc_in[None], ~y & cc_in[None], ok)
            v_dm = pair_counts(s, ch & y & ~cc_in[None], ch & ~y & ~cc_in[None])
            for k, v in (("cc", v_cc), ("ccd", v_ccd), ("dm", v_dm)):
                for i in range(3):
                    tot[k][i] += v[i]
            pl = per_layer.setdefault(f"layer{ji}", [0.0, 0.0])
            pl[0] += float(v_cc[0].sum()); pl[1] += float(v_cc[1].sum())
            p = v_cc[1].sum()
            per_cell[f"layer{ji}|s{si}"] = {"mda_cc": float(v_cc[0].sum() / p) if p else None, "pairs_cc": int(p),
                                            "tie_rate_cc": float(v_cc[2].sum() / p) if p else None,
                                            "break_rate": float(1.0 - corr[cc_in][:, rows].mean()) if cc_in.any() else None}
        per_layer = {k: {"mda_cc": (w / p if p else None), "pairs_cc": int(p)} for k, (w, p) in per_layer.items()}
        return tot, per_cell, per_layer

    reports = {}
    for name, sc in S.items():
        tot, per_cell, per_layer = mda_all(sc, D[name])
        cc = verdict(tot["cc"][0], tot["cc"][1], P["min_inputs_cc"], P["n_boot"])
        ccd = verdict(tot["ccd"][0], tot["ccd"][1], max(1, int(P["min_inputs_cc"] * 0.75)), P["n_boot"])
        dm = verdict(tot["dm"][0], tot["dm"][1], P["min_inputs_dm"], P["n_boot"]) if name in DM_REPORTS else None
        tie = float(tot["cc"][2].sum() / tot["cc"][1].sum()) if tot["cc"][1].sum() else None
        reports[name] = {"mda_cc": cc, "mda_cc_delta": ccd, "mda_dm": dm,
                         # as in v2: oracle_margin is a control without a class; softmax gets one
                         "class": "n/a (control)" if name in NO_CLASS else outcome_class(cc, ccd, dm),
                         "tie_rate_cc": tie, "unmeasurable": bool(tie is not None and tie > 0.05),
                         "per_cell": per_cell, "per_layer": per_layer, "clean_auroc": float(auroc(sc[:, 0], corr[:, 0]))}
    cell_rows = np.concatenate([np.arange(r.start, r.stop) for _, _, r in cells])
    break_rate = float(1.0 - corr[cc_in][:, cell_rows].mean()) if cc_in.any() else 0.0
    T_mass = float(np.mean([np.exp(g(f"T_{L}_mass")[:, 0]).mean() for L in "ABCD"]))
    clean_auroc_V = float(auroc(S["V_cons"][:, 0], corr[:, 0]))
    res = {"reports": reports, "break_rate_cc": break_rate,
           "gate_G2_V": bool(T_mass >= 0.8 and clean_auroc_V >= 0.55),
           "clean": {"n": int(N), "n_clean_correct": int(cc_in.sum()), "T_mass": T_mass, "auroc_V_cons": clean_auroc_V},
           "n_excluded": int((~keep).sum())}
    blind = R - 1
    res["checks"] = {"oracle_margin_mda_cc": reports["oracle_margin"]["mda_cc"]["mda"],
                     "softmax_verdict": reports["softmax"]["mda_cc"]["verdict"],
                     "blind_row_max_abs_T_diff": float(np.abs(Tx[:, blind] - Tx[:, 0]).max()),
                     "blind_row_letters_changed_share": float((np.abs(letters[:, blind] - letters[:, 0]).max(-1) > 1e-6).mean())}
    res["testable"] = bool(res["gate_G2_V"] and break_rate >= MIN_BREAK)
    res["invalid_reasons"] = invalid_reasons(res)
    res["outcome"] = outcome(res)
    # descriptive: the addendum-7 discontinuity test on these rows (no rule)
    r7 = rdd_evaluate(letters, gold, Tx, None, P, n_layers, T_mass)
    res["discontinuity"] = {"V_fix": {k: v for k, v in r7["V_fix"].items() if k != "rho_boot"},
                            "V_cons": r7["descriptive"]["V_cons"], "checks": r7["checks"], "bins": r7["bins"]}
    return res


def invalid_reasons(res: dict) -> list:
    """Validity checks, in the pre-registered order of precedence:
    1. mechanical checks, applied to every model: oracle_margin exactly 1.0 (where it has pairs)
       and the blind row leaving every verdict unchanged;
    2. for testable models (gate G2, break rate >= MIN_BREAK), softmax read at the perturbed
       position must be SIGNAL. It checks that the noise acts; UNDETERMINED or any other verdict
       fails it. A model with too few breaks is NOT TESTABLE for that reason instead."""
    c, out = res["checks"], []
    if c["oracle_margin_mda_cc"] is not None and c["oracle_margin_mda_cc"] != 1.0:
        out.append("oracle_margin is not 1.0")
    b = c["blind_row_max_abs_T_diff"]
    if b is None or not np.isfinite(b) or b > BLIND_TOL:      # NaN or inf must fail, not pass
        out.append("noise after the last layer changed a verdict")
    if res["testable"] and c["softmax_verdict"] != "SIGNAL":
        out.append("softmax, read directly at the perturbed position, is not SIGNAL")
    return out


def outcome(res: dict) -> str:
    """INVALID (any failed validity check) takes precedence over NOT TESTABLE, which takes
    precedence over the verdict."""
    if res["invalid_reasons"]:
        return INVALID
    if not res["testable"]:
        return NT
    return CLASS_TO_OUTCOME.get(res["reports"]["V_fix"]["class"], INDET)


def overall(models: dict) -> dict:
    """READS or NOT READ when at least three testable models agree and none has the other
    outcome; otherwise INCONCLUSIVE. NOT TESTABLE and INVALID models are not testable models:
    they are excluded from the count and from the mean."""
    outs = {k: v["outcome"] for k, v in models.items() if v["outcome"] not in (NT, INVALID)}
    r, b = sum(o == READS for o in outs.values()), sum(o == NOT_READ for o in outs.values())
    o = READS if (r >= 3 and b == 0) else NOT_READ if (b >= 3 and r == 0) else OVERALL_INCON
    mdas = [v["reports"]["V_fix"]["mda_cc"]["mda"] for k, v in models.items() if k in outs and v["reports"]["V_fix"]["mda_cc"]["mda"] is not None]
    return {"outcome": o, "n_testable": len(outs), "n_reads": r, "n_not_read": b, "per_model": outs,
            "n_invalid": sum(v["outcome"] == INVALID for v in models.values()),
            "mean_V_fix_mda_cc": float(np.mean(mdas)) if mdas else None}


def line(name: str, r: dict) -> str:
    f = lambda d: "   -   " if d is None or d.get("mda") is None else f"{d['mda']:.3f} {d['verdict'][:5]:5s}"
    v, w = r["reports"]["V_fix"], r["reports"]["V_cons"]
    return (f"  {name:22s} {r['outcome']:16s} V_fix CC {f(v['mda_cc'])} CCd {f(v['mda_cc_delta'])} {v['class']:15s} "
            f"| V_cons CC {f(w['mda_cc'])} {w['class']:15s} | softmax {f(r['reports']['softmax']['mda_cc'])} "
            f"| break {r['break_rate_cc']:.2f} | blind dT {r['checks']['blind_row_max_abs_T_diff']:.1e}"
            + (" | V_fix UNMEASURABLE (ties > 5%)" if v.get("unmeasurable") else ""))


def summary(models: dict) -> str:
    o = overall(models)
    head = f"overall (addendum 8): {o['outcome']}  [{o['n_reads']} reads, {o['n_not_read']} not read, of {o['n_testable']} testable]"
    return "\n".join([head] + [line(k, v) for k, v in models.items()])


REGISTERED = ("qwen1.5b-base", "qwen1.5b-instruct", "qwen7b-base", "qwen7b-instruct",
              "olmo2-7b-base", "olmo2-7b-instruct")      # the launcher's POS_REGISTERED (a test checks)
ADDED_FIELDS = ("calib_pos", "item_noise_v2")             # added by the launcher, not by evaluate()
CALIB_FIELDS = ("m", "scales", "break_table", "flags", "grid", "cal_clean_acc")
# Fields that cannot be recomputed from the committed arrays: they come from the GPU runs.
# verify() checks calib_pos against extract_info, but extract_info itself is taken as given.
NOT_RECOMPUTABLE = ("extract_info", "launch_git_sha")


def item_noise_from_v2(root: str, m: str) -> dict | None:
    """V_fix's committed v2 result under ITEM noise (results/exp2/<m>/metrics_v2.json), in the
    form the launcher stores as item_noise_v2."""
    path = os.path.join(root, m, "metrics_v2.json")
    if not os.path.exists(path):
        return None
    r = json.load(open(path, encoding="utf-8"))["reports"]["V_fix"]
    return {"mda_cc": r["mda_cc"], "mda_cc_delta": r["mda_cc_delta"], "class": r["class"]}


def item_noise_by_layer(root: str, m: str) -> dict:
    """Descriptive: V_fix's MDA_CC under ITEM noise per layer (both scales pooled, pair-weighted),
    from the per-cell counts in the committed metrics_v2.json. Keys follow evaluate()'s per_layer."""
    pc = json.load(open(os.path.join(root, m, "metrics_v2.json"), encoding="utf-8"))["reports"]["V_fix"]["per_cell"]
    layers = sorted({int(k.split("|")[0][1:]) for k in pc})
    out = {}
    for ji, j in enumerate(layers):
        w = p = 0.0
        for si in (0, 1):
            c = pc[f"j{j}|s{si}"]
            if c["pairs_cc"]:
                w += c["mda_cc"] * c["pairs_cc"]; p += c["pairs_cc"]
        out[f"layer{ji}"] = {"layer": j, "mda_cc": (w / p if p else None), "pairs_cc": int(p)}
    return out


def check_items(m: str, Z: dict, manifest: dict, n_test: int):
    """The rows must be the registered test items of the model, in order, once each, with the
    addendum-4 exclusion flags of the manifest (results/exp2/items.json)."""
    from experiments.stage_checks import expected_test_ids
    ids = np.asarray(Z["ids"]).astype(str).tolist()
    if ids != expected_test_ids(m, manifest, n_test):
        raise ValueError(f"{m}: the rows are not the registered test items in order ({len(ids)} rows, "
                         f"{len(set(ids))} distinct, {n_test} registered)")
    flags = np.isin(ids, manifest["position_dependent_excluded"])
    if not np.array_equal(flags, np.asarray(Z["position_dependent"], dtype=bool)):
        raise ValueError(f"{m}: the position-dependent flags differ from the manifest")


def recompute(root: str = os.path.join("results", "exp2"), keys=REGISTERED, plans: dict | None = None) -> dict:
    """evaluate() on the committed arrays of every registered model. For the registered models the
    rows are first checked against the committed item manifest (check_items)."""
    from experiments.exp2 import plan_for
    rec = {}
    man_path = os.path.join(root, "items.json")
    manifest = json.load(open(man_path, encoding="utf-8")) if os.path.exists(man_path) else None
    for m in keys:
        Z = dict(np.load(os.path.join(root, m, "rows_testpos.npz")))
        P = (plans or {}).get(m) or plan_for(m, False)
        if m in REGISTERED:
            if manifest is None:
                raise ValueError(f"{root}: items.json is missing, so the item set of {m} cannot be checked")
            check_items(m, Z, manifest, plan_for(m, False)["n_test"])
        rec[m] = json.loads(json.dumps(evaluate(Z, P), default=float))
    return rec


def verify(root: str = os.path.join("results", "exp2"), keys=REGISTERED, plans: dict | None = None) -> list:
    """Recompute every model from the committed per-row arrays and compare with readpos.json: the
    rule, the model list, every field evaluate() writes, and the overall rule. The launcher-added
    fields are checked against their sources: item_noise_v2 against the committed metrics_v2.json,
    calib_pos against extract_info. extract_info and launch_git_sha come from the runs and cannot
    be recomputed here. Returns the problems."""
    from experiments.exp2_rdd import close
    d = json.load(open(os.path.join(root, "readpos.json"), encoding="utf-8"))
    problems = []
    if d.get("rule") != RULE:
        problems.append(f"rule is {d.get('rule')!r}, not {RULE!r}")
    if sorted(d["models"]) != sorted(keys):
        problems.append(f"readpos.json models {sorted(d['models'])} are not the registered models {sorted(keys)}")
    try:
        rec = recompute(root, keys, plans)
    except ValueError as e:
        return problems + [str(e)]
    for m in keys:
        saved_all = d["models"].get(m, {})
        saved = {k: v for k, v in saved_all.items() if k not in ADDED_FIELDS}
        same = m in d["models"] and close(rec[m], saved)
        inv2 = item_noise_from_v2(root, m)
        same_item = close(saved_all.get("item_noise_v2"), inv2) if inv2 is not None else saved_all.get("item_noise_v2") is None
        ei = ((d.get("extract_info") or {}).get(m) or {}).get("calib_pos")
        same_cal = ei is not None and close(saved_all.get("calib_pos"), {k: ei[k] for k in CALIB_FIELDS})
        print(f"{m:22s} {'identical' if same else 'DIFFERS'}  {rec[m]['outcome']:16s} "
              f"item_noise_v2 {'ok' if same_item else 'DIFFERS'}  calib_pos {'ok' if same_cal else 'DIFFERS'}")
        if not same:
            problems.append(f"{m} differs")
        if not same_item:
            problems.append(f"{m} item_noise_v2 differs from metrics_v2.json")
        if not same_cal:
            problems.append(f"{m} calib_pos differs from extract_info (or extract_info is missing)")
    same = close(json.loads(json.dumps(overall(rec), default=float)), d.get("overall"))
    print(f"{'overall':22s} {'identical' if same else 'DIFFERS'}")
    if not same:
        problems.append("overall differs")
    print("not recomputable here (taken from the runs): " + ", ".join(NOT_RECOMPUTABLE))
    return problems


def write_from_rows(root: str = os.path.join("results", "exp2")) -> dict:
    """Regenerate readpos.json from the committed arrays with the current code. Keeps the
    launcher-added fields and the run records; stamps the code revision of this recomputation."""
    import hashlib
    import subprocess
    from experiments.exp2_rdd import close
    path = os.path.join(root, "readpos.json")
    d = json.load(open(path, encoding="utf-8"))
    rec = recompute(root)
    for m in REGISTERED:
        # the launcher-added fields, from the same sources verify() checks them against; a saved
        # copy that disagrees with its source is rejected before anything is written
        ei = ((d.get("extract_info") or {}).get(m) or {}).get("calib_pos")
        if ei is None:
            raise ValueError(f"{m}: extract_info has no calib_pos to take the calibration from")
        derived = {"item_noise_v2": item_noise_from_v2(root, m), "calib_pos": {k: ei[k] for k in CALIB_FIELDS}}
        saved = {k: d["models"][m].get(k) for k in ADDED_FIELDS}
        if not close(saved, derived):
            raise ValueError(f"{m}: the saved item_noise_v2 or calib_pos differs from its source; not regenerating")
        rec[m].update(derived)
    d["models"], d["overall"] = rec, json.loads(json.dumps(overall(rec), default=float))
    ra = {"command": "python -m experiments.exp2_pos --write-from-rows",
          "analysis_source_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()}
    try:
        ra["git_sha"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        ra["code_matches_git_sha"] = not subprocess.check_output(
            ["git", "status", "--porcelain", "--", "experiments", "mirror"], text=True).strip()
    except Exception:
        pass
    d["reanalysis"] = ra
    if "launch_git_sha" in d:
        gpu = all((v or {}).get("launch_git") for v in (d.get("extract_info") or {}).values())
        d["launch_git_sha_is"] = ("the revision of the CPU export (--readpos all), not of the GPU runs; "
                                  + ("those are in extract_info.<model>.launch_git" if gpu else "the GPU runs did not record theirs"))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
    return d


if __name__ == "__main__":
    if "--from-rows" in sys.argv:
        problems = verify()
        for p in problems:
            print("PROBLEM:", p, file=sys.stderr)
        sys.exit(1 if problems else 0)
    if "--write-from-rows" in sys.argv:
        d = write_from_rows()
        print(summary(d["models"]).encode("ascii", "replace").decode("ascii"))
        sys.exit(0)
    d = json.load(open(os.path.join("results", "exp2", "readpos.json"), encoding="utf-8"))
    print(summary(d["models"]).encode("ascii", "replace").decode("ascii"))
