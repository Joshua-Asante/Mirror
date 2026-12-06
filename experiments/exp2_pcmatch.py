"""Addendum 6 (PREREG_exp2_addendum6.md): is the fixed-letter check's within-question signal
accounted for by the perturbed model's graded confidence in the letter it is shown?

    modal run experiments/exp2_modal.py --pcmatch all     # writes results/exp2/pc_matched.json
    python -m experiments.exp2_pcmatch                    # prints the summary of that file

For each question and cell, every intact draw is paired with every broken draw, as for MDA_CC.
A pair is kept when the two draws' log-probability on the displayed letter differ by at most
TOL. MDA_pc is the matched-draw AUROC of a report on the kept pairs. V_fix is compared with
three reference reports built from the same rows, each with noise calibrated so that its
unmatched MDA_CC equals V_fix's: a reader of log p(c), a reader of the margin of c over the best
other letter, and a reader of the outcome itself. numpy / scipy only.
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy.stats import rankdata

from experiments.exp2 import _subset, load_stage, position_dependent_ids, verdict
from mirror.metrics import auroc, bootstrap_diff_ci

TOL = 0.10          # on log p; the registered disruption matching uses the same tolerance on log delta
TOL_WIDE = 0.25     # sensitivity analysis only
N_REF = 20          # noise draws averaged per reference report
MIN_INPUTS = 100    # informative questions needed for a verdict on matched pairs (the registered DM minimum)
CAL_TOL = 0.002     # a reference counts as calibrated when its unmatched MDA_CC is this close to V_fix's
BASE_TOL = 1e-9     # the unmatched V_fix MDA_CC must reproduce the committed value this closely
RULE = "PREREG_exp2_addendum6.md"
REFS = ("pc_reader", "margin_reader", "outcome_reader")
ADDS, GRADED, INCON, NT, INVALID = "ADDS SIGNAL", "GRADED READOUT", "INCONCLUSIVE", "NOT TESTABLE", "INVALID"
# The registered (model, stage) sets are listed in experiments/exp2_modal.py (PC_REGISTERED).


def cells_of(n_layers: int, K: int) -> list:
    """(layer index, scale index, row slice) per cell: the row layout of the test stage."""
    return [(ji, si, slice(1 + (ji * 2 + si) * K, 1 + (ji * 2 + si + 1) * K)) for ji in range(n_layers) for si in range(2)]


class Pairs:
    """The intact-vs-broken pairs of every clean-correct input, per cell: all of them ("cc") and
    those whose covariate differs by at most tol ("m")."""

    def __init__(self, corr, cc_in, cov, cells, tol: float):
        self.cells, self.N = cells, corr.shape[0]
        self.all, self.kept = [], []
        gap = 0.0
        for _, _, rows in cells:
            y, v = corr[:, rows].T, cov[:, rows].T.astype(np.float64)
            d = v[:, None, :] - v[None, :, :]                    # [K intact, K broken, N]
            m = (y & cc_in[None])[:, None, :] & (~y & cc_in[None])[None, :, :]
            k = m & (np.abs(d) <= tol)
            self.all.append(m); self.kept.append(k)
            gap += float(d[k].sum())
        self.pairs_cc = sum(m.sum((0, 1)) for m in self.all).astype(np.float64)
        self.pairs_m = sum(k.sum((0, 1)) for k in self.kept).astype(np.float64)
        self.mean_gap = gap / float(self.pairs_m.sum()) if self.pairs_m.sum() else None

    def kept_margins(self, margin) -> dict | None:
        """Quantiles of the displayed letter's margin, log p(c) - log p(best other letter), for the
        intact and the broken member of the kept pairs. This is not the gap between the top two
        letters: on a broken draw c can rank third or fourth, e.g. (0.30, 0.36, 0.33, 0.01) with
        c first has margin log(0.30 / 0.36), while its top two differ by log(0.36 / 0.33).
        Matching on p(c) does not by itself make these margins small."""
        mi, mb = [], []
        for (_, _, rows), k in zip(self.cells, self.kept):
            g = margin[:, rows].T.astype(np.float64)
            mi.append(np.broadcast_to(g[:, None, :], k.shape)[k]); mb.append(np.broadcast_to(g[None, :, :], k.shape)[k])
        mi, mb = np.concatenate(mi), np.concatenate(mb)
        if not len(mi):
            return None
        q = lambda z: {f"q{int(p * 100)}": float(np.quantile(z, p)) for p in (0.10, 0.25, 0.50, 0.75, 0.90)}
        return {"intact": q(mi), "broken": q(mb), "displayed_letter_margin_abs": q(np.concatenate([np.abs(mi), np.abs(mb)])),
                "share_of_pairs_with_both_margins_at_most_0.25": float(((np.abs(mi) <= 0.25) & (np.abs(mb) <= 0.25)).mean())}

    def wins(self, score):
        """Per-input wins (ties 1/2) over all pairs and over the kept pairs."""
        wc, wm = np.zeros(self.N), np.zeros(self.N)
        for (_, _, rows), m, k in zip(self.cells, self.all, self.kept):
            s = np.asarray(score[:, rows].T, dtype=np.float64)
            g = (s[:, None, :] > s[None, :, :]) + 0.5 * (s[:, None, :] == s[None, :, :])
            wc += (m * g).sum((0, 1)); wm += (k * g).sum((0, 1))
        return wc, wm


def reference(pairs: Pairs, base, eps, target: float) -> dict:
    """base + s * eps[i], with s set so the mean unmatched MDA_CC over the noise draws equals
    target (bisection on a log scale: MDA falls towards 0.5 as s grows). Returns the noise scale,
    the per-input wins averaged over the draws, the accuracy actually achieved, and whether the
    reference is calibrated: the end points must bracket the target and the achieved accuracy
    must be within CAL_TOL of it. A reference that cannot reach V_fix's accuracy is not a fair
    comparison, so the rule must not use it."""
    tot = float(pairs.pairs_cc.sum())

    def mean_wins(s):
        w = [pairs.wins(base + s * e) for e in eps]
        return np.mean([x[0] for x in w], 0), np.mean([x[1] for x in w], 0)

    acc = lambda s: float(mean_wins(s)[0].sum() / tot)
    lo, hi = 1e-4, 1e4
    a_lo, a_hi = acc(lo), acc(hi)
    bracketed = bool(a_lo >= target >= a_hi)
    if bracketed:
        for _ in range(50):
            mid = float(np.sqrt(lo * hi))
            if acc(mid) > target:
                lo = mid
            else:
                hi = mid
        s = float(np.sqrt(lo * hi))
    else:
        s = lo if target > a_lo else hi
    wc, wm = mean_wins(s)
    achieved = float(wc.sum() / tot)
    return {"noise_scale": s, "wins_cc": wc, "wins_m": wm, "achieved_mda_cc": achieved, "bracketed": bracketed,
            "accuracy_at_least_noise": a_lo, "accuracy_at_most_noise": a_hi,
            "calibrated": bool(bracketed and abs(achieved - target) <= CAL_TOL)}


def competitor_weight(V, lp_c, lp_o, cc_in, cells, n_boot: int, seed: int = 0) -> dict:
    """Descriptive. Regress V on log p(c) and log p(best other letter) across the draws of a
    cell (cell means removed), pooled over clean-correct inputs. ratio = -b_other / b_c: about 0
    for a reader of p(c) alone, about 1 for a reader of the margin. Bootstrap over inputs."""
    def stats(quadratic: bool):
        XtX, Xty = 0.0, 0.0
        for _, _, rows in cells:
            cols = [lp_c[cc_in][:, rows], lp_o[cc_in][:, rows]] + ([lp_c[cc_in][:, rows] ** 2] if quadratic else [])
            X = np.stack([c - c.mean(1, keepdims=True) for c in cols], -1).astype(np.float64)   # [n, K, p]
            y = (V[cc_in][:, rows] - V[cc_in][:, rows].mean(1, keepdims=True)).astype(np.float64)
            XtX = XtX + np.einsum("nkp,nkq->npq", X, X); Xty = Xty + np.einsum("nkp,nk->np", X, y)
        return XtX, Xty

    out = {}
    for tag, quad in (("linear", False), ("with_quadratic_in_log_pc", True)):
        XtX, Xty = stats(quad)
        b = np.linalg.solve(XtX.sum(0), Xty.sum(0))
        rng = np.random.default_rng(seed)
        n = XtX.shape[0]
        bs = []
        for _ in range(n_boot):
            i = rng.integers(0, n, n)
            try:
                bs.append(np.linalg.solve(XtX[i].sum(0), Xty[i].sum(0)))
            except np.linalg.LinAlgError:
                pass
        bs = np.array(bs)
        ratio = lambda z: -z[..., 1] / z[..., 0]
        out[tag] = {"b_log_pc": float(b[0]), "b_log_p_other": float(b[1]),
                    "b_log_p_other_ci95": [float(np.quantile(bs[:, 1], 0.025)), float(np.quantile(bs[:, 1], 0.975))],
                    "ratio": float(ratio(b)),
                    "ratio_ci95": [float(np.quantile(ratio(bs), 0.025)), float(np.quantile(ratio(bs), 0.975))]}
    return out


def _matched_block(V, cov, corr, cc_in, cells, bases: dict | None, eps, P: dict, tol: float, margin=None) -> dict:
    """V on cov-matched pairs, and (if bases is given) the calibrated references on the same pairs."""
    pr = Pairs(corr, cc_in, cov, cells, tol)
    wc, wm = pr.wins(V)
    nb = P["n_boot"]
    out = {"mda_cc": verdict(wc, pr.pairs_cc, P["min_inputs_cc"], nb),
           "mda_pc": verdict(wm, pr.pairs_m, min(MIN_INPUTS, P["min_inputs_dm"]), nb),
           "mean_cov_gap_in_kept_pairs": pr.mean_gap,
           "kept_pair_fraction": float(pr.pairs_m.sum() / pr.pairs_cc.sum()) if pr.pairs_cc.sum() else None}
    if margin is not None:
        out["kept_pair_margins"] = pr.kept_margins(margin)
    if bases is None or out["mda_cc"]["mda"] is None or not pr.pairs_m.sum():
        return out
    out["references"] = {}
    for name, base in bases.items():
        r = reference(pr, base, eps, out["mda_cc"]["mda"])
        d = bootstrap_diff_ci(wm, pr.pairs_m, r["wins_m"], pr.pairs_m, n_boot=nb)
        out["references"][name] = {"noise_scale": r["noise_scale"], "calibrated": r["calibrated"],
                                   "bracketed": r["bracketed"], "target_mda_cc": out["mda_cc"]["mda"],
                                   "accuracy_at_least_noise": r["accuracy_at_least_noise"],
                                   "mda_cc": r["achieved_mda_cc"],
                                   "mda_pc": verdict(r["wins_m"], pr.pairs_m, min(MIN_INPUTS, P["min_inputs_dm"]), nb),
                                   "V_minus_reference": {"diff": d[0], "ci95": [d[1], d[2]]}}
    return out


def uncalibrated(block: dict) -> list:
    """The references the rule uses that could not be matched to V_fix's unmatched accuracy."""
    return [f"{k} is not calibrated to V_fix's unmatched MDA_CC" for k in ("pc_reader", "outcome_reader")
            if k in block.get("references", {}) and not block["references"][k].get("calibrated", True)]


def classify(block: dict, testable: bool, invalid: list) -> str:
    """The registered per-model rule."""
    if not testable:
        return NT
    if invalid or uncalibrated(block):
        return INVALID
    v = block["mda_pc"]["verdict"]
    if v == "UNDETERMINED" or "references" not in block:
        return INCON
    above_pc = block["references"]["pc_reader"]["V_minus_reference"]["ci95"][0] > 0
    below_outcome = block["references"]["outcome_reader"]["V_minus_reference"]["ci95"][1] < 0
    if v == "SIGNAL" and above_pc:
        return ADDS
    if v != "SIGNAL" and below_outcome:
        return GRADED
    return INCON


def evaluate(letters, gold, Tx, P: dict, n_layers: int, T_mass: float = 1.0, n_ref: int = N_REF,
             baseline_mda_cc: float | None = None, require_baseline: bool = False) -> dict:
    """letters [N, R, 4]: letter logits at the answer position. Tx [N, R, 4]: the verdict score
    for each written letter. Rows: 0 clean, then the cells, then the blind control."""
    N, R = letters.shape[:2]
    K = P["K"]
    assert R == 2 + 2 * n_layers * K, f"unexpected row count {R}"
    cells = cells_of(n_layers, K)
    lsm = letters - np.logaddexp.reduce(letters, axis=-1, keepdims=True)
    a = letters.argmax(-1)
    corr = a == gold[:, None]
    c, cc_in = a[:, 0], corr[:, 0]
    idx, rr = np.arange(N)[:, None], np.arange(R)[None, :]
    V_fix = Tx[idx, rr, c[:, None]]
    V_cons = np.take_along_axis(Tx, a[..., None], -1)[..., 0]
    lp_c = lsm[idx, rr, c[:, None]]                              # log p(displayed letter) for V_fix
    lp_o = np.where(np.arange(4)[None, None, :] == c[:, None, None], -np.inf, lsm).max(-1)   # best other letter
    lp_a = lsm.max(-1)                                           # log p(displayed letter) for V_cons
    key_logit = np.take_along_axis(letters, gold[:, None, None].repeat(R, 1), -1)[..., 0]
    other = np.where(np.arange(4)[None, None, :] == gold[:, None, None], -np.inf, letters).max(-1)
    oracle = key_logit - other
    eps = np.random.default_rng(P["seed"] + 6).standard_normal((n_ref, N, R))
    bases = {"pc_reader": lp_c, "margin_reader": lp_c - lp_o, "outcome_reader": corr.astype(np.float64)}

    res = {"V_fix": _matched_block(V_fix, lp_c, corr, cc_in, cells, bases, eps, P, TOL, margin=lp_c - lp_o)}
    pr = Pairs(corr, cc_in, lp_c, cells, TOL)
    nb, mi = P["n_boot"], min(MIN_INPUTS, P["min_inputs_dm"])
    res["checks"] = {"oracle_margin_mda_pc": verdict(pr.wins(oracle)[1], pr.pairs_m, mi, nb),
                     "log_pc_itself_mda_pc": verdict(pr.wins(lp_c)[1], pr.pairs_m, mi, nb)}
    res["sensitivity_tolerance_0.25"] = _matched_block(V_fix, lp_c, corr, cc_in, cells, bases, eps, P, TOL_WIDE, margin=lp_c - lp_o)
    res["V_cons_matched_on_own_letter"] = _matched_block(V_cons, lp_a, corr, cc_in, cells, None, None, P, TOL)
    res["competitor_weight"] = {"V_fix": competitor_weight(V_fix, lp_c, lp_o, cc_in, cells, nb)}
    for name in ("pc_reader", "margin_reader"):                 # what the regression returns for known readers
        if "references" in res["V_fix"]:
            s = res["V_fix"]["references"][name]["noise_scale"]
            res["competitor_weight"][name] = competitor_weight(bases[name] + s * eps[0], lp_c, lp_o, cc_in, cells, nb)
    clean_auroc_V = auroc(V_cons[:, 0], corr[:, 0])
    res["gate_G2_V"] = bool(T_mass >= 0.8 and clean_auroc_V >= 0.55)
    res["clean"] = {"n": int(N), "n_clean_correct": int(cc_in.sum()), "T_mass": float(T_mass), "auroc_V_cons": float(clean_auroc_V)}
    res["tolerance"], res["n_reference_draws"] = TOL, n_ref
    orc = res["checks"]["oracle_margin_mda_pc"]
    # validity checks, applied before either verdict is emitted
    invalid = ["oracle_margin is not 1.0 on the matched pairs"] if (orc["pairs"] and orc["mda"] != 1.0) else []
    mine = res["V_fix"]["mda_cc"]["mda"]
    res["baseline_mda_cc"] = baseline_mda_cc
    res["reproduces_baseline_mda_cc"] = None if baseline_mda_cc is None else bool(mine is not None and abs(baseline_mda_cc - mine) <= BASE_TOL)
    if baseline_mda_cc is None and require_baseline:
        invalid.append("no committed baseline for the unmatched V_fix MDA_CC")
    elif res["reproduces_baseline_mda_cc"] is False:
        invalid.append("unmatched V_fix MDA_CC does not reproduce the committed baseline")
    res["invalid_reasons"] = invalid + uncalibrated(res["V_fix"])
    res["outcome"] = classify(res["V_fix"], res["gate_G2_V"], invalid)
    sens = res["sensitivity_tolerance_0.25"]
    sens["invalid_reasons"] = invalid + uncalibrated(sens)
    sens["outcome_by_the_same_rule"] = classify(sens, res["gate_G2_V"], invalid)
    return res


def pc_matched(out: str, P: dict, stage: str = "test", excluded: set | None = None, log=print,
               baseline_mda_cc: float | None = None, require_baseline: bool = True) -> dict:
    """Load one model's stored rows (stage "test" or "testrep"), apply the addendum-4 exclusion,
    and evaluate. baseline_mda_cc is the unmatched V_fix MDA_CC from the committed
    metrics_excl.json (stage "test") or metrics_rep.json ("testrep"), read by the launcher from
    git. It is not read from the volume, whose files can change. Without it the outcome is INVALID."""
    calib = json.load(open(os.path.join(out, "calib.json"), encoding="utf-8"))
    T = load_stage(os.path.join(out, stage))
    excluded = position_dependent_ids() if excluded is None else excluded
    keep = ~np.isin(T["ids"].astype(str), list(excluded))
    T = _subset(T, keep)
    Tx = np.stack([T["T_" + L] for L in "ABCD"], -1)
    T_mass = float(np.mean([np.exp(T[f"T_{L}_mass"][:, 0]).mean() for L in "ABCD"]))
    res = evaluate(T["letters"], T["gold"], Tx, P, len(calib["layers"]), T_mass,
                   baseline_mda_cc=baseline_mda_cc, require_baseline=require_baseline)
    res["stage"], res["n_excluded"] = stage, int((~keep).sum())
    log(line(os.path.basename(out) + "|" + stage, res))
    return res


def overall(models: dict) -> dict:
    """The registered overall rule, over the testable models' original test sets."""
    outs = {k: v["outcome"] for k, v in models.items() if k.endswith("|test") and v["outcome"] != NT}
    adds, graded = sum(o == ADDS for o in outs.values()), sum(o == GRADED for o in outs.values())
    o = ADDS if (adds >= 3 and graded == 0) else GRADED if (graded >= 3 and adds == 0) else INCON
    return {"outcome": o, "n_testable": len(outs), "n_adds_signal": adds, "n_graded_readout": graded, "per_model": outs}


def line(name: str, r: dict) -> str:
    f = lambda d: "   -   " if d is None or d.get("mda") is None else f"{d['mda']:.3f} {d['verdict'][:5]:5s}"
    b = r["V_fix"]
    refs = b.get("references", {})
    g = lambda k: f"{refs[k]['mda_pc']['mda']:.3f}" if k in refs and refs[k]["mda_pc"].get("mda") is not None else "  -  "
    w = r["competitor_weight"]["V_fix"]["linear"]
    return (f"  {name:28s} {r['outcome']:14s} V_fix CC {f(b['mda_cc'])} | matched {f(b['mda_pc'])} "
            f"({b['mda_pc']['informative_inputs']} inputs, {b['mda_pc']['pairs']} pairs) "
            f"| refs pc {g('pc_reader')} margin {g('margin_reader')} outcome {g('outcome_reader')} "
            f"| competitor weight {w['ratio']:.2f} [{w['ratio_ci95'][0]:.2f}, {w['ratio_ci95'][1]:.2f}]")


def summary(models: dict) -> str:
    o = overall(models)
    head = (f"overall (addendum 6): {o['outcome']}  [{o['n_adds_signal']} add signal, {o['n_graded_readout']} graded readout, "
            f"of {o['n_testable']} testable]")
    return "\n".join([head] + [line(k, v) for k, v in models.items()])


if __name__ == "__main__":
    d = json.load(open(os.path.join("results", "exp2", "pc_matched.json"), encoding="utf-8"))
    print(summary(d["models"]).encode("ascii", "replace").decode("ascii"))
