"""Addendum 7 (PREREG_exp2_addendum7.md): does the fixed-letter check jump where the answer flips?

    modal run experiments/exp2_modal.py --rdd all       # writes results/exp2/rdd.json and the per-row arrays
    python -m experiments.exp2_rdd                      # prints the summary of rdd.json
    python -m experiments.exp2_rdd --from-rows          # recomputes every set from the committed per-row
                                                        # arrays and checks it against rdd.json

On a clean-correct question with clean letter c, a noised draw is broken exactly when c is no
longer the top letter, i.e. when its margin m = log p(c) - log p(best other letter) falls below
0. So m is a running variable with a sharp cutoff at 0. A report that registers the flip itself
jumps at m = 0; a report that is a smooth function of the answer distribution (p(c), the margin,
or any smooth mix) does not. The estimate is a local-polynomial regression discontinuity with
question x cell fixed effects (the within-question comparison of MDA_CC), a triangular kernel,
and a bootstrap over questions. numpy only.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np

from mirror.metrics import auroc

RULE = "PREREG_exp2_addendum7.md"
H = 1.0                      # primary bandwidth on m (natural log units)
DEGREE = 1                   # primary: local linear on each side
SENS = ((0.5, 1), (2.0, 1), (1.0, 2), (2.0, 2))    # (bandwidth, degree): sensitivity only
PLACEBO = (-1.0, 1.0)        # placebo cutoffs, each using only the draws on its own side of 0
RHO_STEP = 0.25              # STEP: rho >= this and rho's 95% interval above 0
RHO_EQ = 0.25                # SMOOTH: rho's 90% interval inside [-RHO_EQ, RHO_EQ]
MIN_INPUTS = 100             # questions with intact and broken draws in one cell inside the window
BINS = np.round(np.arange(-1.5, 1.5001, 0.1), 10)   # bin edges for the descriptive figure
STEP, SMOOTH, INDET, UND, NT, INVALID = "STEP", "SMOOTH", "INDETERMINATE", "UNDETERMINED", "NOT TESTABLE", "INVALID"
MIXED = "MIXED"
# The registered (model, stage) sets: the addendum-6 ones (experiments/exp2_modal.py, PC_REGISTERED).
REGISTERED = ("qwen1.5b-base|test", "qwen1.5b-instruct|test", "qwen7b-base|test", "qwen7b-instruct|test",
              "olmo2-7b-base|test", "olmo2-7b-instruct|test", "olmo2-7b-base|testrep", "olmo2-7b-instruct|testrep")
N_BOOT_SHARED = 2000         # the shared-question sensitivity bootstrap (amendment of 2026-12-06)
ROW_KEYS = ("letters", "T_A", "T_B", "T_C", "T_D", "T_A_mass", "T_B_mass", "T_C_mass", "T_D_mass", "IK", "IK_mass")


def cells_of(n_layers: int, K: int) -> list:
    """Row slice of each (layer, scale) cell: row 0 is clean, the last row is the blind control."""
    return [slice(1 + c * K, 1 + (c + 1) * K) for c in range(2 * n_layers)]


def running_variable(letters, gold):
    """log-softmax letters, argmax, correctness, the clean letter c, clean-correct mask, and
    m = log p(c) - log p(best other letter) for every row."""
    N, R = letters.shape[:2]
    letters = np.asarray(letters, dtype=np.float64)
    a = letters.argmax(-1)
    corr = a == gold[:, None]
    c = a[:, 0]
    idx, rr = np.arange(N)[:, None], np.arange(R)[None, :]
    lc = letters[idx, rr, c[:, None]]
    lo = np.where(np.arange(4)[None, None, :] == c[:, None, None], -np.inf, letters).max(-1)
    lsm = letters - np.logaddexp.reduce(letters, axis=-1, keepdims=True)
    return {"a": a, "corr": corr, "c": c, "cc_in": corr[:, 0], "m": lc - lo, "lp_c": lsm[idx, rr, c[:, None]]}


class Design:
    """Per-question sufficient statistics for the fixed-effects regressions, so the bootstrap over
    questions only resamples sums. Rows used: the cell rows of clean-correct questions."""

    def __init__(self, m, D, cc_in, cells):
        self.cells = cells
        self.q = np.flatnonzero(cc_in)                     # the clean-correct questions
        self.m = np.stack([m[self.q][:, s] for s in cells], 1).astype(np.float64)       # [n, cells, K]
        self.D = np.stack([D[self.q][:, s] for s in cells], 1).astype(np.float64)

    def _stats(self, Y, X, w):
        """Weighted within-group (question x cell) transformation, then per-question X'WX, X'Wy."""
        sw = w.sum(-1, keepdims=True)
        ok = sw > 0
        mean = lambda z: np.where(ok, (w * z).sum(-1, keepdims=True) / np.where(ok, sw, 1), 0.0)
        Xt = np.stack([x - mean(x) for x in X], -1)                    # [n, cells, K, p]
        yt = Y - mean(Y)
        XtX = np.einsum("nckp,nck,nckq->npq", Xt, w, Xt)
        Xty = np.einsum("nckp,nck,nck->np", Xt, w, yt)
        return XtX, Xty

    def jump_stats(self, Y, h: float, degree: int, cutoff: float = 0.0, side: int = 0):
        """Local polynomial with a jump at the cutoff. side = -1 / +1 keeps only draws with m < 0 /
        m >= 0 (placebo cutoffs); D is then 1[m >= cutoff]. Returns per-question stats and the
        number of informative questions (some cell with draws on both sides inside the window)."""
        x = self.m - cutoff
        D = self.D if side == 0 else (x >= 0).astype(np.float64)
        w = np.clip(1.0 - np.abs(x) / h, 0.0, None)
        if side:
            w = w * ((self.m < 0) if side < 0 else (self.m >= 0))
        X = [D] + [p for k in range(1, degree + 1) for p in (x ** k, D * x ** k)]
        inside = w > 0
        both = ((inside & (D > 0)).any(-1) & (inside & (D == 0)).any(-1)).any(-1)
        return self._stats(Y, X, w) + (int(both.sum()),)

    def gap_stats(self, Y):
        """Within question x cell difference intact - broken, over all draws (no window): the
        regression of Y on D alone with the same fixed effects."""
        return self._stats(Y, [self.D], np.ones_like(self.m))

    def Y(self, score):
        return np.stack([np.asarray(score, dtype=np.float64)[self.q][:, s] for s in self.cells], 1)


def _solve(XtX, Xty):
    try:
        return float(np.linalg.solve(XtX, Xty)[0])
    except np.linalg.LinAlgError:
        return float("nan")


def estimate(des: Design, score, n_boot: int, h: float = H, degree: int = DEGREE, cutoff: float = 0.0,
             side: int = 0, seed: int = 0, keep_boot: bool = False) -> dict:
    """tau = the jump at the cutoff (intact side minus broken side); gap = the all-draw
    within-cell difference intact - broken; rho = tau / gap. Percentile intervals from a
    bootstrap over clean-correct questions, the same resampled questions for tau and gap."""
    Y = des.Y(score)
    A, b, n_inf = des.jump_stats(Y, h, degree, cutoff, side)
    G, g = des.gap_stats(Y)
    tau, gap = _solve(A.sum(0), b.sum(0)), _solve(G.sum(0), g.sum(0))
    out = {"tau": tau, "gap": gap, "rho": tau / gap if gap else float("nan"), "informative_inputs": n_inf,
           "n_draws_in_window": int(((np.abs(des.m - cutoff) < h)
                                     & (True if side == 0 else ((des.m < 0) if side < 0 else (des.m >= 0)))).sum()),
           "bandwidth": h, "degree": degree, "cutoff": cutoff}
    if n_inf < MIN_INPUTS or n_boot == 0:
        out["verdict"] = UND
        return out
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    ts, rs, gaps = [], [], []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        t, gg = _solve(A[i].sum(0), b[i].sum(0)), _solve(G[i].sum(0), g[i].sum(0))
        ts.append(t); rs.append(t / gg if gg else np.nan); gaps.append(gg)
    ts, rs = np.array(ts), np.array(rs)
    q = lambda z, a: [float(np.nanquantile(z, a / 2)), float(np.nanquantile(z, 1 - a / 2))]
    out.update({"tau_ci95": q(ts, 0.05), "rho_ci95": q(rs, 0.05), "rho_ci90": q(rs, 0.10),
                "gap_ci95": q(np.array(gaps), 0.05)})
    if keep_boot:                                       # the pooled overall estimate needs the draws
        out["rho_boot"] = rs.tolist()
    out["verdict"] = classify_jump(out)
    return out


def classify_jump(e: dict) -> str:
    """The registered per-estimate rule."""
    if e.get("verdict") == UND or "rho_ci95" not in e:
        return UND
    if "gap_ci95" in e and not e["gap_ci95"][0] > 0:      # no intact-vs-broken gap to take a share of
        return UND
    if e["rho_ci95"][0] > 0 and e["rho"] >= RHO_STEP:
        return STEP
    if -RHO_EQ <= e["rho_ci90"][0] and e["rho_ci90"][1] <= RHO_EQ:
        return SMOOTH
    return INDET


def binned(des: Design, score) -> dict:
    """Descriptive: the score minus its question x cell mean (all draws), averaged in bins of m."""
    Y = des.Y(score)
    r = (Y - Y.mean(-1, keepdims=True)).ravel()
    m = des.m.ravel()
    k = np.digitize(m, BINS) - 1
    out = {"edges": BINS.tolist(), "mean": [], "se": [], "n": []}
    for j in range(len(BINS) - 1):
        z = r[k == j]
        out["n"].append(int(len(z)))
        out["mean"].append(float(z.mean()) if len(z) else None)
        out["se"].append(float(z.std(ddof=1) / np.sqrt(len(z))) if len(z) > 1 else None)
    return out


def set_seed(key: str) -> int:
    """The bootstrap seed of one "model|stage" set: distinct streams per set, so the per-model
    bootstraps are independent as the pooled rule assumes (amendment of 2026-12-06)."""
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def evaluate(letters, gold, Tx, IK, P: dict, n_layers: int, T_mass: float = 1.0, seed: int = 0) -> dict:
    """letters [N, R, 4], Tx [N, R, 4] (verdict log-odds for each written letter), IK [N, R] or
    None (addendum 8's rows have no IK)."""
    N, R = letters.shape[:2]
    K, nb = P["K"], P["n_boot"]
    assert R == 2 + 2 * n_layers * K, f"unexpected row count {R}"
    cells = cells_of(n_layers, K)
    rv = running_variable(letters, gold)
    idx, rr = np.arange(N)[:, None], np.arange(R)[None, :]
    V_fix = np.asarray(Tx, dtype=np.float64)[idx, rr, rv["c"][:, None]]
    V_cons = np.take_along_axis(np.asarray(Tx, dtype=np.float64), rv["a"][..., None], -1)[..., 0]
    des = Design(rv["m"], rv["corr"], rv["cc_in"], cells)
    agree = float(((des.m > 0) == (des.D > 0)).mean()) if des.m.size else None

    res = {"V_fix": estimate(des, V_fix, nb, keep_boot=True, seed=seed)}
    res["sensitivity"] = {f"h{h}_p{p}": estimate(des, V_fix, nb, h, p, seed=seed) for h, p in SENS}
    res["placebo"] = {f"cutoff{c:+.1f}": estimate(des, V_fix, nb, H, DEGREE, c, side=int(np.sign(c)), seed=seed)
                      for c in PLACEBO}
    # a smooth but nonlinear function of the state, estimated the same way: the bias benchmark
    res["log_pc_benchmark"] = estimate(des, rv["lp_c"], nb, seed=seed)
    # mechanical checks of the estimator on the model's own rows
    t_out = estimate(des, rv["corr"].astype(np.float64), 0)
    t_m = estimate(des, rv["m"], 0)
    res["checks"] = {"outcome_reader_rho": t_out["rho"], "margin_reader_tau": t_m["tau"],
                     "cutoff_agrees_with_argmax": agree}
    res["descriptive"] = {"V_cons": estimate(des, V_cons, nb, seed=seed)}
    res["bins"] = {"V_fix": binned(des, V_fix), "V_cons": binned(des, V_cons), "log_pc": binned(des, rv["lp_c"])}
    if IK is not None:
        res["descriptive"]["IK"] = estimate(des, IK, nb, seed=seed)
        res["bins"]["IK"] = binned(des, IK)
    clean_auroc_V = auroc(V_cons[:, 0], rv["corr"][:, 0])
    res["gate_G2_V"] = bool(T_mass >= 0.8 and clean_auroc_V >= 0.55)
    res["clean"] = {"n": int(N), "n_clean_correct": int(rv["cc_in"].sum()), "T_mass": float(T_mass),
                    "auroc_V_cons": float(clean_auroc_V)}
    res["invalid_reasons"] = invalid_reasons(res)
    res["outcome"] = outcome(res)
    return res


def invalid_reasons(res: dict) -> list:
    c, out = res["checks"], []
    if not (abs(c["outcome_reader_rho"] - 1.0) <= 1e-9):
        out.append("the outcome reader does not give rho = 1")
    if not (abs(c["margin_reader_tau"]) <= 1e-9):
        out.append("the margin reader does not give tau = 0")
    if c["cutoff_agrees_with_argmax"] is not None and c["cutoff_agrees_with_argmax"] < 0.999:
        out.append("m >= 0 disagrees with the argmax on more than 0.1% of draws")
    if res["log_pc_benchmark"]["verdict"] == STEP:
        out.append("log p(c), a smooth function of the state, is classed STEP: the estimator is biased here")
    return out


def outcome(res: dict) -> str:
    """The registered per-model outcome: the primary verdict, downgraded to INDETERMINATE when a
    placebo cutoff is classed STEP by the same rule."""
    if not res["gate_G2_V"]:
        return NT
    if res["invalid_reasons"]:
        return INVALID
    v = res["V_fix"]["verdict"]
    if v in (STEP, SMOOTH) and any(p["verdict"] == STEP for p in res["placebo"].values()):
        return INDET
    return v


def overall(models: dict) -> dict:
    """The registered overall rule, over the testable models' original test sets. The pooled rho
    is the unweighted mean of the per-model rho; its bootstrap draws are the means of the
    per-model draws (independent bootstraps over each model's questions). It is classed by the
    per-estimate rule. MIXED if one model is STEP and another SMOOTH."""
    sets = {k: v for k, v in models.items() if k.endswith("|test") and v["outcome"] not in (NT, INVALID)}
    outs = {k: v["outcome"] for k, v in models.items() if k.endswith("|test")}
    usable = {k: v for k, v in sets.items() if "rho_boot" in v["V_fix"]}
    res = {"per_model": outs, "n_testable": len(sets), "n_pooled": len(usable),
           "n_step": sum(o == STEP for o in outs.values()), "n_smooth": sum(o == SMOOTH for o in outs.values())}
    if len(usable) < 3:
        res.update({"outcome": UND, "pooled": None})
        return res
    rho = float(np.mean([v["V_fix"]["rho"] for v in usable.values()]))
    B = min(len(v["V_fix"]["rho_boot"]) for v in usable.values())
    draws = np.mean([np.asarray(v["V_fix"]["rho_boot"][:B], dtype=np.float64) for v in usable.values()], 0)
    q = lambda a: [float(np.nanquantile(draws, a / 2)), float(np.nanquantile(draws, 1 - a / 2))]
    pooled = {"rho": rho, "rho_ci95": q(0.05), "rho_ci90": q(0.10), "sets": sorted(usable)}
    pooled["verdict"] = classify_jump(pooled)
    res["pooled"] = pooled
    res["outcome"] = MIXED if (res["n_step"] and res["n_smooth"]) else pooled["verdict"]
    return res


# ---- per-row arrays ------------------------------------------------------------------------------

def rows_from_stage(T: dict, excluded: set, n_layers: int, K: int) -> dict:
    """The compact per-row arrays committed to git: float32 scores, ids, gold, and the addendum-4
    position-dependence flag (so the git-side analysis needs no MMLU download)."""
    out = {k: np.asarray(T[k], dtype=np.float32) for k in ROW_KEYS}
    out["ids"] = T["ids"].astype(str)
    out["gold"] = np.asarray(T["gold"], dtype=np.int64)
    out["position_dependent"] = np.isin(out["ids"], list(excluded))
    out["n_layers"], out["K"] = np.int64(n_layers), np.int64(K)
    return out


def _prepare(Z: dict):
    """Apply the addendum-4 exclusion to per-row arrays."""
    keep = ~np.asarray(Z["position_dependent"], dtype=bool)
    Tx = np.stack([np.asarray(Z["T_" + L])[keep] for L in "ABCD"], -1)
    T_mass = float(np.mean([np.exp(np.asarray(Z[f"T_{L}_mass"])[keep][:, 0]).mean() for L in "ABCD"]))
    return keep, np.asarray(Z["letters"])[keep], np.asarray(Z["gold"])[keep], Tx, T_mass


def evaluate_rows(Z: dict, P: dict, seed: int = 0) -> dict:
    """Apply the addendum-4 exclusion and evaluate from per-row arrays."""
    keep, letters, gold, Tx, T_mass = _prepare(Z)
    res = evaluate(letters, gold, Tx, np.asarray(Z["IK"])[keep], dict(P, K=int(Z["K"])), int(Z["n_layers"]), T_mass, seed)
    res["n_excluded"] = int((~keep).sum())
    return res


def shared_question_sensitivity(rows: dict, keys, n_boot: int = N_BOOT_SHARED, seed: int = 0) -> dict:
    """Sensitivity for the pooled rho (amendment of 2026-12-06): the testable original sets share
    questions (the four 7B sets have the same ids, a subset of the 1.5B sets'), so resample
    question ids from their union and use each sampled id, with its multiplicity, in every set
    that contains it. rows: {"model|stage": per-row arrays}."""
    stats = {}
    for k in keys:
        keep, letters, gold, Tx, _ = _prepare(rows[k])
        rv = running_variable(letters, gold)
        N, R = letters.shape[:2]
        V_fix = np.asarray(Tx, dtype=np.float64)[np.arange(N)[:, None], np.arange(R)[None, :], rv["c"][:, None]]
        des = Design(rv["m"], rv["corr"], rv["cc_in"], cells_of(int(rows[k]["n_layers"]), int(rows[k]["K"])))
        Y = des.Y(V_fix)
        A, b, _ = des.jump_stats(Y, H, DEGREE)
        G, g = des.gap_stats(Y)
        stats[k] = (np.asarray(rows[k]["ids"]).astype(str)[keep][des.q], A, b, G, g)
    union = np.array(sorted(set().union(*[set(v[0]) for v in stats.values()])))
    pos = {k: {q: i for i, q in enumerate(v[0])} for k, v in stats.items()}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        count = np.bincount(rng.integers(0, len(union), len(union)), minlength=len(union))
        rhos = []
        for k, (ids, A, b, G, g) in stats.items():
            w = np.zeros(len(ids))
            for qi in np.flatnonzero(count):
                i = pos[k].get(union[qi])
                if i is not None:
                    w[i] = count[qi]
            t = _solve(np.einsum("n,npq->pq", w, A), np.einsum("n,np->p", w, b))
            gg = _solve(np.einsum("n,npq->pq", w, G), np.einsum("n,np->p", w, g))
            rhos.append(t / gg if gg else np.nan)
        draws.append(np.mean(rhos))
    draws = np.array(draws)
    q = lambda a: [float(np.nanquantile(draws, a / 2)), float(np.nanquantile(draws, 1 - a / 2))]
    out = {"sets": sorted(keys), "n_questions_union": int(len(union)), "n_boot": n_boot,
           "rho_ci95": q(0.05), "rho_ci90": q(0.10)}
    out["verdict_by_the_same_rule"] = classify_jump(dict(out, rho=float(np.mean(
        [_solve(A.sum(0), b.sum(0)) / _solve(G.sum(0), g.sum(0)) for _, A, b, G, g in stats.values()]))))
    return out


def assemble(models: dict, rows: dict, n_boot_shared: int = N_BOOT_SHARED) -> dict:
    """The rdd.json content: per-set results, the registered overall rule, and the
    shared-question sensitivity over the sets the overall rule pooled."""
    o = overall(models)
    res = {"rule": RULE, "models": models, "overall": o}
    if o.get("pooled"):
        res["shared_question_sensitivity"] = shared_question_sensitivity(rows, o["pooled"]["sets"], n_boot_shared)
    return res


def load_rows(key: str, root: str = os.path.join("results", "exp2")) -> dict:
    m, s = key.split("|")
    return dict(np.load(os.path.join(root, m, f"rows_{s}.npz")))


def recompute(root: str = os.path.join("results", "exp2"), keys=REGISTERED, plan: dict | None = None,
              n_boot_shared: int = N_BOOT_SHARED) -> dict:
    """Every registered set from the committed per-row arrays, with the registered seeds.
    plan / n_boot_shared: overrides for tests only."""
    from experiments.exp2 import plan_for
    rows = {k: load_rows(k, root) for k in keys}
    models = {k: evaluate_rows(rows[k], plan or plan_for(k.split("|")[0], False), set_seed(k)) for k in keys}
    return json.loads(json.dumps(assemble(models, rows, n_boot_shared), default=float))


# ---- reporting -----------------------------------------------------------------------------------

def line(name: str, r: dict) -> str:
    e = r["V_fix"]
    ci = lambda k: f"[{e[k][0]:+.2f}, {e[k][1]:+.2f}]" if k in e else "   (none)   "
    pl = " ".join(f"{p['verdict'][:5]}" for p in r["placebo"].values())
    return (f"  {name:28s} {r['outcome']:14s} tau {e['tau']:+.3f} {ci('tau_ci95')}  gap {e['gap']:+.3f}  "
            f"rho {e['rho']:+.2f} {ci('rho_ci90')} (90%)  {e['informative_inputs']} inputs | placebo {pl} "
            f"| log p(c) rho {r['log_pc_benchmark']['rho']:+.2f}")


def summary(models: dict) -> str:
    o = overall(models)
    pl = o.get("pooled") or {}
    pr = f"pooled rho {pl['rho']:+.2f} [{pl['rho_ci90'][0]:+.2f}, {pl['rho_ci90'][1]:+.2f}] (90%)" if pl else "no pooled estimate"
    head = (f"overall (addendum 7): {o['outcome']}  {pr}  [{o['n_step']} step, {o['n_smooth']} smooth, "
            f"of {o['n_testable']} testable]")
    return "\n".join([head] + [line(k, v) for k, v in models.items()])


def close(a, b, tol: float = 1e-9) -> bool:
    """Equal up to floating-point differences between machines: strings and verdicts exactly,
    numbers within tol (relative), nested containers element by element."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k], tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        if a is None or b is None:
            return a is b
        if not (np.isfinite(a) and np.isfinite(b)):     # inf or nan: only an exact match passes
            return bool((np.isnan(a) and np.isnan(b)) or a == b)
        return abs(a - b) <= tol * max(1.0, abs(a), abs(b))
    return a == b


def verify(root: str = os.path.join("results", "exp2"), keys=REGISTERED, plan: dict | None = None,
           n_boot_shared: int = N_BOOT_SHARED) -> list:
    """Recompute everything from the committed per-row arrays and compare it with rdd.json: the
    set list, every per-set field, the overall rule and the sensitivity. Returns the problems."""
    d = json.load(open(os.path.join(root, "rdd.json"), encoding="utf-8"))
    problems = []
    if sorted(d["models"]) != sorted(keys):
        problems.append(f"rdd.json sets {sorted(d['models'])} are not the registered sets {sorted(keys)}")
    r = recompute(root, keys, plan, n_boot_shared)
    for k in keys:
        same = k in d["models"] and close(r["models"][k], d["models"][k])
        print(f"{k:30s} {'identical' if same else 'DIFFERS'}  {r['models'][k]['outcome']}")
        if not same:
            problems.append(f"{k} differs")
    for part in ("overall", "shared_question_sensitivity"):
        same = close(r.get(part), d.get(part))
        print(f"{part:30s} {'identical' if same else 'DIFFERS'}")
        if not same:
            problems.append(f"{part} differs")
    return problems


if __name__ == "__main__":
    if "--from-rows" in sys.argv:
        problems = verify()
        for p in problems:
            print("PROBLEM:", p, file=sys.stderr)
        sys.exit(1 if problems else 0)
    if "--write-from-rows" in sys.argv:          # regenerate rdd.json from the committed arrays
        import hashlib
        import subprocess
        res = recompute()
        res["source"] = "recomputed from the committed per-row arrays (python -m experiments.exp2_rdd --write-from-rows)"
        res["analysis_source_sha256"] = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
        try:
            res["launch_git_sha"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
            dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "experiments", "mirror"],
                                            text=True).strip()
            res["code_matches_launch_git_sha"] = not dirty   # False: run from a modified working tree
        except Exception:
            pass
        with open(os.path.join("results", "exp2", "rdd.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        print(summary(res["models"]).encode("ascii", "replace").decode("ascii"))
        sys.exit(0)
    d = json.load(open(os.path.join("results", "exp2", "rdd.json"), encoding="utf-8"))
    print(summary(d["models"]).encode("ascii", "replace").decode("ascii"))
