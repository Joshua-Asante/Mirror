"""Guards for the addendum-6 matched test (experiments/exp2_pcmatch.py), on synthetic data only."""
import numpy as np

from experiments.exp2 import PLAN, pair_counts
from experiments.exp2_pcmatch import ADDS, GRADED, INCON, INVALID, NT, Pairs, cells_of, classify, evaluate, overall

P = dict(PLAN, n_boot=300)
N_LAYERS, K = 3, P["K"]
R = 2 + 2 * N_LAYERS * K


def synthetic(seed: int, n: int = 900):
    """Letter logits with many near-ties: a clean row, noisy cell rows, and a blind row equal to
    the clean row."""
    rng = np.random.default_rng(seed)
    gold = rng.integers(0, 4, n)
    base = rng.standard_normal((n, 4)) * 0.6
    base[np.arange(n), gold] += 1.0
    letters = base[:, None, :] + rng.standard_normal((n, R, 4)) * 0.9
    letters[:, 0] = base
    letters[:, R - 1] = base
    return rng, gold, letters


def test_pairs_keep_only_draws_inside_the_tolerance():
    rng, gold, letters = synthetic(0, 200)
    lsm = letters - np.logaddexp.reduce(letters, axis=-1, keepdims=True)
    a = letters.argmax(-1)
    corr = a == gold[:, None]
    cc_in = corr[:, 0]
    cov = lsm[np.arange(200)[:, None], np.arange(R)[None, :], a[:, :1]]
    score = rng.standard_normal((200, R))
    cells = cells_of(N_LAYERS, K)
    pr = Pairs(corr, cc_in, cov, cells, 0.10)
    wc, wm = pr.wins(score)
    w = p = 0.0                                                  # the unmatched counts are the plain MDA_CC counts
    for _, _, rows in cells:
        ww, pp, _ = pair_counts(score[:, rows].T, corr[:, rows].T & cc_in[None], ~corr[:, rows].T & cc_in[None])
        w += ww.sum(); p += pp.sum()
    assert wc.sum() == w and pr.pairs_cc.sum() == p
    assert 0 < pr.pairs_m.sum() < p
    assert (pr.pairs_m <= pr.pairs_cc).all() and (pr.pairs_m[~cc_in] == 0).all() and (wm <= pr.pairs_m).all()
    assert abs(pr.mean_gap) <= 0.10
    assert Pairs(corr, cc_in, cov, cells, -1.0).pairs_m.sum() == 0
    assert Pairs(corr, cc_in, cov, cells, np.inf).pairs_m.sum() == p


def test_three_known_readers_are_told_apart():
    rng, gold, letters = synthetic(1)
    lsm = letters - np.logaddexp.reduce(letters, axis=-1, keepdims=True)
    a = letters.argmax(-1)
    top_other = np.stack([np.where(np.arange(4) == L, -np.inf, letters).max(-1) for L in range(4)], -1)
    e = np.random.default_rng(9).standard_normal(lsm.shape)
    readers = {"pc": 2.0 * lsm + 6.0 * e,                          # the written letter's log-probability
               "margin": (letters - top_other) + 4.0 * e,          # its margin over the best other letter
               "outcome": (np.arange(4)[None, None, :] == a[..., None]) * 1.0 + 3.0 * e}   # is it the current top letter
    res = {k: evaluate(letters, gold, Tx, P, N_LAYERS, n_ref=6) for k, Tx in readers.items()}
    for k, r in res.items():
        b = r["V_fix"]
        assert b["mda_cc"]["verdict"] == "SIGNAL" and 0.55 < b["mda_cc"]["mda"] < 0.70      # all three track the break
        assert b["mda_pc"]["informative_inputs"] >= 100
        ref = b["references"]
        for name in ("pc_reader", "margin_reader", "outcome_reader"):                        # calibrated to V's accuracy
            assert abs(ref[name]["mda_cc"] - b["mda_cc"]["mda"]) < 0.004
        assert ref["pc_reader"]["mda_pc"]["mda"] < 0.52 < ref["outcome_reader"]["mda_pc"]["mda"]
        assert r["checks"]["oracle_margin_mda_pc"]["mda"] == 1.0 and r["invalid_reasons"] == []
    out = {k: classify(r["V_fix"], True, []) for k, r in res.items()}
    assert out["pc"] == GRADED and out["outcome"] == ADDS and out["margin"] in (GRADED, ADDS, INCON)
    w = {k: r["competitor_weight"]["V_fix"]["linear"] for k, r in res.items()}
    assert abs(w["pc"]["ratio"]) < 0.2 and w["pc"]["ratio_ci95"][0] < 0 < w["pc"]["ratio_ci95"][1]
    assert 0.6 < w["margin"]["ratio"] < 1.5 and w["margin"]["ratio_ci95"][0] > 0.3
    cw = res["pc"]["competitor_weight"]                             # the regression recovers the built-in references
    assert abs(cw["pc_reader"]["linear"]["ratio"]) < 0.2 and 0.6 < cw["margin_reader"]["linear"]["ratio"] < 1.5


def test_gate_and_rules():
    rng, gold, letters = synthetic(2, 300)
    r = evaluate(letters, gold, rng.standard_normal(letters.shape), P, N_LAYERS, T_mass=0.5, n_ref=2)
    assert r["outcome"] == NT
    blk = lambda v, pc_lo, out_hi: {"mda_pc": {"verdict": v}, "references": {
        "pc_reader": {"V_minus_reference": {"ci95": [pc_lo, 1.0]}}, "outcome_reader": {"V_minus_reference": {"ci95": [-1.0, out_hi]}}}}
    assert classify(blk("SIGNAL", 0.01, 0.02), True, []) == ADDS
    assert classify(blk("SIGNAL", -0.01, -0.02), True, []) == INCON         # SIGNAL, but not above the p(c) reader
    assert classify(blk("INDETERMINATE", -0.01, -0.02), True, []) == GRADED
    assert classify(blk("BLIND", -0.01, 0.02), True, []) == INCON           # not shown to be below the outcome reader
    assert classify(blk("UNDETERMINED", 0.01, -0.02), True, []) == INCON
    assert classify(blk("SIGNAL", 0.01, 0.02), False, []) == NT
    assert classify(blk("SIGNAL", 0.01, 0.02), True, ["x"]) == INVALID
    mk = lambda o: {"outcome": o}
    m = {"a|test": mk(ADDS), "b|test": mk(ADDS), "c|test": mk(ADDS), "d|test": mk(INCON), "e|test": mk(NT), "f|testrep": mk(GRADED)}
    assert overall(m)["outcome"] == ADDS and overall(m)["n_testable"] == 4
    m["d|test"] = mk(GRADED)
    assert overall(m)["outcome"] == INCON
    m = {"a|test": mk(GRADED), "b|test": mk(GRADED), "c|test": mk(GRADED), "d|test": mk(INVALID), "e|test": mk(INCON)}
    assert overall(m)["outcome"] == GRADED
    m["e|test"] = mk(ADDS)
    assert overall(m)["outcome"] == INCON
