"""Guards for the addendum-6 matched test (experiments/exp2_pcmatch.py), on synthetic data only."""
import numpy as np

from experiments.exp2 import PLAN, pair_counts
from experiments.exp2_pcmatch import ADDS, CAL_TOL, GRADED, INCON, INVALID, NT, Pairs, cells_of, classify, evaluate, overall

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


def _top_other(letters):
    return np.stack([np.where(np.arange(4) == L, -np.inf, letters).max(-1) for L in range(4)], -1)


def test_equal_probability_on_the_displayed_letter_is_not_a_near_tie():
    """Review finding: (0.40, 0.20, 0.20, 0.20) is intact and (0.40, 0.58, 0.01, 0.01) is broken.
    They match exactly on p(c), and neither has the displayed letter close to its competitor."""
    n_layers, R1 = 1, 2 + 2 * K
    p = np.tile(np.array([0.7, 0.1, 0.1, 0.1]), (1, R1, 1))
    p[0, 1] = [0.40, 0.20, 0.20, 0.20]
    p[0, 2] = [0.40, 0.58, 0.01, 0.01]
    letters, gold = np.log(p), np.array([0])
    lsm = letters - np.logaddexp.reduce(letters, axis=-1, keepdims=True)
    corr = letters.argmax(-1) == gold[:, None]
    assert corr[0, 1] and not corr[0, 2] and corr[0].sum() == R1 - 1
    lp_c = lsm[..., 0]
    margin = lp_c - lsm[..., 1:].max(-1)
    pr = Pairs(corr, corr[:, 0], lp_c, cells_of(n_layers, K), 0.10)
    assert pr.pairs_cc.sum() == K - 1 and pr.pairs_m.sum() == 1      # only the equal-p(c) pair is kept
    m = pr.kept_margins(margin)
    assert abs(m["intact"]["q50"] - np.log(0.40 / 0.20)) < 1e-9 and abs(m["broken"]["q50"] - np.log(0.40 / 0.58)) < 1e-9
    assert m["share_of_pairs_with_both_margins_at_most_0.25"] == 0.0
    # the reported quantity is the displayed letter's margin, not the gap between the top two letters
    p2 = np.tile(np.array([0.7, 0.1, 0.1, 0.1]), (1, R1, 1))
    p2[0, 1] = [0.30, 0.25, 0.25, 0.20]                            # intact, c leads
    p2[0, 2] = [0.30, 0.36, 0.33, 0.01]                            # broken, c ranks third
    l2 = np.log(p2)
    lsm2 = l2 - np.logaddexp.reduce(l2, axis=-1, keepdims=True)
    corr2 = l2.argmax(-1) == gold[:, None]
    pr2 = Pairs(corr2, corr2[:, 0], lsm2[..., 0], cells_of(n_layers, K), 0.10)
    m2 = pr2.kept_margins(lsm2[..., 0] - lsm2[..., 1:].max(-1))
    assert pr2.pairs_m.sum() == 1 and abs(m2["broken"]["q50"] - np.log(0.30 / 0.36)) < 1e-9
    assert "displayed_letter_margin_abs" in m2 and "top_two_gap_abs" not in m2


def test_reference_that_cannot_reach_the_target_invalidates_the_verdict():
    rng, gold, letters = synthetic(3, 400)
    r = evaluate(letters, gold, letters - _top_other(letters), P, N_LAYERS, n_ref=3)   # a noiseless margin reader
    assert r["V_fix"]["mda_cc"]["mda"] == 1.0
    ref = r["V_fix"]["references"]
    assert not ref["pc_reader"]["bracketed"] and not ref["pc_reader"]["calibrated"]     # log p(c) alone cannot reach 1.0
    assert ref["pc_reader"]["mda_cc"] < 1.0 - CAL_TOL
    assert ref["outcome_reader"]["calibrated"]
    assert classify(r["V_fix"], True, []) == INVALID
    assert any("pc_reader" in x for x in r["invalid_reasons"])


def test_baseline_check_applies_to_both_verdicts():
    rng, gold, letters = synthetic(4, 400)
    Tx = (letters - _top_other(letters)) + rng.standard_normal(letters.shape) * 1.0
    kw = dict(n_ref=3)
    free = evaluate(letters, gold, Tx, P, N_LAYERS, **kw)
    assert free["gate_G2_V"] and free["outcome"] in (ADDS, GRADED, INCON) and free["reproduces_baseline_mda_cc"] is None
    base = free["V_fix"]["mda_cc"]["mda"]
    good = evaluate(letters, gold, Tx, P, N_LAYERS, baseline_mda_cc=base, require_baseline=True, **kw)
    assert good["reproduces_baseline_mda_cc"] is True and good["outcome"] == free["outcome"]
    assert good["sensitivity_tolerance_0.25"]["outcome_by_the_same_rule"] == free["sensitivity_tolerance_0.25"]["outcome_by_the_same_rule"]
    for bad in (evaluate(letters, gold, Tx, P, N_LAYERS, baseline_mda_cc=base + 1e-6, require_baseline=True, **kw),
                evaluate(letters, gold, Tx, P, N_LAYERS, baseline_mda_cc=None, require_baseline=True, **kw)):
        assert bad["outcome"] == INVALID and bad["sensitivity_tolerance_0.25"]["outcome_by_the_same_rule"] == INVALID
        assert bad["invalid_reasons"] and bad["sensitivity_tolerance_0.25"]["invalid_reasons"]
