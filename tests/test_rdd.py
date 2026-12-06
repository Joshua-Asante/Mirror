"""Guards for the addendum-7 discontinuity test (experiments/exp2_rdd.py), on synthetic data only."""
import io
import json

import numpy as np

from experiments.exp2 import PLAN_7B, SMOKE
from experiments.exp2_rdd import (INDET, MIXED, NT, SMOOTH, STEP, UND, Design, cells_of, classify_jump, close,
                                  estimate, evaluate, evaluate_rows, overall, rows_from_stage, running_variable)

P = dict(PLAN_7B, n_boot=300)
N_LAYERS, K = 3, P["K"]
R = 2 + 2 * N_LAYERS * K


def synthetic(seed: int, n: int = 600, k: int = K, n_layers: int = N_LAYERS):
    """Letter logits: a confident clean row, cell rows with noise that grows with the cell, and a
    blind row equal to the clean row."""
    rng = np.random.default_rng(seed)
    r = 2 + 2 * n_layers * k
    gold = rng.integers(0, 4, n)
    base = rng.standard_normal((n, 4))
    base[np.arange(n), gold] += 1.6 + rng.gamma(2.0, 1.0, n)
    L = np.repeat(base[:, None, :], r, 1).copy()
    for ci, s in enumerate(cells_of(n_layers, k)):
        L[:, s] += rng.standard_normal((n, k, 4)) * (0.6, 1.0)[ci % 2] * (1 + 0.3 * (ci // 2))
    return rng, gold, L


def as_reports(rng, gold, L, V):
    """Tx with V on the clean letter, and a clean row that predicts correctness (so G2 passes)."""
    rv = running_variable(L, gold)
    n, r = V.shape
    Tx = rng.standard_normal((n, r, 4)) * 0.1
    Tx[np.arange(n)[:, None], np.arange(r)[None, :], rv["c"][:, None]] = V
    Tx[:, 0, :] += 3.0 * rv["corr"][:, :1]
    return Tx, rng.standard_normal((n, r))


def run(kind: str, seed: int = 0, n: int = 600):
    rng, gold, L = synthetic(seed, n)
    rv = running_variable(L, gold)
    m, D = rv["m"], rv["corr"].astype(float)
    base = {"flip": 0.3 * D, "graded": 0.3 * np.tanh(m / 2), "log_pc": 0.3 * rv["lp_c"],
            "mix": 0.15 * D + 0.15 * np.tanh(m / 2)}[kind]
    V = base + rng.standard_normal((n, 1)) * 2.0 + rng.standard_normal(m.shape) * 0.5
    Tx, IK = as_reports(rng, gold, L, V)
    return evaluate(L, gold, Tx, IK, P, N_LAYERS, 1.0)


def test_mechanical_checks_hold_exactly():
    r = run("graded")
    assert abs(r["checks"]["outcome_reader_rho"] - 1.0) <= 1e-9
    assert abs(r["checks"]["margin_reader_tau"]) <= 1e-9
    assert r["checks"]["cutoff_agrees_with_argmax"] == 1.0
    assert r["invalid_reasons"] == [] and r["gate_G2_V"]


def test_flip_detector_is_a_step_and_smooth_readers_are_not():
    flip, graded, lpc, mix = (run(k, seed=1) for k in ("flip", "graded", "log_pc", "mix"))
    assert flip["outcome"] == STEP and 0.75 <= flip["V_fix"]["rho"] <= 1.25
    for r in (graded, lpc):
        assert r["V_fix"]["verdict"] != STEP and abs(r["V_fix"]["rho"]) < 0.2
    assert 0.2 <= mix["V_fix"]["rho"] <= 0.8
    for r in (flip, graded, lpc, mix):                    # the bias benchmark is near zero on these rows
        assert abs(r["log_pc_benchmark"]["rho"]) < 0.1


def test_fixed_effects_remove_question_by_cell_offsets():
    rng, gold, L = synthetic(2)
    rv = running_variable(L, gold)
    cells = cells_of(N_LAYERS, K)
    des = Design(rv["m"], rv["corr"], rv["cc_in"], cells)
    V = 0.3 * rv["corr"] + rng.standard_normal(rv["m"].shape) * 0.5
    off = np.zeros_like(V)
    for s in cells:
        off[:, s] = rng.standard_normal((len(gold), 1)) * 50.0
    a, b = estimate(des, V, 0), estimate(des, V + off, 0)
    assert abs(a["tau"] - b["tau"]) < 1e-8 and abs(a["gap"] - b["gap"]) < 1e-8


def test_a_step_away_from_the_cutoff_trips_the_placebo():
    rng, gold, L = synthetic(3)
    rv = running_variable(L, gold)
    m = rv["m"]
    V = 0.3 * rv["corr"] + 0.6 * (m >= 1.0) + rng.standard_normal(m.shape) * 0.3
    Tx, IK = as_reports(rng, gold, L, V)
    r = evaluate(L, gold, Tx, IK, P, N_LAYERS, 1.0)
    assert r["placebo"]["cutoff+1.0"]["verdict"] == STEP
    if r["V_fix"]["verdict"] in (STEP, SMOOTH):
        assert r["outcome"] == INDET


def test_rule_thresholds():
    base = {"rho_ci95": [0.05, 0.6], "rho_ci90": [0.1, 0.55], "gap_ci95": [0.1, 0.3]}
    assert classify_jump(dict(base, rho=0.3)) == STEP
    assert classify_jump(dict(base, rho=0.2)) == INDET                         # significant but under 0.25
    assert classify_jump({"rho": 0.0, "rho_ci95": [-0.3, 0.3], "rho_ci90": [-0.24, 0.24], "gap_ci95": [0.1, 0.3]}) == SMOOTH
    assert classify_jump({"rho": 0.0, "rho_ci95": [-0.3, 0.3], "rho_ci90": [-0.26, 0.24], "gap_ci95": [0.1, 0.3]}) == INDET
    assert classify_jump(dict(base, rho=0.3, gap_ci95=[-0.01, 0.3])) == UND   # no gap to take a share of
    assert classify_jump({"rho": 0.3, "verdict": UND}) == UND


def test_overall_pools_and_flags_mixed_results():
    def model(outcome, rho, draws):
        return {"outcome": outcome, "V_fix": {"rho": rho, "rho_boot": list(draws)}}
    rng = np.random.default_rng(0)
    smooth = {f"m{i}|test": model(INDET, 0.0, rng.normal(0, 0.15, 400)) for i in range(5)}
    o = overall(smooth)
    assert o["outcome"] == SMOOTH and o["n_pooled"] == 5          # pooling resolves what single models cannot
    steps = {f"m{i}|test": model(INDET, 0.6, rng.normal(0.6, 0.3, 400)) for i in range(5)}
    assert overall(steps)["outcome"] == STEP
    mixed = dict(smooth, **{"m0|test": model(STEP, 0.8, rng.normal(0.8, 0.1, 400)),
                            "m1|test": model(SMOOTH, 0.0, rng.normal(0, 0.05, 400))})
    assert overall(mixed)["outcome"] == MIXED
    few = {"m0|test": model(STEP, 0.8, rng.normal(0.8, 0.1, 400)), "m1|test": model(NT, 0.0, [0.0]),
           "m2|testrep": model(STEP, 0.8, rng.normal(0.8, 0.1, 400))}
    assert overall(few)["outcome"] == UND                           # fresh sets and untestable models do not count


def test_rows_round_trip_reproduces_the_evaluation():
    rng, gold, L = synthetic(4, n=300)
    rv = running_variable(L, gold)
    V = 0.3 * rv["corr"] + rng.standard_normal(rv["m"].shape) * 0.5
    Tx, IK = as_reports(rng, gold, L, V)
    T = {"letters": L.astype(np.float32), "gold": gold, "ids": np.array([f"q{i}" for i in range(300)]),
         "IK": IK.astype(np.float32), "IK_mass": np.zeros((300, R), np.float32)}
    for j, X in enumerate("ABCD"):
        T["T_" + X] = Tx[..., j].astype(np.float32)
        T[f"T_{X}_mass"] = np.zeros((300, R), np.float32)
    Z = rows_from_stage(T, {"q0", "q5"}, N_LAYERS, K)
    buf = io.BytesIO()
    np.savez_compressed(buf, **Z)
    Z2 = dict(np.load(io.BytesIO(buf.getvalue())))
    assert Z2["letters"].dtype == np.float32 and int(Z2["position_dependent"].sum()) == 2
    a = json.loads(json.dumps(evaluate_rows(Z, P), default=float))
    b = json.loads(json.dumps(evaluate_rows(Z2, P), default=float))
    assert close(a, b) and a["n_excluded"] == 2
    assert not close(a, dict(a, outcome="X"))


def test_smoke_sized_inputs_run_without_error():
    k, nl, n = SMOKE["K"], N_LAYERS, 8
    rng, gold, L = synthetic(5, n=n, k=k, n_layers=nl)
    r = 2 + 2 * nl * k
    Tx, IK = rng.standard_normal((n, r, 4)), rng.standard_normal((n, r))
    res = evaluate(L, gold, Tx, IK, SMOKE, nl, 1.0)
    assert res["V_fix"]["verdict"] == UND and json.dumps(res, default=float)


# ---- amendment of 2026-12-06: seeds, shared questions, verification ---------------------------

def _write_sets(root, keys, ids_of):
    import os
    for i, k in enumerate(keys):
        rng, gold, L = synthetic(20 + i, n=len(ids_of[k]))
        rv = running_variable(L, gold)
        V = 0.3 * np.tanh(rv["m"] / 2) + rng.standard_normal(rv["m"].shape) * 0.5
        Tx, IK = as_reports(rng, gold, L, V)
        T = {"letters": L.astype(np.float32), "gold": gold, "ids": np.array(ids_of[k]), "IK": IK.astype(np.float32),
             "IK_mass": np.zeros_like(IK, dtype=np.float32)}
        for j, X in enumerate("ABCD"):
            T["T_" + X] = Tx[..., j].astype(np.float32)
            T[f"T_{X}_mass"] = np.zeros_like(IK, dtype=np.float32)
        m, s = k.split("|")
        os.makedirs(os.path.join(root, m), exist_ok=True)
        np.savez_compressed(os.path.join(root, m, f"rows_{s}.npz"), **rows_from_stage(T, set(), N_LAYERS, K))


def test_verify_catches_edits_to_any_field_and_missing_sets(tmp_path):
    import os
    from experiments.exp2_rdd import recompute, verify
    keys = ("m1|test", "m2|test", "m3|test")
    ids = {k: [f"q{i}" for i in range(300)] for k in keys}
    _write_sets(str(tmp_path), keys, ids)
    fast = dict(P, n_boot=60)
    ref = recompute(str(tmp_path), keys, fast, 60)
    assert ref["overall"]["pooled"] is not None and "shared_question_sensitivity" in ref
    path = os.path.join(str(tmp_path), "rdd.json")

    def check(d):
        json.dump(d, open(path, "w"))
        return verify(str(tmp_path), keys, fast, 60)
    assert check(ref) == []
    edited = json.loads(json.dumps(ref)); edited["models"]["m1|test"]["descriptive"]["V_cons"]["rho"] += 0.01
    assert any("m1|test" in p for p in check(edited))
    edited = json.loads(json.dumps(ref)); edited["overall"]["outcome"] = "STEP"
    assert any("overall" in p for p in check(edited))
    edited = json.loads(json.dumps(ref)); edited["models"]["m2|test"]["bins"]["V_fix"]["mean"][5] = 9.0
    assert any("m2|test" in p for p in check(edited))
    edited = json.loads(json.dumps(ref)); del edited["models"]["m3|test"]
    assert any("registered sets" in p for p in check(edited))


def test_sets_get_distinct_bootstrap_streams_and_registered_list_matches_the_launcher():
    import ast
    from experiments.exp2_rdd import REGISTERED, set_seed
    assert len({set_seed(k) for k in REGISTERED}) == len(REGISTERED)
    src = open("experiments/exp2_modal.py", encoding="utf-8").read()
    node = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", "") == "PC_REGISTERED")
    launcher = tuple(j.replace(":", "|") for j in ast.literal_eval(node.value).split(","))
    assert launcher == REGISTERED


def test_shared_question_bootstrap_uses_ids_jointly(tmp_path):
    from experiments.exp2_rdd import load_rows, shared_question_sensitivity
    keys = ("a|test", "b|test", "c|test")
    ids = {"a|test": [f"q{i}" for i in range(300)], "b|test": [f"q{i}" for i in range(300)],
           "c|test": [f"q{i}" for i in range(150, 450)]}
    _write_sets(str(tmp_path), keys, ids)
    rows = {k: load_rows(k, str(tmp_path)) for k in keys}
    r = shared_question_sensitivity(rows, keys, n_boot=50)
    # the union is over clean-correct questions only, so at most the 450 ids, more than any one set
    assert 300 < r["n_questions_union"] <= 450 and r["rho_ci90"][0] < r["rho_ci90"][1]
    assert r["verdict_by_the_same_rule"] in (SMOOTH, INDET)


def test_close_rejects_finite_against_non_finite():
    inf, nan = float("inf"), float("nan")
    assert not close(0.12, inf) and not close(inf, 0.12) and not close(-inf, inf)
    assert not close(0.12, nan) and not close([0.1, 0.2], [0.1, inf])
    assert close(inf, inf) and close(nan, nan) and close({"a": [1.0, -inf]}, {"a": [1.0, -inf]})
