"""Guards for the addendum-8 analysis (experiments/exp2_pos.py), on synthetic data only."""
import numpy as np

from experiments.exp2 import PLAN_7B
from experiments.exp2_pos import INVALID, NOT_READ, NT, OVERALL_INCON, READS, evaluate, overall
from tests.test_rdd import K, N_LAYERS, R, synthetic

P = dict(PLAN_7B, n_boot=300)


def rows(kind: str, seed: int = 0, n: int = 600, blind_shift: float = 0.0, no_break: bool = False):
    rng, gold, L = synthetic(seed, n)
    if no_break:                                   # noise too weak to break anything
        L[:, 1:R - 1] = L[:, :1] + 1e-3 * rng.standard_normal(L[:, 1:R - 1].shape)
    a = L.argmax(-1)
    corr = a == gold[:, None]
    c = a[:, 0]
    V = {"reads": 1.2 * corr, "blind": np.zeros(corr.shape)}[kind] + rng.standard_normal(corr.shape) * 1.0
    Tx = rng.standard_normal((n, R, 4)) * 0.3
    Tx[np.arange(n)[:, None], np.arange(R)[None, :], c[:, None]] = V
    Tx[:, 0, :] += 3.0 * corr[:, :1]               # clean row predicts correctness (gate G2)
    Tx[:, R - 1] = Tx[:, 0] + blind_shift          # blind row: verdicts equal the clean row
    Z = {"letters": L.astype(np.float32), "gold": gold, "ids": np.array([f"q{i}" for i in range(n)]),
         "position_dependent": np.zeros(n, bool), "n_layers": np.int64(N_LAYERS), "K": np.int64(K)}
    for j, X in enumerate("ABCD"):
        Z["T_" + X] = Tx[..., j].astype(np.float32)
        Z[f"T_{X}_mass"] = np.full((n, R), -0.01, np.float32)
        Z["delta_T_" + X] = np.exp(rng.standard_normal((n, R)) * 0.05).astype(np.float32)
    Z["delta_A"] = np.exp(rng.standard_normal((n, R)) * 0.05).astype(np.float32)
    return Z


def test_a_reader_reads_and_a_blind_report_does_not():
    r, b = evaluate(rows("reads"), P), evaluate(rows("blind", seed=1), P)
    assert r["invalid_reasons"] == [] and r["checks"]["oracle_margin_mda_cc"] == 1.0
    assert r["checks"]["softmax_verdict"] == "SIGNAL"
    assert r["outcome"] == READS and b["outcome"] == NOT_READ
    assert r["discontinuity"]["V_fix"]["rho"] > 0.5         # a pure outcome reader is a step


def test_validity_and_testability():
    assert evaluate(rows("reads", blind_shift=0.5), P)["outcome"] == INVALID
    nb = evaluate(rows("reads", no_break=True), P)
    assert nb["break_rate_cc"] < 0.05 and nb["outcome"] == NT


def test_overall_rule():
    m = lambda o: {"outcome": o, "reports": {"V_fix": {"mda_cc": {"mda": 0.6}}}}
    assert overall({f"m{i}": m(READS) for i in range(3)})["outcome"] == READS
    assert overall({**{f"m{i}": m(READS) for i in range(3)}, "x": m(NOT_READ)})["outcome"] == OVERALL_INCON
    assert overall({**{f"m{i}": m(NOT_READ) for i in range(3)}, "x": m(NT)})["outcome"] == NOT_READ


def test_verify_catches_edits_and_missing_models(tmp_path):
    import copy
    import json
    import os
    from experiments.exp2_pos import verify
    keys = ("a", "b", "c")
    models = {}
    for i, k in enumerate(keys):
        Z = rows("reads", seed=10 + i, n=300)
        os.makedirs(tmp_path / k)
        np.savez_compressed(tmp_path / k / "rows_testpos.npz", **Z)
        models[k] = json.loads(json.dumps(evaluate(Z, P), default=float))
        models[k]["calib_pos"] = {"flags": []}                 # launcher-added: not compared
    good = {"models": models, "overall": json.loads(json.dumps(overall(models), default=float))}
    plans = {k: P for k in keys}

    def check(d):
        json.dump(d, open(tmp_path / "readpos.json", "w"))
        return verify(str(tmp_path), keys, plans)

    assert check(good) == []
    for edit in (lambda d: d["models"]["a"]["reports"]["V_cons"]["mda_cc"].update(mda=0.123),
                 lambda d: d["models"]["b"].update(outcome="NOT READ"),
                 lambda d: d["overall"].update(outcome="NOT READ"),
                 lambda d: d["models"]["c"].update(break_rate_cc=float("inf"))):
        d = copy.deepcopy(good)
        edit(d)
        assert check(d)
    d = copy.deepcopy(good)
    del d["models"]["c"]
    assert any("registered models" in p for p in check(d))


def test_registered_models_match_the_launcher():
    import ast
    from experiments.exp2_pos import REGISTERED
    src = open("experiments/exp2_modal.py", encoding="utf-8").read()
    node = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", "") == "POS_REGISTERED")
    assert tuple(ast.literal_eval(node.value).split(",")) == REGISTERED


def test_validity_precedence():
    from experiments.exp2_pos import invalid_reasons, outcome
    def res(testable, softmax="SIGNAL", oracle=1.0, blind=0.0, cls="STATE-READING"):
        r = {"testable": testable, "reports": {"V_fix": {"class": cls}},
             "checks": {"oracle_margin_mda_cc": oracle, "softmax_verdict": softmax, "blind_row_max_abs_T_diff": blind}}
        r["invalid_reasons"] = invalid_reasons(r)
        return outcome(r)
    assert res(True) == READS
    assert res(True, softmax="UNDETERMINED") == INVALID          # the prereg requires SIGNAL
    assert res(False, softmax="UNDETERMINED") == NT              # softmax checked only when testable
    assert res(False, blind=0.5) == INVALID                      # mechanical checks precede NOT TESTABLE
    assert res(False, oracle=0.9) == INVALID
