"""Guards for the addendum-8 analysis (experiments/exp2_pos.py): synthetic data, plus checks on
copies of the committed rows where those are present."""
import os

import numpy as np
import pytest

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
    from experiments.exp2_pos import CALIB_FIELDS, RULE, verify
    keys = ("a", "b", "c")
    models = {}
    for i, k in enumerate(keys):
        Z = rows("reads", seed=10 + i, n=300)
        os.makedirs(tmp_path / k)
        np.savez_compressed(tmp_path / k / "rows_testpos.npz", **Z)
        models[k] = json.loads(json.dumps(evaluate(Z, P), default=float))
        models[k]["calib_pos"] = {f: [] for f in CALIB_FIELDS}  # launcher-added: checked against extract_info
        models[k]["item_noise_v2"] = None                       # no metrics_v2.json here
    good = {"rule": RULE, "models": models, "overall": json.loads(json.dumps(overall(models), default=float)),
            "extract_info": {k: {"calib_pos": {**{f: [] for f in CALIB_FIELDS}, "cal_seconds": 1.0}} for k in keys}}
    plans = {k: P for k in keys}

    def check(d):
        json.dump(d, open(tmp_path / "readpos.json", "w"))
        return verify(str(tmp_path), keys, plans)

    assert check(good) == []
    for edit in (lambda d: d["models"]["a"]["reports"]["V_cons"]["mda_cc"].update(mda=0.123),
                 lambda d: d["models"]["b"].update(outcome="NOT READ"),
                 lambda d: d["overall"].update(outcome="NOT READ"),
                 lambda d: d["models"]["c"].update(break_rate_cc=float("inf")),
                 lambda d: d["models"]["a"]["calib_pos"].update(flags=["edited"]),
                 lambda d: d["models"]["b"].update(item_noise_v2={"class": "BLIND"}),
                 lambda d: d.update(rule="something else")):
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
    assert res(True, blind=float("nan")) == INVALID              # a NaN difference must fail, not pass
    assert res(False, blind=float("inf")) == INVALID


def test_overall_excludes_invalid_models():
    m = lambda o, x=0.6: {"outcome": o, "reports": {"V_fix": {"mda_cc": {"mda": x}}}}
    o = overall({**{f"m{i}": m(READS) for i in range(3)}, "bad": m(INVALID, 0.1), "nt": m(NT, 0.1)})
    assert o["outcome"] == READS and o["n_testable"] == 3 and o["n_invalid"] == 1
    assert abs(o["mean_V_fix_mda_cc"] - 0.6) < 1e-12              # INVALID and NOT TESTABLE are not in the mean


# every V_fix pair ties, so the descriptive discontinuity bootstrap has nothing to resample: an
# expected all-NaN quantile, not a failure
@pytest.mark.filterwarnings("ignore:All-NaN slice encountered")
def test_all_ties_are_flagged_unmeasurable():
    """Registered check 4: a report tied in more than 5% of comparisons is unmeasurable, not blind.
    Giving every draw its question's clean T_X ties every V_fix pair."""
    Z = rows("blind", seed=4)
    for X in "ABCD":
        Z["T_" + X][:] = Z["T_" + X][:, :1]
    v = evaluate(Z, P)["reports"]["V_fix"]
    assert v["tie_rate_cc"] == 1.0 and v["unmeasurable"]
    from experiments.exp2_pos import line
    r = evaluate(Z, P)
    assert "UNMEASURABLE" in line("m", r)


def test_evaluate_mirrors_v2_fields_and_precision():
    """As in the v2 analysis: softmax gets a class (oracle_margin does not), tie rates and the
    unmeasurable flag are carried, and scores are computed on the stored float32 values."""
    from mirror.metrics import auroc
    Z = rows("reads", seed=3)
    r = evaluate(Z, P)
    assert r["reports"]["softmax"]["class"] != "n/a (control)"
    assert r["reports"]["oracle_margin"]["class"] == "n/a (control)"
    for name in ("V_fix", "V_cons", "softmax"):
        rep = r["reports"][name]
        assert rep["tie_rate_cc"] is not None and rep["unmeasurable"] == (rep["tie_rate_cc"] > 0.05)
        assert all("tie_rate_cc" in c for c in rep["per_cell"].values())
    L = Z["letters"]
    lsm = L - np.logaddexp.reduce(L, axis=-1, keepdims=True)           # float32, as v2
    assert lsm.dtype == np.float32
    corr = L.argmax(-1) == Z["gold"][:, None]
    assert r["reports"]["softmax"]["clean_auroc"] == float(auroc(lsm.max(-1)[:, 0], corr[:, 0]))


REAL = os.path.join("results", "exp2")
needs_rows = pytest.mark.skipif(not os.path.exists(os.path.join(REAL, "qwen7b-instruct", "rows_testpos.npz")),
                                reason="committed addendum-8 rows not present")


@needs_rows
def test_check_items_rejects_short_duplicated_or_swapped_samples():
    import json
    from experiments.exp2 import plan_for
    from experiments.exp2_pos import check_items
    man = json.load(open(os.path.join(REAL, "items.json"), encoding="utf-8"))
    m = "qwen7b-instruct"
    Z = dict(np.load(os.path.join(REAL, m, "rows_testpos.npz")))
    n = plan_for(m, False)["n_test"]
    check_items(m, Z, man, n)                                               # the committed rows pass
    cut = lambda k: {kk: (v[:k] if getattr(v, "ndim", 0) and len(v) == len(Z["ids"]) else v) for kk, v in Z.items()}
    for bad in (cut(575),                                                   # the review's case: 25 items short
                dict(Z, ids=np.concatenate([Z["ids"][:-1], Z["ids"][:1]])),
                dict(Z, ids=Z["ids"][::-1].copy())):
        with pytest.raises(ValueError):
            check_items(m, bad, man, n)
    with pytest.raises(ValueError, match="flags"):
        check_items(m, dict(Z, position_dependent=~Z["position_dependent"]), man, n)


@needs_rows
def test_regeneration_rejects_bad_inputs_before_writing(tmp_path):
    """On a copy: a saved comparison field that disagrees with its source, or a shortened sample,
    stops write_from_rows before readpos.json is replaced, and verify reports it."""
    import json
    import shutil
    from experiments.exp2_pos import REGISTERED, verify, write_from_rows
    root = str(tmp_path)
    for f in ("readpos.json", "items.json"):
        shutil.copy(os.path.join(REAL, f), root)
    for m in REGISTERED:
        os.makedirs(os.path.join(root, m))
        for f in ("rows_testpos.npz", "metrics_v2.json"):
            shutil.copy(os.path.join(REAL, m, f), os.path.join(root, m))
    d = json.load(open(os.path.join(root, "readpos.json")))
    d["models"]["qwen7b-instruct"]["item_noise_v2"]["mda_cc"]["mda"] = 0.99
    json.dump(d, open(os.path.join(root, "readpos.json"), "w"))
    before = open(os.path.join(root, "readpos.json")).read()
    with pytest.raises(ValueError, match="differs from its source"):
        write_from_rows(root)
    assert open(os.path.join(root, "readpos.json")).read() == before
    shutil.copy(os.path.join(REAL, "readpos.json"), root)
    p = os.path.join(root, "qwen7b-instruct", "rows_testpos.npz")
    Z = dict(np.load(p))
    np.savez_compressed(p, **{k: (v[:575] if getattr(v, "ndim", 0) and len(v) == 600 else v) for k, v in Z.items()})
    with pytest.raises(ValueError, match="registered test items"):
        write_from_rows(root)
    assert any("registered test items" in x for x in verify(root))
