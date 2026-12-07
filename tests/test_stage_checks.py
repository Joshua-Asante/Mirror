"""The launcher's stage checks (experiments/stage_checks.py): completeness and item identity
before export, and which launch produced each chunk."""
import json
import os

import numpy as np
import pytest

from experiments import stage_checks as S


def _stage(out, stage, ids, chunk=4, info=True, n=None):
    d = os.path.join(out, stage)
    os.makedirs(d, exist_ok=True)
    for k in range(0, len(ids), chunk):
        np.savez_compressed(os.path.join(d, f"chunk_{k // chunk:04d}.npz"), ids=np.array(ids[k:k + chunk]))
    if info:
        json.dump({"n_test": len(ids) if n is None else n}, open(os.path.join(out, f"{stage}_info.json"), "w"))


def test_require_complete(tmp_path):
    out = str(tmp_path)
    reg = [f"q{i}" for i in range(12)]
    _stage(out, "testpos", reg, info=False)
    with pytest.raises(RuntimeError, match="completion record"):
        S.require_complete(out, "testpos", reg)
    json.dump({"n_test": 12}, open(os.path.join(out, "testpos_info.json"), "w"))
    S.require_complete(out, "testpos", reg)                                 # complete and registered
    with pytest.raises(RuntimeError, match="cannot check"):
        S.require_complete(out, "testpos")                                  # no list and no test stage
    _stage(out, "test", reg)
    S.require_complete(out, "testpos")                                      # the test stage as reference
    with pytest.raises(RuntimeError, match="not the registered"):
        S.require_complete(out, "testpos", reg[::-1])


def test_require_complete_rejects_short_and_duplicated_stages(tmp_path):
    reg = [f"q{i}" for i in range(12)]
    short = str(tmp_path / "short")
    _stage(short, "testpos", reg[:8], n=12)
    with pytest.raises(RuntimeError, match="completion record says 12"):
        S.require_complete(short, "testpos", reg)
    dup = str(tmp_path / "dup")                                             # the review's case: one id 12 times
    _stage(dup, "testpos", ["q0"] * 12)
    with pytest.raises(RuntimeError, match="duplicated"):
        S.require_complete(dup, "testpos")


def test_chunk_origins_follow_the_launch_that_wrote_them(tmp_path):
    out = str(tmp_path)
    _stage(out, "testpos", [f"q{i}" for i in range(8)], info=False)        # legacy chunks, origin unknown
    b = S.begin_launch(out, "aaa")
    _stage(out, "testpos", [f"q{i}" for i in range(12)], info=False)       # writes chunk 2 only
    s = S.record_chunk_origins(out, b, "aaa")
    assert s["testpos"] == {S.UNKNOWN: 2, "aaa": 1}
    # a later launch reusing every chunk attributes none of them to itself
    b = S.begin_launch(out, "bbb")
    s = S.record_chunk_origins(out, b, "bbb")
    assert s["testpos"] == {S.UNKNOWN: 2, "aaa": 1}


def test_chunk_origins_survive_a_retry_and_an_unfinished_launch(tmp_path):
    out = str(tmp_path)
    S.begin_launch(out, "aaa")
    _stage(out, "fit", ["a", "b", "c", "d"], info=False)                    # first attempt, then preempted
    b = S.begin_launch(out, "aaa")                                          # the retry keeps the snapshot
    _stage(out, "fit", ["a", "b", "c", "d", "e"], info=False)
    assert S.record_chunk_origins(out, b, "aaa")["fit"] == {"aaa": 2}
    S.begin_launch(out, "ccc")
    _stage(out, "test", ["x"], info=False)                                  # ccc never finishes
    b = S.begin_launch(out, "ddd")
    _stage(out, "tdelta", ["y"], info=False)
    s = S.record_chunk_origins(out, b, "ddd")
    assert s["test"] == {"ccc": 1} and s["tdelta"] == {"ddd": 1} and s["fit"] == {"aaa": 2}
