"""Checks on extraction stages that the Modal launcher runs, kept free of `modal` so they can be
tested locally. numpy only.

- `require_complete`: refuse to export a stage that is unfinished, short, duplicated or not the
  registered item set.
- `record_chunk_origins`: which launch produced each chunk of a run directory, so a rerun that
  reuses existing chunks does not attribute them to itself.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

UNKNOWN = "unknown (existed before origins were recorded)"


def stage_ids(d: str) -> np.ndarray:
    files = sorted(glob.glob(os.path.join(d, "chunk_*.npz")))
    return np.concatenate([np.load(f)["ids"] for f in files]).astype(str) if files else np.array([], dtype=str)


def expected_test_ids(model: str, manifest: dict, n_test: int) -> list:
    """The registered test items of a model, in order, from results/exp2/items.json."""
    fam = "olmo2" if model.startswith("olmo2") else "qwen2.5"
    return manifest["pools"][fam]["test"][:n_test]


def require_complete(out: str, stage: str, expected: list | None = None):
    """The stage's completion record (<stage>_info.json, written only after the last chunk) must
    exist, its item count must match, and its item ids must be the expected ones in order: the
    registered list if given, else the registered test stage in the same directory. If neither
    is available the identity cannot be checked, and that is an error too."""
    ip = os.path.join(out, f"{stage}_info.json")
    if not os.path.exists(ip):
        raise RuntimeError(f"{out}: {stage} has no completion record ({stage}_info.json); wait for the GPU job to finish")
    n = json.load(open(ip, encoding="utf-8")).get("n_test")
    got = stage_ids(os.path.join(out, stage))
    if n is not None and len(got) != n:
        raise RuntimeError(f"{out}: {stage} has {len(got)} items, its completion record says {n}")
    if len(set(got.tolist())) != len(got):
        raise RuntimeError(f"{out}: {stage} has a duplicated item id")
    ref = list(expected) if expected is not None else stage_ids(os.path.join(out, "test")).tolist()
    if not ref:
        raise RuntimeError(f"{out}: cannot check {stage}'s item ids: no registered list and no test stage")
    if got.tolist() != ref:
        raise RuntimeError(f"{out}: {stage} item ids are not the registered test items ({len(got)} vs {len(ref)})")


def _chunks(out: str) -> list:
    return sorted(os.path.relpath(f, out) for f in glob.glob(os.path.join(out, "**", "chunk_*.npz"), recursive=True))


def _load(out: str) -> dict:
    path = os.path.join(out, "chunk_origins.json")
    d = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    return {"chunks": d.get("chunks", {}), "pending": d.get("pending")}


def _save(out: str, d: dict):
    with open(os.path.join(out, "chunk_origins.json"), "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1, sort_keys=True)


def begin_launch(out: str, launch: str | None) -> set:
    """Call before a launch writes chunks. Returns the chunks that existed before it. A retry of
    the same launch (same revision, after a preemption) keeps the first attempt's snapshot, so
    the chunks that attempt wrote are still attributed to it."""
    os.makedirs(out, exist_ok=True)
    d = _load(out)
    p = d["pending"]
    if p and p.get("launch") == launch:
        return set(p["before"])
    if p:   # an earlier launch that never finished: the chunks it added are its own
        for c in _chunks(out):
            if c not in set(p["before"]):
                d["chunks"].setdefault(c, p.get("launch") or "unknown (launch revision not recorded)")
    before = set(_chunks(out))
    d["pending"] = {"launch": launch, "before": sorted(before)}
    _save(out, d)
    return before


def record_chunk_origins(out: str, before: set, launch: str | None) -> dict:
    """After a launch: chunks that did not exist before it are attributed to `launch` (its git
    revision, or a note that it was not recorded); chunks that did keep their recorded origin,
    or UNKNOWN. Saves <out>/chunk_origins.json and returns, per stage directory, the count of
    chunks by origin."""
    d = _load(out)
    for c in _chunks(out):
        if c not in before:
            d["chunks"][c] = launch or "unknown (launch revision not recorded)"
        else:
            d["chunks"].setdefault(c, UNKNOWN)
    d["pending"] = None
    _save(out, d)
    summary = {}
    for c, o in d["chunks"].items():
        s_ = summary.setdefault(os.path.dirname(c) or ".", {})
        s_[o] = s_.get(o, 0) + 1
    return summary
