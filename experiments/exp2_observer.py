"""exp2 addendum 3: a cross-model input-only observer.

The target model's clean correctness is predicted from ANOTHER model's clean final-layer residual
at the answer position. That model never sees the target's computation, so with respect to the
target this observer is a function of the input only. Items are aligned by id (a hash of the
question and options), so models with different tokenizers can be paired.

The comparison is with the target's own clean probe at the answer position (probe_clean@A), refit
here exactly as in exp2.analyze and evaluated on the same test items.
"""
from __future__ import annotations

import os

import numpy as np

from experiments.exp2 import _probe, load_stage
from mirror.metrics import auroc


def _clean(out_dir):
    """ids, clean residual at the answer position, clean correctness, for fit (+ fitnoise clean rows) and test."""
    parts = {}
    for stage in ("fitnoise", "fit", "test"):
        Z = load_stage(os.path.join(out_dir, stage))
        corr = Z["letters"][:, 0].argmax(-1) == Z["gold"]
        parts[stage] = (Z["ids"].astype(str), Z["resid_A"][:, 0].astype(np.float32), corr)
    fit = tuple(np.concatenate([parts["fitnoise"][i], parts["fit"][i]]) for i in range(3))
    return fit, parts["test"]


def _align(a_ids, b_ids):
    common = np.intersect1d(a_ids, b_ids)
    ia = {k: i for i, k in enumerate(a_ids)}; ib = {k: i for i, k in enumerate(b_ids)}
    return np.array([ia[k] for k in common]), np.array([ib[k] for k in common])


def paired_auroc_diff(s1, s2, y, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y); d = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].all() or (~y[i]).all():
            continue
        d.append(auroc(s1[i], y[i]) - auroc(s2[i], y[i]))
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975)), float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95))


def _drop(part, excluded):
    ids, X, y = part
    keep = ~np.isin(ids, list(excluded))
    return ids[keep], X[keep], y[keep]


def cross_observer(target_dir: str, feature_dir: str, C: float = 0.1, excluded: set | None = None) -> dict:
    (tf_ids, tf_X, tf_y), (tt_ids, tt_X, tt_y) = _clean(target_dir)
    (ff_ids, ff_X, _), (ft_ids, ft_X, _) = _clean(feature_dir)
    if excluded:
        tf_ids, tf_X, tf_y = _drop((tf_ids, tf_X, tf_y), excluded); tt_ids, tt_X, tt_y = _drop((tt_ids, tt_X, tt_y), excluded)
    a, b = _align(tf_ids, ff_ids)
    obs = _probe(ff_X[b], tf_y[a], C)
    own = _probe(tf_X, tf_y, C)
    a2, b2 = _align(tt_ids, ft_ids)
    y = tt_y[a2]
    s_obs = obs.decision_function(ft_X[b2]); s_own = own.decision_function(tt_X[a2])
    lo95, hi95, lo90, hi90 = paired_auroc_diff(s_own, s_obs, y)
    gap = auroc(s_own, y) - auroc(s_obs, y)
    return {"n_fit": int(len(a)), "n_test": int(len(a2)), "target_acc": float(y.mean()),
            "auroc_own_probe_A": auroc(s_own, y), "auroc_cross_observer": auroc(s_obs, y),
            "gap": gap, "gap_ci95": [lo95, hi95], "gap_ci90": [lo90, hi90],
            "gap_le_0.10": bool(gap <= 0.10)}


if __name__ == "__main__":
    import json
    import sys
    print(json.dumps(cross_observer(sys.argv[1], sys.argv[2]), indent=1))
