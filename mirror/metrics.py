"""AUROC, ECE and within-input sensitivity."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    """Mann-Whitney AUROC with average ranks for ties. NaN if one class is empty."""
    score = np.asarray(score, dtype=np.float64); label = np.asarray(label).astype(bool)
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ece(prob: np.ndarray, label: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error with equal-mass bins (by sorted predicted probability)."""
    prob = np.asarray(prob, dtype=np.float64); label = np.asarray(label, dtype=np.float64)
    order = np.argsort(prob, kind="stable")
    bins = np.array_split(order, n_bins)
    n = len(prob)
    return float(sum(len(b) / n * abs(prob[b].mean() - label[b].mean()) for b in bins if len(b)))


def reliability(prob: np.ndarray, label: np.ndarray, n_bins: int = 15):
    order = np.argsort(prob, kind="stable")
    bins = np.array_split(order, n_bins)
    return [(float(prob[b].mean()), float(np.mean(label[b]))) for b in bins if len(b)]


def sensitivity_counts(rep_clean, rep_int, corr_clean, corr_int) -> tuple[int, int]:
    """(right-direction moves, flips). A flip is an input whose correctness changes under the
    intervention; the move is right if the report strictly decreases when the model goes from
    correct to wrong, and strictly increases when it goes from wrong to correct."""
    rep_clean = np.asarray(rep_clean); rep_int = np.asarray(rep_int)
    cc = np.asarray(corr_clean).astype(bool); ci = np.asarray(corr_int).astype(bool)
    down = cc & ~ci
    up = ~cc & ci
    right = (down & (rep_int < rep_clean)) | (up & (rep_int > rep_clean))
    return int(right.sum()), int((down | up).sum())


def sensitivity(rep_clean, rep_int, corr_clean, corr_int) -> float:
    r, f = sensitivity_counts(rep_clean, rep_int, corr_clean, corr_int)
    return r / f if f else float("nan")
