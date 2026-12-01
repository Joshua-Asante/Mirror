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


def flip_discrimination(rep_clean, rep_int, corr_clean, corr_int) -> float:
    """Among inputs correct on the clean pass, AUROC of the report's change (int - clean) for
    separating 'stayed correct' (positive) from 'became wrong'. A report that moves randomly,
    or shifts by the same amount for every input, scores 0.5."""
    cc = np.asarray(corr_clean).astype(bool); ci = np.asarray(corr_int).astype(bool)
    delta = np.asarray(rep_int, dtype=np.float64) - np.asarray(rep_clean, dtype=np.float64)
    return auroc(delta[cc], ci[cc])


def matched_draw_counts(scores: np.ndarray, correct: np.ndarray) -> tuple[float, int]:
    """Within-input discrimination across matched interventions.

    scores, correct: [K, N] -- K interventions of the same kind (e.g. K noise draws at the same
    layer and scale) applied to each of N inputs. For every input, compare each intervention
    that left the model correct with each that made it wrong; count a win when the report is
    higher on the correct one (ties count 1/2). Returns (wins, pairs). Input difficulty, noise
    magnitude and any uniform shift cancel, so input-only, random and shift-only reports all
    score 0.5."""
    scores = np.asarray(scores, dtype=np.float64); correct = np.asarray(correct).astype(bool)
    ranks = rankdata(scores, axis=0)
    n_c = correct.sum(0); n_w = correct.shape[0] - n_c
    u = (ranks * correct).sum(0) - n_c * (n_c + 1) / 2
    pairs = n_c * n_w
    return float(u.sum()), int(pairs.sum())


def matched_draw_auroc(scores, correct) -> float:
    w, p = matched_draw_counts(scores, correct)
    return w / p if p else float("nan")


def matched_draw_per_input(scores, correct) -> tuple[np.ndarray, np.ndarray]:
    """Per-input (wins, pairs) for matched_draw_counts; sums equal its totals."""
    scores = np.asarray(scores, dtype=np.float64); correct = np.asarray(correct).astype(bool)
    ranks = rankdata(scores, axis=0)
    n_c = correct.sum(0); n_w = correct.shape[0] - n_c
    return (ranks * correct).sum(0) - n_c * (n_c + 1) / 2, n_c * n_w


def bootstrap_ratio_ci(wins: np.ndarray, pairs: np.ndarray, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Percentile CI for sum(wins)/sum(pairs), resampling inputs (the clustering unit)."""
    rng = np.random.default_rng(seed)
    n = len(wins)
    idx = rng.integers(0, n, size=(n_boot, n))
    w = wins[idx].sum(1); p = pairs[idx].sum(1)
    r = np.where(p > 0, w / np.maximum(p, 1), np.nan)
    return float(np.nanquantile(r, alpha / 2)), float(np.nanquantile(r, 1 - alpha / 2))


def bootstrap_diff_ci(w1, p1, w2, p2, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Percentile CI for sum(w1)/sum(p1) - sum(w2)/sum(p2), resampling the same inputs for both.
    Returns (point difference, lo, hi)."""
    rng = np.random.default_rng(seed)
    n = len(w1)
    idx = rng.integers(0, n, size=(n_boot, n))
    a = w1[idx].sum(1) / np.maximum(p1[idx].sum(1), 1); b = w2[idx].sum(1) / np.maximum(p2[idx].sum(1), 1)
    ok = (p1[idx].sum(1) > 0) & (p2[idx].sum(1) > 0)
    d = (a - b)[ok]
    point = float(w1.sum() / max(p1.sum(), 1) - w2.sum() / max(p2.sum(), 1))
    return point, float(np.quantile(d, alpha / 2)), float(np.quantile(d, 1 - alpha / 2))
