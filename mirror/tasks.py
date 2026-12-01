"""Digit-sum-mod-10 task.

Sequence layout (left padded so the answer position is always the last index):

    [PAD ... PAD, BOS, d_1, ..., d_L, EQ]

The model's answer is read from the logits at the EQ position (index T-1).
Inputs are assigned to splits by a hash of the digit sequence, so the
train / report-fit / test pools are disjoint as *sets of inputs*.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_DIGITS = 10
BOS, EQ, PAD, Q, SURE, UNSURE = 10, 11, 12, 13, 14, 15
VOCAB = 16
L_MIN, L_MAX = 2, 12
T = L_MAX + 2  # BOS + up to 12 digits + EQ

SPLIT_BUCKET = {"test": 0, "fit": 1}  # remaining buckets 2..9 -> train


def _splitmix64(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint64)
    with np.errstate(over="ignore"):
        x = x + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return x


def input_codes(digits: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Unique integer code per (L, digit sequence). digits: [N, L_MAX], unused slots ignored."""
    pos = np.arange(L_MAX)[None, :]
    d = np.where(pos < lengths[:, None], digits, 0).astype(np.int64)
    pw = (10 ** np.arange(L_MAX, dtype=np.int64))[None, :]
    return (d * pw).sum(1) + lengths.astype(np.int64) * 10**L_MAX


def split_of(digits: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Bucket 0..9 per input."""
    return (_splitmix64(input_codes(digits, lengths)) % np.uint64(10)).astype(np.int64)


@dataclass
class Batch:
    tokens: np.ndarray   # [N, T] int64
    lengths: np.ndarray  # [N]
    digits: np.ndarray   # [N, L_MAX], digits beyond L are 0
    target: np.ndarray   # [N] sum mod 10


def encode(digits: np.ndarray, lengths: np.ndarray) -> Batch:
    n = len(lengths)
    tokens = np.full((n, T), PAD, dtype=np.int64)
    pos = np.arange(L_MAX)[None, :]
    d = np.where(pos < lengths[:, None], digits, 0).astype(np.int64)
    for i in range(n):
        L = int(lengths[i])
        tokens[i, T - 2 - L] = BOS
        tokens[i, T - 1 - L : T - 1] = d[i, :L]
        tokens[i, T - 1] = EQ
    target = d.sum(1) % 10
    return Batch(tokens, lengths.astype(np.int64), d, target)


def _raw(rng: np.random.Generator, n: int):
    lengths = rng.integers(L_MIN, L_MAX + 1, size=n)
    digits = rng.integers(0, 10, size=(n, L_MAX))
    pos = np.arange(L_MAX)[None, :]
    digits = np.where(pos < lengths[:, None], digits, 0)
    return digits, lengths


def sample(rng: np.random.Generator, n: int, split: str) -> Batch:
    """Sample n inputs (with replacement across calls) restricted to a split."""
    out_d, out_l, have = [], [], 0
    while have < n:
        d, l = _raw(rng, 2 * n + 64)
        b = split_of(d, l)
        keep = (b == SPLIT_BUCKET[split]) if split in SPLIT_BUCKET else (b >= 2)
        out_d.append(d[keep]); out_l.append(l[keep]); have += int(keep.sum())
    d = np.concatenate(out_d)[:n]; l = np.concatenate(out_l)[:n]
    return encode(d, l)


def sample_unique(rng: np.random.Generator, n: int, split: str) -> Batch:
    """n *distinct* inputs from a split (short lengths are capped by their pool size)."""
    seen: dict[int, int] = {}
    ds, ls = [], []
    tries = 0
    while len(seen) < n and tries < 200:
        tries += 1
        b = sample(rng, 4 * n, split)
        codes = input_codes(b.digits, b.lengths)
        for i, c in enumerate(codes):
            c = int(c)
            if c not in seen:
                seen[c] = 1
                ds.append(b.digits[i]); ls.append(b.lengths[i])
                if len(seen) >= n:
                    break
    return encode(np.stack(ds), np.array(ls))


def pad_mask(tokens: np.ndarray) -> np.ndarray:
    return tokens != PAD
