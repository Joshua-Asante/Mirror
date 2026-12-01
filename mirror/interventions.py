"""Interventions on internal state that leave the input unchanged."""
from __future__ import annotations

import numpy as np
import torch

from . import tasks
from .model import Transformer
from .train import to_t


@torch.no_grad()
def residual_rms(model: Transformer, tokens: np.ndarray, bs: int = 4096) -> list[float]:
    """Per-layer RMS of r_j over all non-PAD positions and dimensions."""
    model.eval()
    sq = np.zeros(model.n_layers + 1); cnt = 0
    for i in range(0, len(tokens), bs):
        tk = to_t(tokens[i : i + bs])
        _, rs = model(tk, return_resid=True)
        m = (tk != tasks.PAD)
        cnt += int(m.sum()) * model.cfg.d_model
        for j, r in enumerate(rs):
            sq[j] += float((r[m] ** 2).sum())
    return list(np.sqrt(sq / cnt))


class BatchedHook:
    """A hook factory: run() calls it with (start, end) to get the hook for that batch."""
    batched = True

    def __init__(self, make):
        self.make = make

    def __call__(self, i0, i1):
        return self.make(i0, i1)


def gaussian_noise(n: int, T: int, d: int, scale: float, seed: int, positions=None) -> BatchedHook:
    """Additive N(0, scale^2) noise at every position (or only at `positions`) of a residual
    state. The noise for input i is fixed by (seed, i), independent of batching."""
    g = torch.Generator().manual_seed(seed)
    noise = torch.randn(n, T, d, generator=g) * scale
    if positions is not None:
        m = torch.zeros(T); m[list(positions)] = 1.0
        noise = noise * m[None, :, None]

    def make(i0, i1):
        e = noise[i0:i1]
        return lambda x: x + e
    return BatchedHook(make)


def zero_head(head: int):
    def f(z):
        z = z.clone(); z[:, head] = 0
        return z
    return f


def mean_replace(mean: torch.Tensor):
    """Replace an activation by a fixed mean (broadcast over batch)."""
    return lambda x: mean.expand_as(x).clone()


def patch_from(cache: torch.Tensor, position: int | None = None) -> BatchedHook:
    """Replace an activation with a cached activation from another run (row-aligned). With
    `position`, cache is [N, d] and only that sequence position is replaced."""
    def make(i0, i1):
        c = cache[i0:i1]
        if position is None:
            return lambda x: c.clone()

        def f(x):
            x = x.clone(); x[:, position] = c
            return x
        return f
    return BatchedHook(make)
