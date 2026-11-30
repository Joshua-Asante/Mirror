"""Correctness reports: input-only observer, per-layer linear probes, softmax confidence."""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .model import ModelConfig, Transformer
from .train import seed_all, to_t


class Probe:
    """Standardised logistic regression on one residual state at the answer position."""

    def __init__(self, C: float = 1.0):
        self.clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Probe":
        self.clf.fit(X.astype(np.float64), y.astype(int))
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(X.astype(np.float64))[:, 1]


def softmax_conf(digit_logits: np.ndarray) -> np.ndarray:
    z = digit_logits - digit_logits.max(1, keepdims=True)
    p = np.exp(z); p /= p.sum(1, keepdims=True)
    return p.max(1)


class Observer:
    """A separate small transformer that sees only the input tokens and predicts whether the
    task model will be correct. Trained with early stopping on a validation slice."""

    def __init__(self, cfg: ModelConfig, seed: int, lr: float = 1e-3, epochs: int = 40,
                 batch_size: int = 256, val_frac: float = 0.1):
        self.cfg, self.seed, self.lr, self.epochs = cfg, seed, lr, epochs
        self.bs, self.val_frac = batch_size, val_frac
        self.model: Transformer | None = None
        self.log: list[dict] = []

    def fit(self, tokens: np.ndarray, y: np.ndarray) -> "Observer":
        seed_all(self.seed)
        m = Transformer(self.cfg)
        opt = torch.optim.AdamW(m.parameters(), lr=self.lr, weight_decay=0.01)
        rng = np.random.default_rng(self.seed)
        idx = rng.permutation(len(tokens))
        nv = int(len(tokens) * self.val_frac)
        vi, ti = idx[:nv], idx[nv:]
        Xv, yv = to_t(tokens[vi]), torch.as_tensor(y[vi], dtype=torch.long)
        best, best_state = float("inf"), None
        for ep in range(self.epochs):
            m.train()
            perm = rng.permutation(ti)
            for i in range(0, len(perm), self.bs):
                b = perm[i : i + self.bs]
                lg = m(to_t(tokens[b]))[:, -1, :2]
                loss = F.cross_entropy(lg, torch.as_tensor(y[b], dtype=torch.long))
                opt.zero_grad(); loss.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                vl = float(F.cross_entropy(m(Xv)[:, -1, :2], yv))
            self.log.append({"epoch": ep, "val_loss": vl})
            if vl < best:
                best, best_state = vl, copy.deepcopy(m.state_dict())
        m.load_state_dict(best_state)
        self.model = m
        return self

    @torch.no_grad()
    def score(self, tokens: np.ndarray, bs: int = 4096) -> np.ndarray:
        self.model.eval()
        out = []
        for i in range(0, len(tokens), bs):
            lg = self.model(to_t(tokens[i : i + bs]))[:, -1, :2]
            out.append(lg.softmax(-1)[:, 1])
        return torch.cat(out).numpy().astype(np.float64)
