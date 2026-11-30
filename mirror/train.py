"""Training the task model, and evaluation helpers."""
from __future__ import annotations

import copy
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import tasks
from .model import ModelConfig, Transformer, Hooks


def seed_all(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def to_t(x: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(x, dtype=torch.long)


@torch.no_grad()
def run(model: Transformer, tokens: np.ndarray, hooks: Hooks | None = None, pos: int = -1,
        bs: int = 4096, keep_resid: bool = True):
    """Forward in batches. Returns digit-restricted logits at `pos` [N, 10] and, if requested,
    the residual stack at `pos` [n+1, N, d]."""
    model.eval()
    logits, res = [], []
    for i in range(0, len(tokens), bs):
        tk = to_t(tokens[i : i + bs])
        h = None
        if hooks:
            h = {k: (f(i, i + bs) if getattr(f, "batched", False) else f) for k, f in hooks.items()}
        lg, rs = model(tk, hooks=h, return_resid=True)
        logits.append(lg[:, pos, : tasks.N_DIGITS])
        if keep_resid:
            res.append(torch.stack([r[:, pos] for r in rs]))
    out = torch.cat(logits).numpy().astype(np.float64)
    if keep_resid:
        return out, torch.cat(res, dim=1).numpy()
    return out, None


def accuracy(model: Transformer, batch: tasks.Batch) -> float:
    lg, _ = run(model, batch.tokens, keep_resid=False)
    return float((lg.argmax(1) == batch.target).mean())


def train_task_model(cfg: ModelConfig, seed: int, lr: float, batch_size: int, max_steps: int,
                     eval_every: int, eval_batch: tasks.Batch, stop_acc: float | None = None,
                     window: tuple[float, float] = (0.0, 1.0), weight_decay: float = 0.0,
                     log=print):
    """Train on the 'train' split stream. If stop_acc is set, return the first checkpoint whose
    eval accuracy is >= stop_acc; if that checkpoint is above window[1], fall back to the most
    recent earlier checkpoint inside the window (if any)."""
    seed_all(seed)
    model = Transformer(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    rng = np.random.default_rng(seed + 1000)
    history = []
    last_in_window = None
    t0 = time.time()
    for step in range(1, max_steps + 1):
        model.train()
        b = tasks.sample(rng, batch_size, "train")
        lg = model(to_t(b.tokens))[:, -1, : tasks.N_DIGITS]
        loss = F.cross_entropy(lg, to_t(b.target))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % eval_every == 0:
            acc = accuracy(model, eval_batch)
            history.append({"step": step, "loss": float(loss.detach()), "acc": acc})
            log(f"step {step:6d} loss {loss.item():.4f} eval acc {acc:.4f} ({time.time()-t0:.0f}s)")
            if window[0] <= acc <= window[1]:
                last_in_window = (step, acc, copy.deepcopy(model.state_dict()))
            if stop_acc is not None and acc >= stop_acc:
                if acc > window[1] and last_in_window is not None:
                    model.load_state_dict(last_in_window[2])
                    return model, {"stop_step": last_in_window[0], "stop_acc": last_in_window[1],
                                   "history": history, "fallback": True}
                return model, {"stop_step": step, "stop_acc": acc, "history": history, "fallback": False}
    return model, {"stop_step": max_steps, "stop_acc": history[-1]["acc"] if history else None,
                   "history": history, "fallback": None}
