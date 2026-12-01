"""A minimal pre-LN causal transformer with an explicit residual-stream API.

Residual indexing follows the exp0 prereg: r_0 is the embedding output and
r_n is the residual after the last block (block l maps r_l -> r_{l+1}).

Interventions are passed as a dict of hook name -> callable(tensor) -> tensor:

    "resid.{j}"  applied to r_j               [B, T, d]   (stored value is post-hook)
    "head.{l}"   per-head attention outputs   [B, H, T, d_head], before W_O, block l
    "attn.{l}"   attention output after W_O   [B, T, d], block l
    "mlp.{l}"    MLP output                   [B, T, d], block l
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

Hooks = dict[str, Callable[[torch.Tensor], torch.Tensor]]


@dataclass
class ModelConfig:
    vocab: int = 16
    n_out: int = 16
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 3
    d_mlp: int = 256
    max_len: int = 16
    pad_id: int = 12

    def to_dict(self):
        return asdict(self)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, idx: int):
        super().__init__()
        self.idx = idx
        self.h = cfg.n_heads
        self.dh = cfg.d_model // cfg.n_heads
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp_in = nn.Linear(cfg.d_model, cfg.d_mlp)
        self.mlp_out = nn.Linear(cfg.d_mlp, cfg.d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, hooks: Hooks) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=-1)
        q = q.view(B, T, self.h, self.dh).transpose(1, 2)
        k = k.view(B, T, self.h, self.dh).transpose(1, 2)
        v = v.view(B, T, self.h, self.dh).transpose(1, 2)
        att = (q @ k.transpose(-1, -2)) / self.dh**0.5
        att = att.masked_fill(~mask[:, None, :, :], float("-inf"))
        z = att.softmax(-1) @ v  # [B, H, T, dh]
        if (f := hooks.get(f"head.{self.idx}")) is not None:
            z = f(z)
        a = self.wo(z.transpose(1, 2).reshape(B, T, D))
        if (f := hooks.get(f"attn.{self.idx}")) is not None:
            a = f(a)
        x = x + a
        m = self.mlp_out(F.gelu(self.mlp_in(self.ln2(x))))
        if (f := hooks.get(f"mlp.{self.idx}")) is not None:
            m = f(m)
        return x + m


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab, cfg.d_model)
        self.pos = nn.Embedding(cfg.max_len, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.unembed = nn.Linear(cfg.d_model, cfg.n_out)

    @property
    def n_layers(self) -> int:
        return self.cfg.n_layers

    def attn_mask(self, tokens: torch.Tensor) -> torch.Tensor:
        B, T = tokens.shape
        causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=tokens.device))
        keys = (tokens != self.cfg.pad_id)[:, None, :]
        eye = torch.eye(T, dtype=torch.bool, device=tokens.device)
        return (causal[None] & keys) | eye[None]

    def forward(self, tokens: torch.Tensor, hooks: Hooks | None = None, return_resid: bool = False):
        hooks = hooks or {}
        B, T = tokens.shape
        mask = self.attn_mask(tokens)
        x = self.tok(tokens) + self.pos(torch.arange(T, device=tokens.device))[None]
        resid = []
        for j in range(self.n_layers + 1):
            if (f := hooks.get(f"resid.{j}")) is not None:
                x = f(x)
            if return_resid:
                resid.append(x)
            if j < self.n_layers:
                x = self.blocks[j](x, mask, hooks)
        logits = self.unembed(self.ln_f(x))
        return (logits, resid) if return_resid else logits


def save(model: Transformer, path: str, extra: dict | None = None):
    torch.save({"cfg": model.cfg.to_dict(), "state": model.state_dict(), "extra": extra or {}}, path)


def load(path: str) -> tuple[Transformer, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = Transformer(ModelConfig(**ck["cfg"]))
    m.load_state_dict(ck["state"])
    return m, ck.get("extra", {})
