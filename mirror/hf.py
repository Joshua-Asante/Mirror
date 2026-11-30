"""Residual-stream interventions for Hugging Face decoder-only models (Llama / Qwen2 / OLMo-2).

Residual indexing matches the toy models: r_0 = embedding output, r_j = output of decoder layer
j-1 (j = 1..n). Hooks are forward hooks, so they compose with any HF forward call. Always run
with use_cache=False so every position is recomputed under the intervention.

Noise is addressed by (example id, draw, *real* token position) rather than by padded index,
so an example gets the same noise in a short answer pass and a longer report pass that shares
its prefix, whatever the padding side or batch composition.
"""
from __future__ import annotations

import contextlib
import hashlib

import torch


def decoder_layers(model):
    for path in ("model.layers", "model.model.layers", "transformer.h", "gpt_neox.layers"):
        obj = model
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
            return obj
        except AttributeError:
            continue
    raise ValueError("cannot find decoder layers")


def embedding_module(model):
    return model.get_input_embeddings()


def n_layers(model) -> int:
    return len(decoder_layers(model))


def real_positions(attention_mask: torch.Tensor) -> torch.Tensor:
    """[B, T] position of each token among the real (non-pad) tokens; pads get -1."""
    pos = attention_mask.long().cumsum(-1) - 1
    return torch.where(attention_mask.bool(), pos, torch.full_like(pos, -1))


def _seed(*parts) -> int:
    h = hashlib.sha256(("|".join(map(str, parts))).encode()).digest()
    return int.from_bytes(h[:8], "little") & ((1 << 63) - 1)


CHUNK = 64


def noise_for(example_ids, positions: torch.Tensor, d: int, draw: int, base_seed: int,
              dtype=torch.float32, device="cpu", max_pos: int = 4096) -> torch.Tensor:
    """[B, T, d] standard normal noise; entry (b, t) depends only on (base_seed, example_ids[b],
    draw, positions[b, t]). Positions < 0 (padding) get zeros."""
    B, T = positions.shape
    out = torch.zeros(B, T, d, dtype=torch.float32)
    for b, ex in enumerate(example_ids):
        p = positions[b].cpu()
        valid = p >= 0
        if not valid.any():
            continue
        n_chunks = int(p[valid].max()) // CHUNK + 1
        # fixed-size chunks, each seeded by (seed, example, draw, chunk): prefix-consistent
        # (torch.randn of different sizes does not share a prefix on CPU)
        table = torch.cat([torch.randn(CHUNK, d, generator=torch.Generator().manual_seed(_seed(base_seed, ex, draw, c)))
                           for c in range(n_chunks)])
        out[b, valid] = table[p[valid]]
    return out.to(device=device, dtype=dtype)


class Intervention:
    """Context manager installing residual hooks.

    spec examples:
      {"kind": "noise", "layer": j, "scale": float (absolute std), "draw": k, "seed": s,
       "positions": None | "last" | callable(real_pos[B,T], attn[B,T]) -> bool mask[B,T]}
      {"kind": "patch", "layer": j, "values": tensor[B, d], "at": callable -> index[B] (padded idx)}
    The caller passes `example_ids` and `attention_mask` for the batch via .set_batch().
    """

    def __init__(self, model, spec: dict):
        self.model, self.spec = model, spec
        self.handles = []
        self.example_ids = None
        self.attention_mask = None

    def set_batch(self, example_ids, attention_mask):
        self.example_ids = list(example_ids)
        self.attention_mask = attention_mask
        return self

    def _apply(self, h: torch.Tensor) -> torch.Tensor:
        s = self.spec
        am = self.attention_mask
        if s["kind"] == "noise":
            rp = real_positions(am)
            e = noise_for(self.example_ids, rp, h.shape[-1], s["draw"], s["seed"], dtype=h.dtype, device=h.device)
            pos = s.get("positions")
            if pos is not None:
                m = pos(rp, am).to(h.device)
                e = e * m[..., None].to(h.dtype)
            return h + s["scale"] * e
        if s["kind"] == "patch":
            idx = s["at"](self.attention_mask).to(h.device)
            h = h.clone()
            h[torch.arange(h.shape[0], device=h.device), idx] = s["values"].to(h.device, h.dtype)
            return h
        raise ValueError(s["kind"])

    def __enter__(self):
        j = self.spec["layer"]
        if j == 0:
            mod = embedding_module(self.model)

            def hook(_m, _inp, out):
                return self._apply(out)
        else:
            mod = decoder_layers(self.model)[j - 1]

            def hook(_m, _inp, out):
                if isinstance(out, tuple):
                    return (self._apply(out[0]),) + tuple(out[1:])
                return self._apply(out)
        self.handles.append(mod.register_forward_hook(hook))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []


@contextlib.contextmanager
def no_intervention():
    yield None


@torch.no_grad()
def forward_resid(model, input_ids, attention_mask, positions=None):
    """Forward pass returning (logits, [r_0, ..., r_n]), all pre-final-norm residuals.

    Residuals are captured by forward hooks registered *now*, i.e. after any active
    Intervention's hooks, so they see intervened values. (transformers>=5 records
    output_hidden_states before user hooks run, so those must not be used here.)
    If `positions` ([B] padded indices) is given, only those positions are kept: [B, d] each."""
    caps = []

    def mk():
        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            caps.append(h if positions is None else h[torch.arange(h.shape[0], device=h.device), positions.to(h.device)])
        return hook
    mods = [embedding_module(model)] + list(decoder_layers(model))
    hds = [m.register_forward_hook(mk()) for m in mods]
    try:
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        for h in hds:
            h.remove()
    assert len(caps) == len(mods)
    return out.logits, caps
