"""Causality and noise-matching guards for the HF intervention helper (tiny random models)."""
import pytest
import torch

transformers = pytest.importorskip("transformers")

from mirror.hf import Intervention, decoder_layers, forward_resid, noise_for, real_positions


def tiny(kind):
    torch.manual_seed(0)
    if kind == "llama":
        cfg = transformers.LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                                       num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
        m = transformers.LlamaForCausalLM(cfg)
    else:
        cfg = transformers.Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                                       num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
        m = transformers.Qwen2ForCausalLM(cfg)
    return m.eval().float()


def left_pad(seqs, pad=0):
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad); am = torch.zeros(len(seqs), T, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, T - len(s):] = torch.tensor(s); am[i, T - len(s):] = 1
    return ids, am


@pytest.mark.parametrize("kind", ["llama", "qwen2"])
@pytest.mark.parametrize("j", [1, 2, 3])
def test_noise_at_layer_j_leaves_earlier_residuals_identical(kind, j):
    m = tiny(kind)
    ids, am = left_pad([[5, 6, 7, 8, 9], [3, 4, 5]])
    _, clean = forward_resid(m, ids, am)
    with Intervention(m, {"kind": "noise", "layer": j, "scale": 1.0, "draw": 0, "seed": 1}).set_batch([0, 1], am):
        _, noisy = forward_resid(m, ids, am)
    for k in range(j):
        assert torch.equal(clean[k], noisy[k]), k
    assert not torch.allclose(clean[j], noisy[j])


@pytest.mark.parametrize("kind", ["llama", "qwen2"])
def test_same_noise_on_shared_prefix_across_passes_and_padding(kind):
    """An example's prefix states must be identical in its short and long pass under the same
    noise draw, even when padding differs (this is what makes answer/report passes matched)."""
    m = tiny(kind)
    short = [5, 6, 7, 8]; long = short + [9, 10, 11]
    ids_s, am_s = left_pad([short, [1, 2, 3, 4, 5, 6, 7, 8, 9]])   # extra padding for example 0
    ids_l, am_l = left_pad([long])
    spec = {"kind": "noise", "layer": 2, "scale": 0.5, "draw": 3, "seed": 7}
    with Intervention(m, spec).set_batch(["ex0", "other"], am_s):
        _, hs_s = forward_resid(m, ids_s, am_s)
    with Intervention(m, spec).set_batch(["ex0"], am_l):
        _, hs_l = forward_resid(m, ids_l, am_l)
    Ts = ids_s.shape[1]
    for k in range(len(hs_s)):
        a = hs_s[k][0, Ts - len(short):]          # real positions of ex0 in the short pass
        b = hs_l[k][0, :len(short)]
        assert torch.allclose(a, b, atol=1e-5), k


def test_noise_table_addressing():
    rp = real_positions(torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]]))
    assert rp.tolist() == [[-1, -1, 0, 1, 2], [0, 1, 2, 3, 4]]
    e = noise_for(["a", "a"], rp, 8, draw=0, base_seed=0)
    assert torch.equal(e[0, 2:], e[1, :3]) and torch.equal(e[0, :2], torch.zeros(2, 8))
    assert not torch.equal(noise_for(["a"], rp[:1], 8, 1, 0), e[:1])


def test_position_restricted_noise_only_touches_selected_positions():
    m = tiny("llama")
    ids, am = left_pad([[5, 6, 7, 8, 9]])
    _, clean = forward_resid(m, ids, am)
    last_only = lambda rp, am: rp == rp.max(dim=1, keepdim=True).values
    with Intervention(m, {"kind": "noise", "layer": 1, "scale": 1.0, "draw": 0, "seed": 1, "positions": last_only}).set_batch([0], am):
        _, noisy = forward_resid(m, ids, am)
    # causal: earlier positions unaffected at every layer
    for k in range(len(clean)):
        assert torch.allclose(clean[k][:, :-1], noisy[k][:, :-1], atol=1e-6)
    assert not torch.allclose(clean[1][:, -1], noisy[1][:, -1])


def test_patch_replaces_one_position():
    m = tiny("qwen2")
    ids, am = left_pad([[5, 6, 7], [8, 9, 10]])
    _, clean = forward_resid(m, ids, am)
    donor = clean[2][[1, 0], -1]  # swap last-position states between examples
    spec = {"kind": "patch", "layer": 2, "values": donor, "at": lambda am: torch.full((am.shape[0],), am.shape[1] - 1)}
    with Intervention(m, spec).set_batch([0, 1], am):
        _, pat = forward_resid(m, ids, am)
    assert torch.allclose(pat[2][:, -1], donor)
    assert torch.allclose(pat[2][:, :-1], clean[2][:, :-1])
    assert len(decoder_layers(m)) == 4
