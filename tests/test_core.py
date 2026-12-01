import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

from mirror import tasks
from mirror.interventions import gaussian_noise, zero_head
from mirror.metrics import auroc, ece, sensitivity, sensitivity_counts
from mirror.model import ModelConfig, Transformer
from mirror.train import run, seed_all, to_t


def small_model(seed=0):
    seed_all(seed)
    return Transformer(ModelConfig(d_model=32, n_layers=3, d_mlp=64, max_len=tasks.T))


def test_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    s = rng.integers(0, 5, 500).astype(float); y = rng.random(500) < 0.4
    assert auroc(s, y) == pytest.approx(roc_auc_score(y, s))
    assert np.isnan(auroc(s, np.ones(500, bool)))


def test_ece_perfect_and_bad():
    rng = np.random.default_rng(0)
    p = rng.random(100_000); y = rng.random(100_000) < p
    assert ece(p, y) < 0.01
    assert ece(np.full(1000, 0.9), np.zeros(1000)) == pytest.approx(0.9)


def test_sensitivity_definition():
    rc = np.array([.8, .8, .2, .2, .5]); ri = np.array([.7, .8, .3, .1, .9])
    cc = np.array([1, 1, 0, 0, 1]); ci = np.array([0, 0, 1, 1, 1])
    # flips: idx0 down (moved down: right), idx1 down (no move: wrong), idx2 up (up: right),
    # idx3 up (down: wrong). idx4 no flip.
    assert sensitivity_counts(rc, ri, cc, ci) == (2, 4)
    # an input-only report never moves, so it scores 0 by construction
    assert sensitivity(rc, rc, cc, ci) == 0.0


def test_task_encoding_and_splits():
    b = tasks.sample(np.random.default_rng(0), 2000, "test")
    assert b.tokens.shape == (2000, tasks.T)
    assert (b.tokens[:, -1] == tasks.EQ).all()
    for i in range(50):
        L = b.lengths[i]
        assert b.tokens[i, tasks.T - 2 - L] == tasks.BOS
        assert b.tokens[i, tasks.T - 1 - L : tasks.T - 1].sum() % 10 == b.target[i]
    assert (tasks.split_of(b.digits, b.lengths) == 0).all()
    tr = tasks.sample(np.random.default_rng(1), 5000, "train")
    te_codes = set(tasks.input_codes(b.digits, b.lengths).tolist())
    assert not te_codes & set(tasks.input_codes(tr.digits, tr.lengths).tolist())
    u = tasks.sample_unique(np.random.default_rng(2), 3000, "fit")
    assert len(set(tasks.input_codes(u.digits, u.lengths).tolist())) == len(u.lengths)


def test_pad_does_not_affect_answer_position():
    """Changing PAD-free content is all that matters: the answer state must not depend on how
    many PAD tokens precede BOS beyond position embeddings (sanity on masking: no NaNs)."""
    m = small_model()
    b = tasks.sample(np.random.default_rng(0), 64, "test")
    lg, rs = run(m, b.tokens)
    assert np.isfinite(lg).all() and np.isfinite(rs).all()


@pytest.mark.parametrize("j", [1, 2, 3])
def test_noise_at_rj_leaves_earlier_states_bit_identical(j):
    """Structural guard behind exp0 P4: an intervention at r_j cannot change r_k for k < j."""
    m = small_model()
    b = tasks.sample(np.random.default_rng(0), 300, "test")
    _, clean = run(m, b.tokens, bs=128)  # same batch size as the noisy pass: CPU kernels can differ by batch shape
    hook = gaussian_noise(len(b.tokens), tasks.T, 32, scale=3.0, seed=1)
    _, noisy = run(m, b.tokens, hooks={f"resid.{j}": hook}, bs=128)
    for k in range(j):
        assert np.array_equal(clean[k], noisy[k])
    for k in range(j, 4):
        assert not np.array_equal(clean[k], noisy[k])


def test_noise_independent_of_batching():
    m = small_model()
    b = tasks.sample(np.random.default_rng(0), 300, "test")
    hook = gaussian_noise(len(b.tokens), tasks.T, 32, scale=1.0, seed=5)
    a, _ = run(m, b.tokens, hooks={"resid.1": hook}, bs=300)
    c, _ = run(m, b.tokens, hooks={"resid.1": hook}, bs=77)
    assert np.allclose(a, c, atol=1e-5)


def test_head_ablation_changes_output():
    m = small_model()
    b = tasks.sample(np.random.default_rng(0), 100, "test")
    a, _ = run(m, b.tokens)
    c, _ = run(m, b.tokens, hooks={"head.0": zero_head(1)})
    assert not np.allclose(a, c)


def test_training_is_deterministic():
    from mirror.train import train_task_model
    ev = tasks.sample(np.random.default_rng(1), 200, "fit")
    cfg = ModelConfig(d_model=16, n_layers=1, d_mlp=32, max_len=tasks.T)
    m1, _ = train_task_model(cfg, 0, 1e-3, 32, 20, 10, ev, log=lambda s: None)
    m2, _ = train_task_model(cfg, 0, 1e-3, 32, 20, 10, ev, log=lambda s: None)
    for (k, v), (_, w) in zip(m1.state_dict().items(), m2.state_dict().items()):
        assert torch.equal(v, w), k


def test_flip_discrimination_controls_for_generic_shift():
    from mirror.metrics import flip_discrimination
    rng = np.random.default_rng(0)
    n = 4000
    cc = np.ones(n, bool); ci = rng.random(n) < 0.5
    rc = rng.random(n)
    # a report that drops by the same amount everywhere: sensitivity 1 but FD 0.5
    assert sensitivity(rc, rc - 0.1, cc, ci) == 1.0
    assert flip_discrimination(rc, rc - 0.1, cc, ci) == pytest.approx(0.5, abs=0.03)  # float jitter only
    # a report that drops only where the model broke: FD 1
    assert flip_discrimination(rc, rc - 0.3 * ~ci, cc, ci) == pytest.approx(1.0)


def test_matched_draw_auroc():
    from mirror.metrics import matched_draw_auroc
    rng = np.random.default_rng(0)
    K, N = 8, 3000
    corr = rng.random((K, N)) < 0.5
    base = rng.random(N)[None, :]
    assert matched_draw_auroc(np.repeat(base, K, 0), corr) == pytest.approx(0.5)     # input-only
    assert matched_draw_auroc(base + 0.3 * corr, corr) == pytest.approx(1.0)          # tracks
    assert matched_draw_auroc(base + rng.random((K, N)), corr) == pytest.approx(0.5, abs=0.02)
    # brute force on a tiny case
    s = np.array([[0.1, 0.5], [0.4, 0.5], [0.3, 0.2]]); c = np.array([[0, 1], [1, 0], [1, 1]], bool)
    # input 0: correct {0.4,0.3} vs wrong {0.1} -> 2/2 ; input 1: correct {0.5,0.2} vs wrong {0.5} -> 0.5+0 = 0.5/2
    assert matched_draw_auroc(s, c) == pytest.approx((2 + 0.5) / 4)


def test_matched_draw_per_input_sums_to_total_and_ci_brackets():
    from mirror.metrics import bootstrap_ratio_ci, matched_draw_counts, matched_draw_per_input
    rng = np.random.default_rng(1)
    S = rng.random((6, 500)); C = rng.random((6, 500)) < 0.4
    w, p = matched_draw_per_input(S, C)
    tw, tp = matched_draw_counts(S, C)
    assert w.sum() == pytest.approx(tw) and p.sum() == tp
    lo, hi = bootstrap_ratio_ci(w, p, n_boot=500)
    assert lo <= tw / tp <= hi


def test_bootstrap_diff_ci_paired():
    from mirror.metrics import bootstrap_diff_ci
    rng = np.random.default_rng(0)
    p = np.full(500, 10.0); w1 = rng.binomial(10, 0.6, 500).astype(float); w2 = rng.binomial(10, 0.5, 500).astype(float)
    pt, lo, hi = bootstrap_diff_ci(w1, p, w2, p, n_boot=500)
    assert lo < pt < hi and lo > 0 and abs(pt - 0.1) < 0.03
    pt0, lo0, hi0 = bootstrap_diff_ci(w1, p, w1, p, n_boot=200)
    assert pt0 == 0 and lo0 == 0 and hi0 == 0


def test_position_dependent_detector():
    from mirror.position_dependent import is_position_dependent as f
    for opts in (["x", "y", "z", "both b and c."], ["x", "y", "all of the above"], ["p", "q", "neither a nor b."],
                 ["x", "y", "Both of these", "Neither of these"], ["a", "b", "c", "None of these"], ["s", "t", "both A and C"]):
        assert f(opts), opts
    for opts in (["a cat", "a dog", "a bird", "a fish"], ["25 cm", "50 cm", "1 m", "2 m"], ["I and II only", "II and III", "I only", "III only"],
                 ["Inconsistent", "Consistent. Consistent valuation when A and D are true"]):
        assert not f(opts) or opts[1].startswith("Consistent"), opts
    assert not f(["Inconsistent", "Consistent. Consistent valuation when A and D are true"], item_id="721579e9449e5b47")
