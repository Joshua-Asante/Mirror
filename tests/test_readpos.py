"""Causality guards for addendum 8: noise at the answer-read position only, with ITEM clean
(tiny random Qwen2 and Olmo2 with the real tokenizers; skipped without the fixtures)."""
import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")

from mirror import llm

TOK = {"qwen2": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
       "olmo2": ("allenai/OLMo-2-1124-7B", "7df9a82518afdecae4e8c026b27adccc8c1f0032")}
ITEM = llm.Item("abc", "Which planet is largest?", ["Mars", "Jupiter", "Venus", "Earth"], 1, "astro", 0.5)
BR = ["A", "B", "C", "D", "IK"]


def make_runner(kind):
    repo, rev = TOK[kind]
    try:
        tok = transformers.AutoTokenizer.from_pretrained(repo, revision=rev, local_files_only=True)
    except Exception:
        pytest.skip(f"{kind} tokenizer not cached locally")
    torch.manual_seed(0)
    kw = dict(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=4,
              num_attention_heads=4, max_position_embeddings=2048)
    model = (transformers.Qwen2ForCausalLM(transformers.Qwen2Config(num_key_value_heads=2, **kw)) if kind == "qwen2"
             else transformers.Olmo2ForCausalLM(transformers.Olmo2Config(num_key_value_heads=4, **kw)))
    dev = [{"question": f"What is {i}+{i}?", "choices": ["1", "2", "3", "4"], "answer": i % 4} for i in range(120)]
    return llm.TreeRunner(model.eval().float(), tok, llm.demo_block(dev))


@pytest.fixture(scope="module", params=["qwen2", "olmo2"])
def runner(request):
    return make_runner(request.param)


def rows_and_noise(r, scale=2.0):
    rows = [None, (2, scale, 0, "p"), (3, scale, 1, "p"), (r.n, 3.0, 0, "blind")]
    bn = {j: v[:, 0] for j, v in llm.make_noise(ITEM.id, rows, 1, r.d, 9).items()}
    return rows, bn


def test_read_noise_matches_a_full_recompute(runner):
    ids = runner.item_ids(ITEM)
    rows, bn = rows_and_noise(runner)
    res = runner.run_item(ids, None, len(rows), BR, branch_noise=bn, share_item=True)
    for r in range(len(rows)):
        nr = {j: v[r] for j, v in bn.items() if float(v[r].abs().max()) > 0}
        for b in ("A", "C"):
            let, v = runner.full_recompute(ids, None, b, read_noise_row=nr)
            assert np.allclose(let, res["letters"][r], atol=1e-4) and abs(v - res["T_" + b][r]) < 1e-4, (r, b)
    assert not np.allclose(res["letters"][0], res["letters"][1], atol=1e-3)     # the noise does something
    assert not np.allclose(res["T_A"][0], res["T_A"][1], atol=1e-4)


def test_full_recompute_never_adds_read_noise_to_ik(runner):
    """IK has no answer position; the reference path must ignore read-position noise for it,
    as run_item does."""
    ids = runner.item_ids(ITEM)
    _, bn = rows_and_noise(runner)
    nr = {j: v[1] for j, v in bn.items() if float(v[1].abs().max()) > 0}
    assert nr
    _, v_clean = runner.full_recompute(ids, None, "IK")
    _, v_noisy = runner.full_recompute(ids, None, "IK", read_noise_row=nr)
    assert v_clean == v_noisy
    res = runner.run_item(ids, None, len(bn[next(iter(bn))]), BR, branch_noise=bn, share_item=True)
    assert abs(v_noisy - float(res["IK"][1])) < 1e-4


def test_shared_item_equals_per_row_item_when_clean(runner):
    ids = runner.item_ids(ITEM)
    a = runner.run_item(ids, None, 3, BR)
    b = runner.run_item(ids, None, 3, BR, share_item=True)
    for k in ("letters", "T_A", "T_D", "IK"):
        assert np.allclose(a[k], b[k], atol=1e-5), k


def test_read_noise_leaves_item_ik_and_earlier_positions_untouched(runner):
    """IK reads no answer position and gets no noise; the clean row is unchanged; and the
    residuals of ITEM and of branch token 0 are identical with and without the noise."""
    ids = runner.item_ids(ITEM)
    rows, bn = rows_and_noise(runner)
    clean = runner.run_item(ids, None, len(rows), BR, share_item=True)
    noisy = runner.run_item(ids, None, len(rows), BR, branch_noise=bn, share_item=True)
    assert np.array_equal(clean["IK"], noisy["IK"])
    for k in ("letters", "T_A", "T_B", "T_C", "T_D"):
        assert np.array_equal(clean[k][0], noisy[k][0]), k
    # residual stream of one full forward, captured at every layer, with noise at layer 2 at the read position
    L = ids.shape[1]
    full = torch.cat([runner.demo_ids, ids, runner.branch_ids["B"]], 1)
    p_read = runner.D + L + llm.READ_POS

    def resid(e):
        hs, hd = {}, []
        for j, layer in enumerate(runner.layers, 1):
            def h(_m, _i, out, j=j):
                x = out[0] if isinstance(out, tuple) else out
                if e is not None and j == 2:
                    x = x.clone(); x[:, p_read] += e
                    out = (x,) + tuple(out[1:]) if isinstance(out, tuple) else x
                hs[j] = (out[0] if isinstance(out, tuple) else out).detach().clone()
                return out
            hd.append(layer.register_forward_hook(h))
        try:
            with torch.no_grad():
                runner.base(input_ids=full, use_cache=False)
        finally:
            for x in hd:
                x.remove()
        return hs
    c, n = resid(None), resid(bn[2][1])
    for j in c:
        assert torch.equal(c[j][:, :p_read], n[j][:, :p_read]), j          # ITEM and branch token 0
    assert not torch.allclose(c[2][:, p_read], n[2][:, p_read])
    assert not torch.allclose(c[4][:, p_read + 3:], n[4][:, p_read + 3:])  # verdict tokens see it


def test_noise_after_the_last_layer_changes_letters_but_not_verdicts(runner):
    """Noise on the last layer's output at the read position reaches the letter logits but no
    later token, because keys and values come from layer inputs."""
    ids = runner.item_ids(ITEM)
    rows, bn = rows_and_noise(runner)
    res = runner.run_item(ids, None, len(rows), BR, branch_noise=bn, share_item=True, want_delta=True)
    blind = len(rows) - 1
    assert not np.allclose(res["letters"][blind], res["letters"][0], atol=1e-4)
    for b in "ABCD":
        assert abs(res["T_" + b][blind] - res["T_" + b][0]) < 1e-5, b
        assert res["delta_T_" + b][blind] < 1e-5 and res["delta_T_" + b][1] > 1e-4, b
    assert res["delta_A"][blind] > 1e-3


def test_read_rms_is_the_clean_row_at_the_read_position(runner):
    ids = runner.item_ids(ITEM)
    rows, bn = rows_and_noise(runner)
    res = runner.run_item(ids, None, len(rows), ["ANS"], branch_noise=bn, share_item=True, capture_read_layers=(1, 2, 3))
    plain = runner.run_item(ids, None, 1, ["ANS"], share_item=True, capture_read_layers=(1, 2, 3))
    assert set(res["read_rms"]) == {1, 2, 3}
    for j in (1, 2, 3):
        assert res["read_rms"][j] > 0 and abs(res["read_rms"][j] - plain["read_rms"][j]) < 1e-6


def test_testpos_pipeline_end_to_end(runner, tmp_path):
    """calibrate_pos -> run_stage("testpos") -> per-row arrays -> the addendum-8 analysis."""
    import os

    from experiments.exp2 import SMOKE, calibrate_pos, load_stage, run_stage
    from experiments.exp2_pos import ROW_KEYS, evaluate, rows_from_stage
    items = [llm.Item(f"it{i}", f"What is {i} times {i + 1}?", [str(i), str(i * (i + 1)), str(i + 7), str(2 * i + 3)],
                      1, "math", 0.5) for i in range(6)]
    out = str(tmp_path)
    calib = calibrate_pos(runner, items, SMOKE, out, smoke=True, log=lambda s: None)
    assert os.path.exists(os.path.join(out, "calib_pos.json")) and set(calib["scales"]) == {str(j) for j in calib["layers"]}
    for j in calib["layers"]:                     # one calibration pass per layer: 1 + grid x draws rows
        G = load_stage(os.path.join(out, f"cal_gridpos_j{j}"))
        assert G["letters"].shape[1] == 1 + len(calib["grid"]) * SMOKE["cal_draws"]
    run_stage(runner, items, "testpos", calib, SMOKE, os.path.join(out, "testpos"), log=lambda s: None)
    T = load_stage(os.path.join(out, "testpos"))
    R = 2 + 2 * len(calib["layers"]) * SMOKE["K"]
    assert T["letters"].shape == (6, R, 4) and all(k in T for k in ROW_KEYS)
    assert np.abs(T["T_A"][:, -1] - T["T_A"][:, 0]).max() < 1e-5          # the blind row reaches no verdict
    Z = rows_from_stage(T, {"it0"}, len(calib["layers"]), SMOKE["K"])
    res = evaluate(Z, SMOKE)
    assert res["n_excluded"] == 1 and res["checks"]["blind_row_max_abs_T_diff"] < 1e-5
    assert res["reports"]["V_fix"]["mda_cc"]["verdict"] in ("UNDETERMINED", "BLIND", "INDETERMINATE", "SIGNAL")
