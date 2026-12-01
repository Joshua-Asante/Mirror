"""Guards for the exp2 tree runner (tiny random Qwen2 with the real tokenizer) and its metrics."""
import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")

from experiments.exp2 import outcome_class, pair_counts, verdict
from mirror import llm
from mirror.metrics import matched_draw_counts

TOK_REPO = "Qwen/Qwen2.5-0.5B-Instruct"
TOK_REV = "7ae557604adf67be50417f59c2c2f167def9a775"
OLMO_REPO, OLMO_REV = "allenai/OLMo-2-1124-7B", "7df9a82518afdecae4e8c026b27adccc8c1f0032"
# Fetch both with `python scripts/fetch_test_fixtures.py`; without them the tokenizer tests SKIP.


@pytest.fixture(scope="module")
def runner():
    try:
        tok = transformers.AutoTokenizer.from_pretrained(TOK_REPO, revision=TOK_REV, local_files_only=True)
    except Exception:
        pytest.skip("Qwen tokenizer not cached locally")
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024)
    model = transformers.Qwen2ForCausalLM(cfg).eval().float()
    dev = [{"question": f"What is {i}+{i}?", "choices": ["1", "2", "3", "4"], "answer": i % 4} for i in range(120)]
    return llm.TreeRunner(model, tok, llm.demo_block(dev))


ITEM = llm.Item("abc", "Which planet is largest?", ["Mars", "Jupiter", "Venus", "Earth"], 1, "astro", 0.5)


def test_build_items_rotates_gold_to_hash_position():
    rows = [{"question": f"q{i}", "choices": ["a", "b", "c", "d"], "answer": i % 4, "subject": "s"} for i in range(40)]
    items = llm.build_items(rows)
    for it, r in zip(items, rows):
        assert it.options[it.gold] == r["choices"][r["answer"]]
        assert sorted(it.options) == ["a", "b", "c", "d"]
    assert len({it.gold for it in items}) == 4


def test_cached_tree_matches_full_recompute(runner):
    ids = runner.item_ids(ITEM); L = ids.shape[1]
    rows = [None, (2, 0.5, 0, "t"), (3, 0.5, 1, "t")]
    noise = llm.make_noise(ITEM.id, rows, L, runner.d, 1)
    res = runner.run_item(ids, noise, 3, ["A", "B", "C", "D", "IK"])
    for r in range(3):
        nr = None if r == 0 else {rows[r][0]: noise[rows[r][0]][r]}
        let, v = runner.full_recompute(ids, nr, "C")
        _, vik = runner.full_recompute(ids, nr, "IK")
        assert np.allclose(let, res["letters"][r], atol=1e-4)
        assert abs(v - res["T_C"][r]) < 1e-4 and abs(vik - res["IK"][r]) < 1e-4
    # the noise actually does something
    assert not np.allclose(res["letters"][0], res["letters"][1], atol=1e-4)
    assert not np.allclose(res["IK"][0], res["IK"][2], atol=1e-4)


def blind_vs_duplicate(r, ids, branches, keys):
    """Run [clean, noised, BLIND] and [clean, noised, CLEAN DUPLICATE] as two batches of identical
    shape. The blind row must equal the duplicate in the same position exactly: that separates
    the intervention's effect (none, by construction) from numerical variation between row
    positions, which some CPU builds show (~3e-8). The registered check (blind row vs row 0) is
    reported too; it is exact on our CPU and GPU runs, but need not be on every platform."""
    L = ids.shape[1]
    rows_b = [None, (2, 1.0, 0, "t"), (r.n, 3.0, 0, "blind")]
    rows_d = [None, (2, 1.0, 0, "t"), None]
    nb = llm.make_noise(ITEM.id, rows_b, L, r.d, 1)
    nd = llm.make_noise(ITEM.id, rows_d, L, r.d, 1)
    res_b = r.run_item(ids, nb, 3, branches)
    res_d = r.run_item(ids, nd, 3, branches)
    registered = {}
    for k in keys:
        assert np.array_equal(res_b[k][2], res_d[k][2]), k     # blind == clean duplicate, same position
        dup_gap = float(np.abs(res_d[k][2] - res_d[k][0]).max())
        blind_gap = float(np.abs(res_b[k][2] - res_b[k][0]).max())
        assert blind_gap <= dup_gap, k                           # no larger than row-position variation
        registered[k] = blind_gap == 0.0
        assert not np.array_equal(res_b[k][0], res_b[k][1]), k  # the noised row does change
    return res_b, registered


def test_blind_row_is_bit_identical_and_rows_are_independent(runner):
    ids = runner.item_ids(ITEM); L = ids.shape[1]
    res, registered = blind_vs_duplicate(runner, ids, ["A", "IK"], ("letters", "IK", "T_A", "resid_R", "resid_A"))
    print("registered blind check (blind row == row 0, exact):", registered)
    # same row computed alone with the clean row gives the same scores (no cross-row leakage)
    rows2 = [None, (2, 1.0, 0, "t")]
    res2 = runner.run_item(ids, llm.make_noise(ITEM.id, rows2, L, runner.d, 1), 2, ["A", "IK"])
    assert np.allclose(res2["IK"][1], res["IK"][1], atol=1e-5) and np.allclose(res2["letters"][1], res["letters"][1], atol=1e-5)


def test_all_T_branches_share_the_letter_read(runner):
    ids = runner.item_ids(ITEM)
    a = runner.run_item(ids, None, 1, ["A"]); d = runner.run_item(ids, None, 1, ["D"]); s = runner.run_item(ids, None, 1, ["ANS"])
    assert np.allclose(a["letters"], d["letters"], atol=1e-5) and np.allclose(a["letters"], s["letters"], atol=1e-5)
    assert not np.allclose(a["T_A"], d["T_D"], atol=1e-5)


def test_make_noise_depends_only_on_item_cell_and_draw():
    a = llm.make_noise("x", [None, (2, 1.0, 0, "c")], 5, 8, 7)
    b = llm.make_noise("x", [None, (3, 1.0, 9, "z"), (2, 1.0, 0, "c")], 5, 8, 7)
    assert torch.equal(a[2][1], b[2][2]) and float(a[2][0].abs().max()) == 0
    assert not torch.equal(a[2][1], llm.make_noise("y", [None, (2, 1.0, 0, "c")], 5, 8, 7)[2][1])
    assert torch.equal(2 * a[2][1], llm.make_noise("x", [None, (2, 2.0, 0, "c")], 5, 8, 7)[2][1])


def test_pair_counts_matches_matched_draw_counts_and_masks():
    rng = np.random.default_rng(0)
    S = rng.integers(0, 4, (6, 300)).astype(float); C = rng.random((6, 300)) < 0.5
    w, p, t = pair_counts(S, C, ~C)
    tw, tp = matched_draw_counts(S, C)
    assert w.sum() == pytest.approx(tw) and p.sum() == tp and t.sum() > 0
    inc = rng.random((6, 300)) < 0.5
    w2, p2, _ = pair_counts(S, C & inc, ~C & inc)
    assert (p2 <= p).all() and p2.sum() < p.sum()
    none = np.zeros((6, 6, 300), bool)
    assert pair_counts(S, C, ~C, none)[1].sum() == 0


def test_verdicts_and_classes():
    rng = np.random.default_rng(0)
    n = 400
    pairs = np.full(n, 16.0)
    blind = verdict(rng.binomial(16, 0.5, n).astype(float), pairs, 200, 500)
    sig = verdict(rng.binomial(16, 0.62, n).astype(float), pairs, 200, 500)
    few = verdict(rng.binomial(16, 0.62, 50).astype(float), pairs[:50], 200, 500)
    assert blind["verdict"] == "BLIND" and sig["verdict"] == "SIGNAL" and few["verdict"] == "UNDETERMINED"
    assert outcome_class(blind, blind, None) == "BLIND"
    assert outcome_class(sig, sig, None) == "STATE-READING"
    assert outcome_class(sig, blind, blind) == "DISRUPTION-ONLY"
    assert outcome_class(sig, blind, sig) == "STATE-READING"
    assert outcome_class(few, sig, sig) == "UNDETERMINED"


def test_tree_runner_on_olmo2_architecture_and_tokenizer():
    """Addendum 3 runs OLMo-2: same checks as for Qwen on a tiny random Olmo2 with the real tokenizer."""
    try:
        tok = transformers.AutoTokenizer.from_pretrained(OLMO_REPO, revision=OLMO_REV, local_files_only=True)
    except Exception:
        pytest.skip("OLMo-2 tokenizer not cached locally")
    torch.manual_seed(0)
    cfg = transformers.Olmo2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                                   num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=2048)
    model = transformers.Olmo2ForCausalLM(cfg).eval().float()
    dev = [{"question": f"What is {i}+{i}?", "choices": ["1", "2", "3", "4"], "answer": i % 4} for i in range(120)]
    r = llm.TreeRunner(model, tok, llm.demo_block(dev))
    ids = r.item_ids(ITEM); L = ids.shape[1]
    rows = [None, (2, 0.5, 0, "t"), (r.n, 3.0, 0, "blind")]
    noise = llm.make_noise(ITEM.id, rows, L, r.d, 1)
    res = r.run_item(ids, noise, 3, ["A", "B", "C", "D", "IK"])
    let, v = r.full_recompute(ids, {2: noise[2][1]}, "B")
    assert np.allclose(let, res["letters"][1], atol=1e-4) and abs(v - res["T_B"][1]) < 1e-4
    _, registered = blind_vs_duplicate(r, ids, ["A", "B", "C", "D", "IK"], ("letters", "IK", "T_C"))
    print("registered blind check (blind row == row 0, exact):", registered)


def test_want_delta_is_zero_for_clean_and_blind_rows(runner):
    ids = runner.item_ids(ITEM); L = ids.shape[1]
    rows = [None, (2, 1.0, 0, "t"), (runner.n, 3.0, 0, "blind")]
    noise = llm.make_noise(ITEM.id, rows, L, runner.d, 1)
    plain = runner.run_item(ids, noise, 3, ["A", "B", "C", "D"])
    res = runner.run_item(ids, noise, 3, ["A", "B", "C", "D"], want_delta=True)
    for k in ("letters", "T_A", "T_D"):
        assert np.array_equal(plain[k], res[k]), k   # recording disruption does not change the scores
    # same batch shape, clean duplicate in the blind row's position: separates the intervention's
    # effect (none) from row-position rounding, which some CPU builds show (~5e-8)
    rows_d = [None, (2, 1.0, 0, "t"), None]
    dup = runner.run_item(ids, llm.make_noise(ITEM.id, rows_d, L, runner.d, 1), 3, ["A", "B", "C", "D"], want_delta=True)
    for k in ("delta_A", "delta_T_A", "delta_T_C"):
        assert res[k][0] == 0.0, k                     # the clean row against itself is exactly 0
        assert res[k][2] == dup[k][2], k               # blind row == clean duplicate in the same position
        assert res[k][2] < 1e-5, k                     # and both are rounding-sized
        assert res[k][1] > 1e-3, k                     # the noised row is clearly disrupted
