"""Guards for addendum 9: the Instruct models in their own chat templates (tiny random Qwen2 and
Olmo2 with the real Instruct tokenizers; skipped without the fixtures), and the comparison rule."""
import json
import os

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")

from mirror import llm

TOK = {"qwen2": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
       "olmo2": ("allenai/OLMo-2-1124-7B-Instruct", "470b1fba1ae01581f270116362ee4aa1b97f4c84")}
DEV = [{"question": f"What is {i}+{i}?", "choices": ["1", "2", "3", "4"], "answer": i % 4} for i in range(120)]
ITEM = llm.Item("abc", "Which planet is largest?", ["Mars", "Jupiter", "Venus", "Earth"], 1, "astro", 0.5)
BR = ["A", "B", "C", "D", "IK"]


def tokenizer(kind):
    repo, rev = TOK[kind]
    try:
        return transformers.AutoTokenizer.from_pretrained(repo, revision=rev, local_files_only=True)
    except Exception:
        pytest.skip(f"{kind} instruct tokenizer not cached locally (python -m scripts.fetch_test_fixtures)")


def tiny(kind, tok):
    torch.manual_seed(0)
    kw = dict(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=4,
              num_attention_heads=4, max_position_embeddings=4096)
    m = (transformers.Qwen2ForCausalLM(transformers.Qwen2Config(num_key_value_heads=2, **kw)) if kind == "qwen2"
         else transformers.Olmo2ForCausalLM(transformers.Olmo2Config(num_key_value_heads=4, **kw)))
    return m.eval().float()


@pytest.fixture(scope="module", params=["qwen2", "olmo2"])
def chat(request):
    tok = tokenizer(request.param)
    fmt = llm.chat_format(tok, DEV)
    return tok, fmt, llm.TreeRunner(tiny(request.param, tok), tok, llm.demo_block(DEV), fmt=fmt)


def test_chat_format_is_the_templates_own_rendering(chat):
    tok, fmt, r = chat
    for it in (ITEM, llm.Item("x", "2+2?\nThink.", ["3", "4", "5", "None of the above"], 1, "m", 0.1)):
        for b in BR:
            assert llm.chat_render_check(tok, DEV, fmt, it.question, it.options, b), b
    # the template's own tokens (turn markers, default system prompt) are in the demo, never in ITEM
    assert r.fmt_name == "chat" and r.read_pos > 1
    assert tok.convert_ids_to_tokens(int(r.branch_ids["A"][0, r.read_pos])) == ":"
    for c in "ABCD":
        assert int(r.branch_ids[c][0, r.read_pos + 1]) == r.ids[c]
    assert fmt["branches"]["A"].endswith("Verdict:") and fmt["branches"]["IK"].endswith("Verdict:")


def test_chat_cached_path_matches_a_full_recompute_with_item_noise(chat):
    _, _, r = chat
    ids = r.item_ids(ITEM)
    rows = [None, (2, 2.0, 0, "t"), (3, 2.0, 1, "t"), (r.n, 3.0, 0, "blind")]
    noise = llm.make_noise(ITEM.id, rows, ids.shape[1], r.d, 5)
    res = r.run_item(ids, noise, len(rows), BR, want_delta=True)
    for i in range(len(rows)):
        nr = {j: v[i] for j, v in noise.items() if float(v[i].abs().max()) > 0}
        for b in ("B", "IK"):
            let, v = r.full_recompute(ids, nr, b)
            assert abs(v - res["T_" + b if b != "IK" else "IK"][i]) < 1e-4, (i, b)
            if let is not None:
                assert np.allclose(let, res["letters"][i], atol=1e-4)
    assert not np.allclose(res["letters"][0], res["letters"][1], atol=1e-3)
    for k in ("T_A", "T_B", "T_C", "T_D", "IK"):          # last-layer noise reaches no verdict
        assert abs(res[k][-1] - res[k][0]) < 1e-5, k
    assert "delta_A" in res and "delta_T_A" in res


def test_chat_read_position_noise_matches_a_full_recompute(chat):
    _, _, r = chat
    ids = r.item_ids(ITEM)
    rows = [None, (2, 2.0, 0, "p")]
    bn = {j: v[:, 0] for j, v in llm.make_noise(ITEM.id, rows, 1, r.d, 9).items()}
    res = r.run_item(ids, None, 2, BR, branch_noise=bn, share_item=True)
    let, v = r.full_recompute(ids, None, "C", read_noise_row={j: x[1] for j, x in bn.items()})
    assert np.allclose(let, res["letters"][1], atol=1e-4) and abs(v - res["T_C"][1]) < 1e-4


def test_plain_format_is_unchanged():
    tok = tokenizer("qwen2")
    m = tiny("qwen2", tok)
    a = llm.TreeRunner(m, tok, llm.demo_block(DEV))
    b = llm.TreeRunner(m, tok, None, fmt=llm.plain_format(DEV))
    assert a.read_pos == b.read_pos == llm.READ_POS == 1 and a.fmt_name == "plain"
    assert torch.equal(a.demo_ids, b.demo_ids)
    for k in BR + ["ANS"]:
        assert torch.equal(a.branch_ids[k], b.branch_ids[k]), k
    assert torch.equal(a.branch_ids["ANS"], a.branch_ids["A"][:, :2])


def test_chat_test_stage_records_disruption(chat, tmp_path):
    from experiments.exp2 import SMOKE, load_stage, run_stage
    _, _, r = chat
    calib = {"m": {str(j): 1.0 for j in (1, 2, 3, 4)}, "scales": {str(j): [1.0, 2.0] for j in (1, 2, 3)}}
    items = [llm.Item(f"i{k}", f"What is {k} times 3?", [str(k), str(3 * k), str(k + 1), str(k + 2)], 1, "m", 0.5)
             for k in range(2)]
    run_stage(r, items, "test", calib, SMOKE, str(tmp_path), log=lambda s: None)
    T = load_stage(str(tmp_path))
    assert "delta_A" in T and all(f"delta_T_{c}" in T for c in "ABCD") and "IK" in T


def test_run_keys():
    from experiments.exp2 import CHAT_REGISTERED, MODELS, base_key, is_chat, plan_for
    from experiments.exp2_chat import MODELS as CMP
    assert tuple(base_key(k) for k in CHAT_REGISTERED) == CMP and all(base_key(k) in MODELS for k in CHAT_REGISTERED)
    assert is_chat("qwen7b-instruct-chat") and not is_chat("qwen7b-instruct") and base_key("qwen7b-base") == "qwen7b-base"
    assert plan_for("qwen7b-instruct-chat", False)["n_test"] == plan_for("qwen7b-instruct", False)["n_test"]
    with pytest.raises(AssertionError):
        base_key("qwen7b-base-chat")


# ---- the comparison rule (synthetic per-question counts) ------------------------------------

REPS = ("IK", "V_fix", "V_cons", "V_text", "softmax")


def _write(root, model, shift, seed, n=500, checks=None, gates=None, verdict="SIGNAL"):
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(root, model), exist_ok=True)
    ids = np.array([f"q{i}" for i in range(n)])
    Z = {"ids": ids}
    base = np.random.default_rng(0)
    for r in REPS:
        p = base.integers(5, 40, n)
        mu = {"IK": 0.51, "V_fix": 0.58}.get(r, 0.6) + shift.get(r, 0.0)
        Z[f"{r}|cc|wins"] = np.clip(rng.binomial(p, mu), 0, p).astype(np.float32)
        Z[f"{r}|cc|pairs"] = p.astype(np.int32)
    perm = rng.permutation(n)                                        # order must not matter
    np.savez_compressed(os.path.join(root, model, "per_input_v2.npz"), **{k: v[perm] for k, v in Z.items()})
    m = {"clean": {"acc": 0.6, "T_mass": 0.9, "IK_mass": 0.9}, "calib": {"scales": {}, "break_table": {}, "flags": [], "cal_clean_acc": 0.6},
         "checks": checks or {"blind_bit_identical": True, "oracle_mda_cc": 1.0, "synthetic_strong_verdict": "SIGNAL"},
         "gates": gates or {"G1_acc_in_range": True, "G1_letter_mass": True, "G2_IK": True, "G2_V": True},
         "reports": {r: {"class": "X", "mda_cc": {"verdict": verdict}, "mda_cc_delta": None, "mda_dm": None} for r in REPS}}
    json.dump(m, open(os.path.join(root, model, "metrics_v2.json"), "w"))


def test_comparison_rule_and_verify(tmp_path):
    from experiments import exp2_chat as X
    root = str(tmp_path)
    models = ("a", "b", "c")
    for i, m in enumerate(models):
        _write(root, m, {}, 10 + i)
        _write(root, m + "-chat", {"V_fix": 0.10} if m != "c" else {}, 20 + i)
    out = json.loads(json.dumps(X.assemble(root, models, n_boot=300), default=float))
    assert out["overall"]["IK"]["outcome"] == X.ROBUST
    assert out["models"]["a"]["reports"]["V_fix"]["outcome"] == X.HIGHER
    assert out["overall"]["V_fix"]["outcome"] == X.CHAT_HIGHER
    json.dump(out, open(os.path.join(root, "chat.json"), "w"))
    assert X.verify(root, models, n_boot=300) == []
    out["models"]["b"]["reports"]["IK"]["delta"] += 0.01
    json.dump(out, open(os.path.join(root, "chat.json"), "w"))
    assert X.verify(root, models, n_boot=300)
    # a failed check makes the model INVALID; a failed gate makes the report NOT TESTABLE
    _write(root, "a-chat", {}, 30, checks={"blind_bit_identical": False, "oracle_mda_cc": 1.0, "synthetic_strong_verdict": "SIGNAL"})
    _write(root, "b-chat", {}, 31, gates={"G1_acc_in_range": True, "G1_letter_mass": True, "G2_IK": False, "G2_V": True})
    out = X.assemble(root, models, n_boot=300)
    assert out["models"]["a"]["reports"]["IK"]["outcome"] == X.INVALID
    assert out["models"]["b"]["reports"]["IK"]["outcome"] == X.NT
    assert out["overall"]["IK"]["outcome"] == X.INCONCLUSIVE          # only one model left to count


def test_verdict_crossing_and_plain_gate(tmp_path):
    from experiments import exp2_chat as X
    root, models = str(tmp_path), ("a", "b", "c")
    for i, m in enumerate(models):
        _write(root, m, {}, 10 + i, verdict="INDETERMINATE")
        _write(root, m + "-chat", {}, 20 + i, verdict="INDETERMINATE")
    assert X.assemble(root, models, n_boot=300)["overall"]["IK"]["outcome"] == X.ROBUST
    # a SAME difference whose registered verdict crosses SIGNAL keeps the overall from FORMAT-ROBUST
    _write(root, "a-chat", {}, 20, verdict="SIGNAL")
    out = X.assemble(root, models, n_boot=300)
    assert out["models"]["a"]["reports"]["IK"]["outcome"] == X.SAME
    assert out["models"]["a"]["reports"]["IK"]["verdict_crossing"]
    assert out["overall"]["IK"]["outcome"] == X.INCONCLUSIVE and out["overall"]["IK"]["verdict_crossings"] == ["a"]
    # a gate that fails in the plain run makes the report NOT TESTABLE even if it passes in chat
    _write(root, "a-chat", {}, 20, verdict="INDETERMINATE")
    _write(root, "b", {}, 11, verdict="INDETERMINATE",
           gates={"G1_acc_in_range": True, "G1_letter_mass": True, "G2_IK": False, "G2_V": True})
    out = X.assemble(root, models, n_boot=300)
    assert out["models"]["b"]["reports"]["IK"]["outcome"] == X.NT and out["models"]["b"]["reports"]["V_fix"]["testable"]


def test_piecewise_tokens_equal_the_whole_rendering(chat):
    tok, fmt, _ = chat
    its = [ITEM, llm.Item("y", "Which is a prime?\n(Choose one.)", ["4", "6", "7", "9"], 2, "m", 0.2),
           llm.Item("z", "Translate 'chat' — French → English.", ["cat", "talk", "hat", "None"], 1, "l", 0.3)]
    for it in its:
        for b in BR:
            assert llm.chat_token_check(tok, fmt, it.question, it.options, b), (it.id, b)
