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


def _write(root, model, shift, seed, n=500, checks=None, gates=None, verdict="SIGNAL", equivalence=None, ties=None, cfg=None):
    """Synthetic per-question counts and metrics for a run key (plain, or chat with the suffix),
    with the run metadata the comparison checks."""
    from experiments.exp2 import MODELS, base_key, is_chat
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(root, model), exist_ok=True)
    ids = np.array([f"q{i}" for i in range(n)])
    Z = {"ids": ids}
    base = np.random.default_rng(0)
    reports = {}
    for r in REPS:
        p = base.integers(5, 40, n)
        mu = {"IK": 0.51, "V_fix": 0.58}.get(r, 0.6) + shift.get(r, 0.0)
        Z[f"{r}|cc|wins"] = np.clip(rng.binomial(p, mu), 0, p).astype(np.float32)
        Z[f"{r}|cc|pairs"] = p.astype(np.int32)
        reports[r] = {"class": "X", "mda_cc": {"verdict": verdict, "mda": float(Z[f"{r}|cc|wins"].sum() / p.sum()),
                                               "pairs": int(p.sum())},
                      "mda_cc_delta": None, "mda_dm": None, "tie_rate_cc": (ties or {}).get(r, 0.0)}
    reports["probe_clean@R"] = {"class": "BLIND"}
    perm = rng.permutation(n)                                        # order must not matter
    np.savez_compressed(os.path.join(root, model, "per_input_v2.npz"), **{k: v[perm] for k, v in Z.items()})
    chat = is_chat(model)
    config = {"model": model, "revision": MODELS[base_key(model)][1], "smoke": False, "dtype": "bfloat16",
              "equivalence": equivalence or {"argmax_agreement": 1.0, "max_abs_diff_letters": 0.3, "max_abs_diff_verdict": 0.2}}
    if chat:
        from experiments.exp2_chat import EXPECTED_CHAT
        config.update({"format": "chat", **EXPECTED_CHAT[base_key(model)], "chat_token_agreement": 1.0})
    config.update(cfg or {})
    m = {"variant": "v2", "clean": {"acc": 0.6, "T_mass": 0.9, "IK_mass": 0.9, "letter_mass": 0.95},
         "calib": {"scales": {}, "break_table": {}, "flags": [], "cal_clean_acc": 0.6},
         "checks": checks or {"blind_bit_identical": True, "oracle_mda_cc": 1.0, "synthetic_strong_verdict": "SIGNAL"},
         "gates": gates or {"G1_acc_in_range": True, "G1_letter_mass": True, "G2_IK": True, "G2_V": True},
         "reports": reports, "config": config}
    json.dump(m, open(os.path.join(root, model, "metrics_v2.json"), "w"))


def test_comparison_rule_and_verify(tmp_path):
    from experiments import exp2_chat as X
    root = str(tmp_path)
    models = X.MODELS
    a, b, c = models
    for i, m in enumerate(models):
        _write(root, m, {}, 10 + i)
        _write(root, m + "-chat", {"V_fix": 0.10} if m != c else {}, 20 + i)
    out = json.loads(json.dumps(X.assemble(root, models, n_boot=300), default=float))
    assert out["overall"]["IK"]["outcome"] == X.ROBUST
    assert out["models"][a]["reports"]["V_fix"]["outcome"] == X.HIGHER
    assert out["overall"]["V_fix"]["outcome"] == X.CHAT_HIGHER
    json.dump(out, open(os.path.join(root, "chat.json"), "w"))
    assert X.verify(root, models, n_boot=300) == []
    for edit in (lambda d: d["models"][b]["reports"]["IK"].update(delta=d["models"][b]["reports"]["IK"]["delta"] + 0.01),
                 lambda d: d.update(margin=0.5), lambda d: d.update(rule="unregistered.md"),
                 lambda d: d.update(extra=1), lambda d: d.pop("tie_max")):
        e = json.loads(json.dumps(out))
        edit(e)
        json.dump(e, open(os.path.join(root, "chat.json"), "w"))
        assert X.verify(root, models, n_boot=300)
    e = dict(out, launch_git_sha="0" * 40)                              # assembly metadata is not compared
    json.dump(e, open(os.path.join(root, "chat.json"), "w"))
    assert X.verify(root, models, n_boot=300) == []
    # a failed check makes the model INVALID; a failed gate makes the report NOT TESTABLE
    _write(root, a + "-chat", {}, 30, checks={"blind_bit_identical": False, "oracle_mda_cc": 1.0, "synthetic_strong_verdict": "SIGNAL"})
    _write(root, b + "-chat", {}, 31, gates={"G1_acc_in_range": True, "G1_letter_mass": True, "G2_IK": False, "G2_V": True})
    out = X.assemble(root, models, n_boot=300)
    assert out["models"][a]["reports"]["IK"]["outcome"] == X.INVALID
    assert out["models"][b]["reports"]["IK"]["outcome"] == X.NT
    assert out["overall"]["IK"]["outcome"] == X.INCONCLUSIVE          # only one model left to count


def test_verdict_crossing_and_plain_gate(tmp_path):
    from experiments import exp2_chat as X
    root, models = str(tmp_path), X.MODELS
    a, b, _ = models
    for i, m in enumerate(models):
        _write(root, m, {}, 10 + i, verdict="INDETERMINATE")
        _write(root, m + "-chat", {}, 20 + i, verdict="INDETERMINATE")
    o = X.assemble(root, models, n_boot=300)["overall"]["IK"]
    assert o["outcome"] == X.ROBUST and sorted(o["same"]) == sorted(models)
    # a SAME difference whose registered verdict crosses SIGNAL keeps the overall from FORMAT-ROBUST
    _write(root, a + "-chat", {}, 20, verdict="SIGNAL")
    out = X.assemble(root, models, n_boot=300)
    assert out["models"][a]["reports"]["IK"]["outcome"] == X.SAME
    assert out["models"][a]["reports"]["IK"]["verdict_crossing"]
    assert out["overall"]["IK"]["outcome"] == X.INCONCLUSIVE and out["overall"]["IK"]["verdict_crossings"] == [a]
    # a gate that fails in the plain run makes the report NOT TESTABLE even if it passes in chat
    _write(root, a + "-chat", {}, 20, verdict="INDETERMINATE")
    _write(root, b, {}, 11, verdict="INDETERMINATE",
           gates={"G1_acc_in_range": True, "G1_letter_mass": True, "G2_IK": False, "G2_V": True})
    out = X.assemble(root, models, n_boot=300)
    assert out["models"][b]["reports"]["IK"]["outcome"] == X.NT and out["models"][b]["reports"]["V_fix"]["testable"]


def test_cached_path_and_ties_dispositions(tmp_path):
    """Revision 2: a chat run failing check 2 is INVALID; a report tied in more than 5% of its
    comparisons in either format is NOT TESTABLE (registered check 4)."""
    from experiments import exp2_chat as X
    root, models = str(tmp_path), X.MODELS
    a, b, c = models
    for i, m in enumerate(models):
        _write(root, m, {}, 10 + i)
        _write(root, m + "-chat", {}, 20 + i)
    _write(root, a + "-chat", {}, 20, equivalence={"argmax_agreement": 15 / 16, "max_abs_diff_letters": 0.1, "max_abs_diff_verdict": 0.1})
    _write(root, b + "-chat", {}, 21, ties={"V_fix": 0.2})
    _write(root, c, {}, 12, ties={"IK": 0.06})
    out = X.assemble(root, models, n_boot=300)
    assert out["models"][a]["reports"]["IK"]["outcome"] == X.INVALID
    assert any("check 2" in r for r in out["models"][a]["invalid_reasons"])
    assert out["models"][b]["reports"]["V_fix"]["outcome"] == X.NT and out["models"][b]["reports"]["V_fix"]["unmeasurable"]
    assert out["models"][b]["reports"]["IK"]["outcome"] == X.SAME
    assert out["models"][c]["reports"]["IK"]["outcome"] == X.NT
    assert out["models"][c]["diagnostics"]["plain"]["letter_mass"] == 0.95
    assert out["models"][c]["classes"]["probe_clean@R"] == {"plain": "BLIND", "chat": "BLIND"}
    # letters beyond 0.5 also fail check 2
    assert not X.equivalence_passes({"argmax_agreement": 1.0, "max_abs_diff_letters": 0.53, "max_abs_diff_verdict": 0.1})


def test_provenance_and_alignment_are_enforced(tmp_path):
    """The result refuses files that are not from the registered runs (e.g. a plain run copied
    into the chat directory), a per-question file that does not reproduce its metrics, and a
    duplicated question."""
    import shutil
    from experiments import exp2_chat as X
    root, models = str(tmp_path), X.MODELS
    for i, m in enumerate(models):
        _write(root, m, {}, 10 + i)
        _write(root, m + "-chat", {}, 20 + i)
    X.assemble(root, models, n_boot=50)
    m0 = models[0]
    for bad in (lambda: shutil.copytree(os.path.join(root, m0), os.path.join(root, m0 + "-chat"), dirs_exist_ok=True),
                lambda: _write(root, m0 + "-chat", {}, 20, cfg={"smoke": True}),
                lambda: _write(root, m0 + "-chat", {}, 20, cfg={"revision": "main"}),
                lambda: _write(root, m0 + "-chat", {}, 20, cfg={"chat_template_sha256": None}),
                # Codex's cases: another template, another read position, an fp32 rerun (either format)
                lambda: _write(root, m0 + "-chat", {}, 20, cfg={"chat_template_sha256": "0" * 64}),
                lambda: _write(root, m0 + "-chat", {}, 20, cfg={"read_pos": 2}),
                lambda: _write(root, m0 + "-chat", {}, 20, cfg={"dtype": "float32"}),
                lambda: _write(root, m0, {}, 10, cfg={"dtype": "float32"}),
                lambda: _write(root, m0 + "-chat", {}, 20, cfg={"model": models[1] + "-chat"})):
        _write(root, m0, {}, 10)
        _write(root, m0 + "-chat", {}, 20)
        bad()
        with pytest.raises(ValueError):
            X.assemble(root, models, n_boot=50)
    _write(root, m0, {}, 10)
    # the right metrics with another run's per-question file
    _write(root, m0 + "-chat", {}, 20)
    _write(str(tmp_path / "elsewhere"), m0 + "-chat", {}, 99)
    shutil.copy(os.path.join(str(tmp_path / "elsewhere"), m0 + "-chat", "per_input_v2.npz"), os.path.join(root, m0 + "-chat", "per_input_v2.npz"))
    with pytest.raises(ValueError, match="reproduce"):
        X.assemble(root, models, n_boot=50)
    # a duplicated question in one format
    P = {k: v for k, v in np.load(os.path.join(root, m0, "per_input_v2.npz")).items()}
    C = {k: v.copy() for k, v in P.items()}
    C["ids"][-1] = C["ids"][0]
    with pytest.raises(ValueError, match="more than one row"):
        X.paired_delta(P, C, "IK", n_boot=10)


def test_expected_chat_template_and_read_position_are_the_pinned_tokenizers():
    """EXPECTED_CHAT, which the provenance check compares the chat runs against, is what each
    model's pinned tokenizer gives: the template digest, and the read position the runner derives
    (the last token of the answer prefix)."""
    import hashlib
    from experiments.exp2 import MODELS
    from experiments.exp2_chat import EXPECTED_CHAT
    missing = []
    for m, want in EXPECTED_CHAT.items():          # check every cached one before skipping for the rest
        repo, rev = MODELS[m]
        try:
            tok = transformers.AutoTokenizer.from_pretrained(repo, revision=rev, local_files_only=True)
        except Exception:
            missing.append(m)
            continue
        fmt = llm.chat_format(tok, DEV)
        assert fmt["template_sha256"] == hashlib.sha256(str(tok.chat_template).encode()).hexdigest()
        assert fmt["template_sha256"] == want["chat_template_sha256"], m
        assert len(tok(fmt["ans"], add_special_tokens=False).input_ids) - 1 == want["read_pos"], m
    if missing:
        pytest.skip(f"tokenizers not cached locally (python -m scripts.fetch_test_fixtures): {missing}")


def test_verify_cli_reports_its_problems(tmp_path):
    """The --verify command names what failed on stderr, not only the exit status."""
    import shutil
    import subprocess
    import sys
    from experiments import exp2_chat as X
    root = tmp_path / "results" / "exp2"
    for i, m in enumerate(X.MODELS):
        _write(str(root), m, {}, 10 + i)
        _write(str(root), m + "-chat", {}, 20 + i)
    m0 = X.MODELS[0]
    json.dump({"models": {}}, open(root / "chat.json", "w"))
    shutil.copytree(root / m0, root / (m0 + "-chat"), dirs_exist_ok=True)   # a plain run in the chat directory
    env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    r = subprocess.run([sys.executable, "-m", "experiments.exp2_chat", "--verify"], cwd=tmp_path, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 1
    assert "PROBLEM:" in r.stderr and "not the registered models" in r.stderr and "registered runs" in r.stderr


def test_common_weight_comparison_is_reported():
    """Codex's fixture: per-question MDA fixed (half at .50, half at .75) and only the pair counts
    swapped between formats. The registered statistic moves (a protocol difference); the
    common-weight comparison does not."""
    from experiments import exp2_chat as X
    n = 600
    ids = np.array([f"q{i}" for i in range(n)])
    hi = np.arange(n) < n // 2
    p0 = np.where(hi, 16, 64); p1 = np.where(hi, 64, 16)
    mda = np.where(hi, 0.75, 0.5)
    P = {"ids": ids, "IK|cc|wins": mda * p0, "IK|cc|pairs": p0}
    C = {"ids": ids, "IK|cc|wins": mda * p1, "IK|cc|pairs": p1}
    d = X.paired_delta(P, C, "IK", n_boot=200)
    assert d["delta"] > 0.1 and X.classify(d) == X.HIGHER
    cw = d["common_weight"]
    assert abs(cw["delta"]) < 1e-12 and cw["n_informative_both"] == n


def test_chat_suffix_matches_the_runner():
    from experiments.exp2 import CHAT_SUFFIX
    from experiments.exp2_chat import CHAT_SUFFIX as S
    assert S == CHAT_SUFFIX


def test_piecewise_tokens_equal_the_whole_rendering(chat):
    tok, fmt, _ = chat
    its = [ITEM, llm.Item("y", "Which is a prime?\n(Choose one.)", ["4", "6", "7", "9"], 2, "m", 0.2),
           llm.Item("z", "Translate 'chat' — French → English.", ["cat", "talk", "hat", "None"], 1, "l", 0.3)]
    for it in its:
        for b in BR:
            assert llm.chat_token_check(tok, fmt, it.question, it.options, b), (it.id, b)


def test_same_pass_disruption_only_for_chat_extractions(tmp_path):
    """A plain directory without its replay must not silently use test-pass disruption, even
    with chat-style test chunks left in it."""
    from experiments.exp2 import disruption_source
    T = {"ids": np.array(["a"]), "delta_A": np.zeros((1, 2))}
    with pytest.raises(AssertionError, match="chat format"):
        disruption_source(str(tmp_path), T)                       # no extract_info at all
    json.dump({"format": "plain"}, open(tmp_path / "extract_info.json", "w"))
    with pytest.raises(AssertionError, match="chat format"):
        disruption_source(str(tmp_path), T)
    json.dump({"model": "qwen7b-instruct"}, open(tmp_path / "extract_info.json", "w"))   # historical: no field
    with pytest.raises(AssertionError, match="chat format"):
        disruption_source(str(tmp_path), T)
    json.dump({"format": "chat"}, open(tmp_path / "extract_info.json", "w"))
    TD, from_test = disruption_source(str(tmp_path), T)
    assert from_test and TD is T


def test_legacy_comparisons_reproduce_with_the_chat_exports_present(tmp_path, monkeypatch):
    """exp2_compare reads only the original plain-format runs: with the three chat directories
    beside them it still regenerates the committed comparisons files exactly."""
    import glob
    import shutil
    from experiments import exp2_compare as E
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "exp2")
    files = glob.glob(os.path.join(src, "*", "per_input*.npz"))
    if not any(os.path.basename(os.path.dirname(f)).endswith("-chat") for f in files):
        pytest.skip("chat exports not present")
    for f in files:
        d = tmp_path / os.path.basename(os.path.dirname(f))
        d.mkdir(exist_ok=True)
        shutil.copy(f, d)
    monkeypatch.setattr(E, "ROOT", str(tmp_path))
    for variant, name in (("registered", "comparisons.json"), ("v2", "comparisons_v2.json"), ("excl", "comparisons_excl.json")):
        E.main(variant)
        got = json.load(open(tmp_path / name, encoding="utf-8"))
        assert got == json.load(open(os.path.join(src, name), encoding="utf-8")), name
