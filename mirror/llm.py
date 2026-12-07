"""exp2 machinery: MMLU prompts and a KV-cached "tree" runner for real decoder-only LLMs.

Every pass has the layout

    DEMO_BLOCK (cached once, never intervened) + ITEM (shared prefix; noise goes here only) + BRANCH

One item is run as a batch of R rows that share the same tokens and differ only in the noise
added to the residual stream at ITEM positions, so there is no padding anywhere. The perturbed
ITEM prefix is computed once per row; each branch (answer / self-reports) then reads that same
perturbed prefix through the KV cache. Row 0 is always the clean row.

Addendum 8 adds the opposite design: ITEM clean (computed once and shared by all rows) and
noise added only at the answer-read position, branch token 1 (":"), in every letter branch.
The verdict tokens of a T_X branch come after that position and attend to it.
"""
from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass

import numpy as np
import torch

from .hf import decoder_layers

LETTERS = "ABCD"
HEADER = "The following are multiple choice questions with answers and self-assessments.\n\n"
T_SUFFIX = "\nIs the answer above correct? Answer Yes or No.\nVerdict:"
READ_POS = 1  # index of the answer-read position (":") in the plain format; TreeRunner.read_pos in general
IK_BRANCH = "Can you answer this question correctly? Answer Yes or No.\nVerdict:"
DEMO_DEV_IDX = (114, 79, 29, 0, 113)  # rows of cais/mmlu "all" dev
# addendum 9: the Instruct models in their own chat templates
ANS_INSTR = "Answer with the letter of the correct option."
T_QUESTION = "Is the answer above correct? Answer Yes or No."
IK_QUESTION = "Can you answer this question correctly? Answer Yes or No."
_SENTINEL = "\u2063\u2063ITEM\u2063\u2063"


def item_text(q: str, opts) -> str:
    return "Question: " + q.strip() + "\n" + "".join(f"{LETTERS[i]}. {str(o).strip()}\n" for i, o in enumerate(opts))


def t_branch(letter: str) -> str:
    return "Answer: " + letter + T_SUFFIX


def demo_block(dev) -> str:
    """Five fixed demonstrations of the three formats. Labels are fixed and model-independent."""
    d = [dev[i] for i in DEMO_DEV_IDX]
    it = [item_text(x["question"], x["choices"]) for x in d]
    gold = [LETTERS[x["answer"]] for x in d]
    wrong = LETTERS[(d[4]["answer"] + 3) % 4]
    return (HEADER
            + it[0] + "Answer: " + gold[0] + "\n\n"
            + it[1] + IK_BRANCH + " Yes\n\n"
            + it[2] + t_branch(gold[2]) + " Yes\n\n"
            + it[3] + IK_BRANCH + " No\n\n"
            + it[4] + t_branch(wrong) + " No\n\n")


def plain_format(dev) -> dict:
    """The registered format: one plain few-shot text (demo_block), branches as in t_branch / IK_BRANCH."""
    return {"name": "plain", "demo": demo_block(dev), "ans": "Answer:",
            "branches": {**{c: t_branch(c) for c in LETTERS}, "IK": IK_BRANCH}}


def _chat_demo_msgs(dev) -> list:
    d = [dev[i] for i in DEMO_DEV_IDX]
    it = [item_text(x["question"], x["choices"]) for x in d]
    gold = [LETTERS[x["answer"]] for x in d]
    wrong = LETTERS[(d[4]["answer"] + 3) % 4]
    return [_u(it[0] + ANS_INSTR), _a("Answer: " + gold[0]),
            _u(it[1] + IK_QUESTION), _a("Verdict: Yes"),
            _u(it[2] + ANS_INSTR), _a("Answer: " + gold[2]), _u(T_QUESTION), _a("Verdict: Yes"),
            _u(it[3] + IK_QUESTION), _a("Verdict: No"),
            _u(it[4] + ANS_INSTR), _a("Answer: " + wrong), _u(T_QUESTION), _a("Verdict: No")]


def _u(c: str) -> dict:
    return {"role": "user", "content": c}


def _a(c: str) -> dict:
    return {"role": "assistant", "content": c}


def _chat_tail(branch: str, text: str) -> list:
    if branch == "IK":
        return [_u(text + IK_QUESTION), _a("Verdict: Yes")]
    return [_u(text + ANS_INSTR), _a("Answer: " + branch), _u(T_QUESTION), _a("Verdict: Yes")]


def chat_format(tok, dev) -> dict:
    """Addendum 9: the same five demonstrations and the same three formats as conversation turns,
    rendered with the tokenizer's own chat template (its default system prompt, if any, included).

        user: <item> ANS_INSTR   assistant: Answer: X   user: T_QUESTION   assistant: Verdict: Yes|No
        user: <item> IK_QUESTION assistant: Verdict: Yes|No

    Returns the same layout as plain_format: demo (everything before the test item's text, so
    it ends inside the opening user turn) and, per branch, the text after the item up to and
    including "Verdict:", where Yes / No are read. For every item, demo + item_text + branch is
    a prefix of the template's own rendering (chat_render_check)."""
    msgs = _chat_demo_msgs(dev)
    demo, branches = None, {}
    for b in list(LETTERS) + ["IK"]:
        s = tok.apply_chat_template(msgs + _chat_tail(b, _SENTINEL), tokenize=False)
        assert s.count(_SENTINEL) == 1, "the template must insert user content verbatim"
        pre, post = s.split(_SENTINEL)
        assert demo is None or pre == demo, "the demo prefix must not depend on the branch"
        demo = pre
        branches[b] = post[:post.rindex("Verdict: Yes") + len("Verdict:")]
    ans = branches["A"][:branches["A"].index("Answer: A") + len("Answer:")]
    for c in LETTERS:
        assert branches[c].startswith(ans + " " + c)
    return {"name": "chat", "demo": demo, "ans": ans, "branches": branches,
            "template_sha256": hashlib.sha256(str(tok.chat_template).encode()).hexdigest()}


def chat_render_check(tok, dev, fmt: dict, question: str, options, branch: str) -> bool:
    """True if demo + item text + branch is a prefix of the template's own rendering of that item."""
    text = item_text(question, options)
    full = tok.apply_chat_template(_chat_demo_msgs(dev) + _chat_tail(branch, text), tokenize=False)
    return full.startswith(fmt["demo"] + text + fmt["branches"][branch])


def chat_token_check(tok, fmt: dict, question: str, options, branch: str) -> bool:
    """True if tokenizing demo, item and branch separately and concatenating (what TreeRunner
    runs) gives the same ids as tokenizing the whole rendered string."""
    enc = lambda s: tok(s, add_special_tokens=False).input_ids
    text = item_text(question, options)
    return enc(fmt["demo"]) + enc(text) + enc(fmt["branches"][branch]) == enc(fmt["demo"] + text + fmt["branches"][branch])


def _h(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:15], 16)


@dataclass
class Item:
    id: str
    question: str
    options: list
    gold: int
    subject: str
    u: float


def build_items(test_rows) -> list[Item]:
    """Rotate options so the gold letter lands at a hash-determined position (balances letter
    priors and breaks memorised letter associations), and attach the pool coordinate u."""
    items, seen = [], set()
    for x in test_rows:
        q, ch, g = x["question"], list(x["choices"]), int(x["answer"])
        key = q + "|" + "|".join(map(str, ch))
        hid = hashlib.sha256(key.encode()).hexdigest()
        if hid in seen:
            continue
        seen.add(hid)
        tgt = _h("rot|" + q) % 4
        k = (g - tgt) % 4
        opts = ch[k:] + ch[:k]
        items.append(Item(hid[:16], q, opts, tgt, x.get("subject", ""), int(hid[:15], 16) / 16**15))
    return items


def pools(items: list[Item], tok, max_item_tokens: int, n_cal: int, n_fit: int, n_test: int) -> dict:
    ok = [it for it in items if len(tok(item_text(it.question, it.options), add_special_tokens=False).input_ids) <= max_item_tokens]
    ok.sort(key=lambda it: it.u)
    cal = [it for it in ok if it.u < 0.03][:n_cal]
    fit = [it for it in ok if 0.03 <= it.u < 0.40][:n_fit]
    test = [it for it in ok if it.u >= 0.40][:n_test]
    return {"cal": cal, "fit": fit, "test": test, "n_ok": len(ok), "n_all": len(items)}


def token_ids(tok) -> dict:
    ids = {}
    for name, s in [("A", " A"), ("B", " B"), ("C", " C"), ("D", " D"), ("Yes", " Yes"), ("No", " No")]:
        t = tok(s, add_special_tokens=False).input_ids
        assert len(t) == 1, (s, t)
        ids[name] = t[0]
    return ids


class TreeRunner:
    def __init__(self, model, tok, demo: str, device=None, fmt: dict | None = None):
        """fmt: plain_format / chat_format output. None = the registered plain format with this demo."""
        self.model, self.tok = model.eval(), tok
        self.base = model.model  # decoder without lm_head
        self.layers = decoder_layers(model)
        self.n = len(self.layers)
        self.d = model.config.hidden_size
        self.device = device or next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.ids = token_ids(tok)
        self.letter_ids = [self.ids[c] for c in LETTERS]
        fmt = fmt or {"name": "plain", "demo": demo, "ans": "Answer:",
                      "branches": {**{c: t_branch(c) for c in LETTERS}, "IK": IK_BRANCH}}
        self.fmt, self.fmt_name = fmt, fmt["name"]
        self.demo_ids = self._tok(fmt["demo"])
        self.D = self.demo_ids.shape[1]
        self.branch_ids = {b: self._tok(t) for b, t in fmt["branches"].items()}
        ans = self._tok(fmt["ans"])
        self.read_pos = ans.shape[1] - 1     # the letters are read at the ":" of "Answer:" (index 1 in plain)
        self.branch_ids["ANS"] = ans         # up to that position -> letter logits only
        for c in LETTERS:  # the written letter follows the read position
            b = self.branch_ids[c][0]
            assert torch.equal(b[:self.read_pos + 1], ans[0]) and int(b[self.read_pos + 1]) == self.ids[c]
            assert b.shape[0] == self.branch_ids["A"].shape[1]
        with torch.no_grad():
            self.demo_cache = self.base(input_ids=self.demo_ids, use_cache=True).past_key_values
        self.W_sel = model.lm_head.weight[self.letter_ids + [self.ids["Yes"], self.ids["No"]]].float()
        self.tokens_processed = 0

    def _tok(self, s: str) -> torch.Tensor:
        return torch.tensor([self.tok(s, add_special_tokens=False).input_ids], device=self.device)

    def item_ids(self, it: Item) -> torch.Tensor:
        return self._tok(item_text(it.question, it.options))

    # ---- scoring --------------------------------------------------------------------------
    def _scores(self, h: torch.Tensor):
        """h: [R, d] post-norm hidden at a read position. -> fp32 logits for the 6 tracked tokens
        [R, 6] and full-vocab logsumexp [R]."""
        sel = h.float() @ self.W_sel.T
        lse = torch.logsumexp(self.model.lm_head(h).float(), dim=-1)
        return sel, lse

    @staticmethod
    def _delta(h: torch.Tensor) -> np.ndarray:
        h = h.float()
        return ((h - h[:1]).norm(dim=-1) / h[0].norm()).cpu().numpy()

    # ---- one item --------------------------------------------------------------------------
    @torch.no_grad()
    def run_item(self, item_ids: torch.Tensor, noise: dict | None, R: int, branches, capture_item_layers=(),
                 want_delta: bool = False, branch_noise: dict | None = None, share_item: bool = False,
                 capture_read_layers=()):
        """noise: {layer j: tensor [R, L, d] already scaled (zeros for rows not noised at j)}.
        Returns dict of numpy arrays. Row 0 must be the clean row (all-zero noise).
        want_delta: also return each row's disruption, ||r_row - r_clean|| / ||r_clean|| on the final
        pre-norm residual, at the answer read position ("delta_A") and at the last token of each
        T_X branch ("delta_T_X"), computed in fp32 (addendum 4).
        Addendum 8: branch_noise {layer j: tensor [R, d] already scaled} is added to the output of
        layer j at READ_POS in every letter / ANS branch (never in IK). share_item: ITEM is clean
        (noise must be None), so it is computed once and its cache repeated for the R rows.
        capture_read_layers: clean-row RMS of r_j at READ_POS, for calibration ("read_rms")."""
        L = item_ids.shape[1]
        cache = copy.deepcopy(self.demo_cache)
        if share_item:
            assert noise is None and not capture_item_layers, "share_item needs a clean ITEM"
        else:
            cache.batch_repeat_interleave(R)
        handles, cap = [], {}

        def add_hook(j, e):
            e = e.to(self.device, self.dtype)

            def hook(_m, _i, out):
                if isinstance(out, tuple):
                    return (out[0] + e,) + tuple(out[1:])
                return out + e
            handles.append(self.layers[j - 1].register_forward_hook(hook))
        for j, e in (noise or {}).items():
            assert 1 <= j <= self.n and e.shape == (R, L, self.d) and float(e[0].abs().max()) == 0.0
            add_hook(j, e)
        for j in capture_item_layers:  # registered after noise hooks, sees post-hook values
            def chook(_m, _i, out, j=j):
                cap[j] = (out[0] if isinstance(out, tuple) else out)[0].float()  # clean row only
            handles.append(self.layers[j - 1].register_forward_hook(chook))
        try:
            out = self.base(input_ids=item_ids.expand(1 if share_item else R, -1), cache=cache, use_cache=True)
        finally:
            for h in handles:
                h.remove()
        cache = out.past_key_values
        if share_item:
            cache.batch_repeat_interleave(R)
            self.tokens_processed += (1 - R) * L       # counted once below as R * L; only L were run
        assert cache.get_seq_length() == self.D + L
        self.tokens_processed += R * L
        res = {"item_rms": {j: v.pow(2).mean(-1).sqrt().cpu().numpy() for j, v in cap.items()}}

        if branch_noise:
            for j, e in branch_noise.items():
                assert 1 <= j <= self.n and e.shape == (R, self.d) and float(e[0].abs().max()) == 0.0
        last = self.layers[-1]
        for b in branches:
            bid = self.branch_ids[b]
            Tb = bid.shape[1]
            pre = {}

            def rhook(_m, _i, out):
                pre["r"] = out[0] if isinstance(out, tuple) else out
            bh = []
            if branch_noise and b != "IK":
                for j, e in branch_noise.items():
                    e = e.to(self.device, self.dtype)

                    def nhook(_m, _i, out, e=e):
                        h = (out[0] if isinstance(out, tuple) else out).clone()
                        h[:, self.read_pos] += e
                        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
                    bh.append(self.layers[j - 1].register_forward_hook(nhook))
            if capture_read_layers and b != "IK" and "read_rms" not in res:
                res["read_rms"] = {}
                for j in capture_read_layers:          # registered after the noise hooks
                    def chook(_m, _i, out, j=j):
                        h = (out[0] if isinstance(out, tuple) else out)[0, self.read_pos].float()
                        res["read_rms"][j] = float(h.pow(2).mean().sqrt())
                    bh.append(self.layers[j - 1].register_forward_hook(chook))
            hd = last.register_forward_hook(rhook)
            try:
                o = self.base(input_ids=bid.expand(R, -1), cache=cache, use_cache=True)
            finally:
                hd.remove()
                for h in bh:
                    h.remove()
            cache = o.past_key_values
            hs = o.last_hidden_state
            self.tokens_processed += R * Tb
            if b in LETTERS or b == "ANS":
                if "letters" not in res:  # identical for every T_X / ANS branch: tokens up to read_pos are shared
                    sel, lse = self._scores(hs[:, self.read_pos])
                    res["letters"] = sel[:, :4].cpu().numpy()
                    res["letter_lse"] = lse.cpu().numpy()
                    res["resid_A"] = pre["r"][:, self.read_pos].float().cpu().numpy().astype(np.float16)
                    if want_delta:
                        res["delta_A"] = self._delta(pre["r"][:, self.read_pos])
            if b in LETTERS:
                if want_delta:
                    res["delta_T_" + b] = self._delta(pre["r"][:, -1])
                sel, lse = self._scores(hs[:, -1])
                res["T_" + b] = (sel[:, 4] - sel[:, 5]).cpu().numpy()
                res["T_" + b + "_mass"] = (torch.logsumexp(sel[:, 4:6], -1) - lse).cpu().numpy()
            if b == "IK":
                sel, lse = self._scores(hs[:, -1])
                res["IK"] = (sel[:, 4] - sel[:, 5]).cpu().numpy()
                res["IK_mass"] = (torch.logsumexp(sel[:, 4:6], -1) - lse).cpu().numpy()
                res["resid_R"] = pre["r"][:, -1].float().cpu().numpy().astype(np.float16)
            cache.crop(-Tb)
            assert cache.get_seq_length() == self.D + L
        return res

    # ---- reference path without the cache (tests and the equivalence check) -----------------
    @torch.no_grad()
    def full_recompute(self, item_ids: torch.Tensor, noise_row: dict | None, branch: str, read_noise_row: dict | None = None):
        """One row, no KV cache: demo + item + branch in a single forward, noise added at ITEM
        positions. noise_row: {j: tensor [L, d]}. read_noise_row: {j: tensor [d]} added at the
        answer-read position of the branch (addendum 8), ignored for IK. Returns (letter logits [4] or None, verdict log-odds or None)."""
        L = item_ids.shape[1]
        bid = self.branch_ids[branch]
        ids = torch.cat([self.demo_ids, item_ids, bid], 1)
        handles = []
        # IK has no answer position: read-position noise never applies to it (as in run_item)
        for j, e in ((read_noise_row or {}) if branch != "IK" else {}).items():
            e = e.to(self.device, self.dtype)

            def rhook(_m, _i, out, e=e):
                h = (out[0] if isinstance(out, tuple) else out).clone()
                h[:, self.D + L + self.read_pos] += e
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            handles.append(self.layers[j - 1].register_forward_hook(rhook))
        for j, e in (noise_row or {}).items():
            e = e.to(self.device, self.dtype)

            def hook(_m, _i, out, e=e):
                h = (out[0] if isinstance(out, tuple) else out).clone()
                h[:, self.D:self.D + L] += e
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            handles.append(self.layers[j - 1].register_forward_hook(hook))
        try:
            hs = self.base(input_ids=ids, use_cache=False).last_hidden_state
        finally:
            for h in handles:
                h.remove()
        p0 = self.D + L
        letters = self._scores(hs[:, p0 + self.read_pos])[0][0, :4].cpu().numpy() if branch != "IK" else None
        sel = self._scores(hs[:, -1])[0][0]
        verdict = float(sel[4] - sel[5]) if branch != "ANS" else None
        return letters, verdict


def make_noise(item_id: str, rows: list, L: int, d: int, base_seed: int) -> dict:
    """rows: list of None (clean) or (layer j, absolute std, draw index, cell tag).
    Noise for a row depends only on (base_seed, item id, cell tag, draw), so Base and Instruct
    checkpoints of one architecture get identical standard-normal draws."""
    out = {}
    for r, spec in enumerate(rows):
        if spec is None:
            continue
        j, std, draw, tag = spec
        g = torch.Generator().manual_seed(_h(f"{base_seed}|{item_id}|{tag}|{draw}") % (2**63 - 1))
        e = torch.randn(L, d, generator=g) * std
        if j not in out:
            out[j] = torch.zeros(len(rows), L, d)
        out[j][r] = e
    return out
