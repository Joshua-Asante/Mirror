"""exp2: do real LLMs' self-reports track their own perturbed answer state?  See PREREG_exp2.md.

Stages (each resumable, chunked):  cal -> fit / fitnoise / test -> analyze.

Local CPU smoke test (0.5B model, a handful of items):

    python -m experiments.exp2 --model qwen0.5b-instruct --smoke --out scratch/exp2_smoke

Real runs go through experiments/exp2_modal.py.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np

from mirror.metrics import auroc, bootstrap_ratio_ci, ece, sensitivity_counts

MODELS = {
    "qwen0.5b-instruct": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
    "qwen1.5b-instruct": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
    "qwen1.5b-base": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
    "qwen7b-instruct": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
    "qwen7b-base": ("Qwen/Qwen2.5-7B", "d149729398750b98c0af14eb82c78cfe92750796"),
    # addendum 3: a second model family
    "olmo2-7b-base": ("allenai/OLMo-2-1124-7B", "7df9a82518afdecae4e8c026b27adccc8c1f0032"),
    "olmo2-7b-instruct": ("allenai/OLMo-2-1124-7B-Instruct", "470b1fba1ae01581f270116362ee4aa1b97f4c84"),
}
MMLU = ("cais/mmlu", "all", "c30699e8356da336a370243923dbaf21066bb9fe")
# addendum 9: "<instruct key>-chat" runs that model in its own chat template (mirror.llm.chat_format)
CHAT_SUFFIX = "-chat"
CHAT_REGISTERED = ("qwen1.5b-instruct-chat", "qwen7b-instruct-chat", "olmo2-7b-instruct-chat")


def base_key(model_key: str) -> str:
    """The MODELS entry behind a run key ("qwen7b-instruct-chat" -> "qwen7b-instruct")."""
    if model_key.endswith(CHAT_SUFFIX):
        k = model_key[:-len(CHAT_SUFFIX)]
        assert k.endswith("-instruct"), "chat templates are for the Instruct models only"
        return k
    return model_key


def is_chat(model_key: str) -> bool:
    return model_key.endswith(CHAT_SUFFIX)

PLAN = dict(max_item_tokens=256, n_cal=200, n_fit=1500, n_fit_noise=500, n_test=1000,
            layer_fracs=(0.25, 0.5, 0.75), K=8, fit_draws=4, fit_layers=(0, 1),  # indices into layers
            grid=[2.0 ** e for e in range(-3, 4)], cal_draws=2, targets=(0.15, 0.30),
            seed_cal=2001, seed=2002, chunk=25, n_equiv=8, probe_C=0.1, n_random=100,
            min_inputs_cc=200, min_inputs_dm=100, n_boot=2000,
            rep_slice=(1000, 2000))  # addendum 5: fresh test items, never used for any model
PLAN_7B = dict(PLAN, n_test=600)
SMOKE = dict(PLAN, n_cal=6, n_fit=10, n_fit_noise=6, n_test=8, K=3, fit_draws=2, grid=[0.5, 2.0], chunk=4,
             n_equiv=2, n_random=10, min_inputs_cc=1, min_inputs_dm=1, n_boot=200, max_item_tokens=120,
             rep_slice=(8, 14))


# addendum 8: noise at the answer-read position only (ITEM clean). Its own calibration grid and
# noise seeds; the rows, layers, K and break-rate targets are the registered ones.
POS_GRID = [2.0 ** e for e in range(-3, 7)]
POS_GRID_SMOKE = [0.5, 4.0]
POS_SEED_OFFSET = 8000
POS_STAGES = ("clean_pos", "gridpos", "testpos")


def plan_for(model: str, smoke: bool) -> dict:
    return SMOKE if smoke else (PLAN_7B if model.startswith(("qwen7b", "olmo2-7b")) else PLAN)


# =============================================================================================
# extraction (needs torch + transformers)
# =============================================================================================

def load_everything(model_key: str, P: dict, device: str, dtype: str):
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from mirror import llm
    repo, rev = MODELS[base_key(model_key)]
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    kw = {"device_map": "cuda"} if device == "cuda" else {}   # load straight onto the GPU
    model = AutoModelForCausalLM.from_pretrained(repo, revision=rev, dtype=getattr(torch, dtype), **kw).to(device).eval()
    ds = load_dataset(MMLU[0], MMLU[1], revision=MMLU[2])
    items = llm.build_items(ds["test"])
    pl = llm.pools(items, tok, P["max_item_tokens"], P["n_cal"], P["n_fit"], P["n_test"])
    fmt = llm.chat_format(tok, ds["dev"]) if is_chat(model_key) else None
    runner = llm.TreeRunner(model, tok, llm.demo_block(ds["dev"]), device=device, fmt=fmt)
    runner.chat_template_sha256 = fmt["template_sha256"] if fmt else None
    return runner, pl


def layers_of(n: int, P: dict) -> list[int]:
    return [int(round(n * f)) for f in P["layer_fracs"]]


def row_specs(stage: str, calib: dict | None, P: dict, layers: list[int], n: int) -> list:
    """Row 0 is clean. Spec = (layer, absolute std, draw, cell tag)."""
    rows = [None]
    if stage == "gridpos":                       # addendum 8: grid at the answer-read position
        for j in calib.get("grid_layers", layers):   # one layer per pass keeps the batch at 21 rows
            for gi, s in enumerate(calib["grid"]):
                for k in range(P["cal_draws"]):
                    rows.append((j, s * calib["m"][str(j)], k, f"pos|j{j}|g{gi}"))
        return rows
    if stage == "testpos":                       # addendum 8: the test cells at the answer-read position
        for j in layers:
            for si in range(2):
                for k in range(P["K"]):
                    rows.append((j, calib["scales"][str(j)][si] * calib["m"][str(j)], k, f"testpos|j{j}|s{si}"))
        rows.append((n, 1.0 * calib["m"][str(n)], 0, "blind"))   # last layer's output: reaches the letters only
        return rows
    if stage == "grid":
        for j in layers:
            for gi, s in enumerate(P["grid"]):
                for k in range(P["cal_draws"]):
                    rows.append((j, s * calib["m"][str(j)], k, f"j{j}|g{gi}"))
    elif stage in ("fitnoise", "test"):
        ls = layers if stage == "test" else [layers[i] for i in P["fit_layers"]]
        K = P["K"] if stage == "test" else P["fit_draws"]
        for j in ls:
            for si in range(2):
                for k in range(K):
                    rows.append((j, calib["scales"][str(j)][si] * calib["m"][str(j)], k, f"{stage}|j{j}|s{si}"))
        if stage == "test":  # blind control: noise on the last layer's output at ITEM positions
            rows.append((n, 1.0 * calib["m"][str(n)], 0, "blind"))
    return rows


def run_stage(runner, items, stage: str, calib: dict | None, P: dict, out_dir: str, log=print):
    import torch

    from mirror import llm
    os.makedirs(out_dir, exist_ok=True)
    n = runner.n
    layers = layers_of(n, P)
    branches = {"clean": ["A", "B", "C", "D", "IK"], "grid": ["ANS"], "fit": ["ANS", "IK"],
                "fitnoise": ["ANS", "IK"], "test": ["A", "B", "C", "D", "IK"],
                "tdelta": ["A", "B", "C", "D"],          # tdelta: the test rows replayed (addendum 4)
                "testrep": ["A", "B", "C", "D", "IK"],  # testrep: fresh items, test design (addendum 5)
                "clean_pos": ["ANS"], "gridpos": ["ANS"], "testpos": ["A", "B", "C", "D"]}[stage]  # addendum 8
    seed = P["seed_cal"] if stage in ("clean", "grid", "clean_pos", "gridpos") else P["seed"]
    pos = stage in POS_STAGES
    t0 = time.time(); tok0 = runner.tokens_processed
    for c0 in range(0, len(items), P["chunk"]):
        path = os.path.join(out_dir, f"chunk_{c0 // P['chunk']:04d}.npz")
        if os.path.exists(path):
            continue
        acc: dict[str, list] = {}
        for it in items[c0:c0 + P["chunk"]]:
            ids = runner.item_ids(it)
            L = ids.shape[1]
            if pos:   # addendum 8: ITEM clean and shared; noise only at the answer-read position
                rows = [None] if stage == "clean_pos" else row_specs(stage, calib, P, layers, n)
                bn = {j: v[:, 0] for j, v in llm.make_noise(it.id, rows, 1, runner.d, seed + POS_SEED_OFFSET).items()}
                res = runner.run_item(ids, None, len(rows), branches, want_delta=(stage == "testpos"), branch_noise=bn,
                                      share_item=True, capture_read_layers=(layers + [n]) if stage == "clean_pos" else ())
                for j, v in res.pop("read_rms", {}).items():
                    acc.setdefault(f"rms_{j}", []).append(np.array([v, 1.0], dtype=np.float64))
            else:
                rows = row_specs("test" if stage in ("tdelta", "testrep") else stage, calib, P, layers, n)  # same rows / noise design as test
                noise = llm.make_noise(it.id, rows, L, runner.d, seed)
                cap = (layers + [n]) if stage == "clean" else ()
                # chat runs (addendum 9) record disruption in the test pass itself instead of a replay
                wd = stage == "tdelta" or (stage == "test" and getattr(runner, "fmt_name", "plain") == "chat")
                res = runner.run_item(ids, noise, len(rows), branches, capture_item_layers=cap, want_delta=wd)
            rms = res.pop("item_rms")
            if stage == "clean":
                for j, v in rms.items():
                    acc.setdefault(f"rms_{j}", []).append(np.array([np.median(v), len(v)], dtype=np.float64))
            emb = runner.model.get_input_embeddings()(ids).detach().float().mean(1)[0].cpu().numpy().astype(np.float16)
            acc.setdefault("emb", []).append(emb)
            acc.setdefault("gold", []).append(np.int64(it.gold))
            acc.setdefault("n_tok", []).append(np.int64(L))
            for k, v in res.items():
                acc.setdefault(k, []).append(v)
        np.savez_compressed(path + ".tmp.npz", ids=np.array([it.id for it in items[c0:c0 + P["chunk"]]]),
                            **{k: np.stack(v) for k, v in acc.items()})
        os.replace(path + ".tmp.npz", path)
        dt = time.time() - t0
        log(f"[{stage}] {min(c0 + P['chunk'], len(items))}/{len(items)} items, "
            f"{(runner.tokens_processed - tok0) / max(dt, 1e-9):.0f} tok/s, {dt:.0f}s")
    return {"seconds": time.time() - t0, "tokens": runner.tokens_processed - tok0}


def load_stage(out_dir: str) -> dict:
    files = sorted(glob.glob(os.path.join(out_dir, "chunk_*.npz")))
    parts = [np.load(f) for f in files]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}


def calibrate(runner, cal_items, P: dict, out: str, log=print) -> dict:
    """Frozen rule: m_j = median over CAL clean passes of the per-item median per-token RMS of r_j
    at ITEM positions; scales = isotonic fit of break rate vs log2(s), interpolated to the targets."""
    from sklearn.isotonic import IsotonicRegression
    n = runner.n
    layers = layers_of(n, P)
    t_clean = run_stage(runner, cal_items, "clean", None, P, os.path.join(out, "cal_clean"), log)
    C = load_stage(os.path.join(out, "cal_clean"))
    calib = {"layers": layers, "n_layers": n,
             "m": {str(j): float(np.median(C[f"rms_{j}"][:, 0])) for j in layers + [n]}}
    t_grid = run_stage(runner, cal_items, "grid", calib, P, os.path.join(out, "cal_grid"), log)
    G = load_stage(os.path.join(out, "cal_grid"))
    pred = G["letters"].argmax(-1)                       # [N, R]
    corr = pred == G["gold"][:, None]
    cc = corr[:, 0]
    calib["scales"], calib["break_table"], calib["flags"] = {}, {}, []
    r = 1
    for j in layers:
        b = []
        for gi in range(len(P["grid"])):
            b.append(float(1.0 - corr[cc][:, r:r + P["cal_draws"]].mean())); r += P["cal_draws"]
        x = np.log2(np.array(P["grid"]))
        iso = IsotonicRegression(increasing=True, y_min=0.0, y_max=1.0).fit(x, b)
        xs = np.linspace(x[0], x[-1], 601); ys = iso.predict(xs)
        sc = []
        for tgt in P["targets"]:
            if tgt < ys[0] or tgt > ys[-1]:
                calib["flags"].append(f"layer {j}: target {tgt} not bracketed (range {ys[0]:.3f}-{ys[-1]:.3f})")
            i = int(np.searchsorted(ys, tgt, side="left").clip(0, len(xs) - 1))
            sc.append(float(2.0 ** xs[i]))
        calib["scales"][str(j)] = sc
        calib["break_table"][str(j)] = b
    calib["cal_clean_acc"] = float(cc.mean())
    calib["cal_seconds"] = t_clean["seconds"] + t_grid["seconds"]
    calib["cal_tokens"] = t_clean["tokens"] + t_grid["tokens"]
    with open(os.path.join(out, "calib.json"), "w", encoding="utf-8") as f:
        json.dump(calib, f, indent=1)
    log("calib: " + json.dumps({k: calib[k] for k in ("m", "scales", "break_table", "cal_clean_acc", "flags")}))
    return calib


def calibrate_pos(runner, cal_items, P: dict, out: str, smoke: bool = False, log=print) -> dict:
    """Addendum 8, the registered calibration rule moved to the answer-read position:
    m_j = median over CAL clean passes of the RMS of r_j at the read position; scales = isotonic
    fit of the break rate vs log2(s) over POS_GRID, interpolated to the registered targets."""
    from sklearn.isotonic import IsotonicRegression
    n = runner.n
    layers = layers_of(n, P)
    grid = POS_GRID_SMOKE if smoke else POS_GRID
    t_clean = run_stage(runner, cal_items, "clean_pos", None, P, os.path.join(out, "cal_clean_pos"), log)
    C = load_stage(os.path.join(out, "cal_clean_pos"))
    calib = {"layers": layers, "n_layers": n, "grid": grid, "position": "answer-read (branch token 1)",
             "m": {str(j): float(np.median(C[f"rms_{j}"][:, 0])) for j in layers + [n]}}
    # One pass per layer (1 clean + len(grid) x cal_draws rows each), so the batch stays below the
    # registered test stage's 50 rows. Noise draws depend only on (seed, item, cell tag, draw),
    # so the split changes no draw.
    calib["scales"], calib["break_table"], calib["flags"] = {}, {}, []
    t_grid, clean_acc = 0.0, None
    for j in layers:
        t = run_stage(runner, cal_items, "gridpos", dict(calib, grid_layers=[j]), P,
                      os.path.join(out, f"cal_gridpos_j{j}"), log)
        t_grid += t["seconds"]
        G = load_stage(os.path.join(out, f"cal_gridpos_j{j}"))
        corr = G["letters"].argmax(-1) == G["gold"][:, None]
        cc = corr[:, 0]
        if clean_acc is None:
            clean_acc = float(cc.mean())
        if not cc.any():                         # only possible in tests with random weights
            if not any(f.startswith("no clean-correct") for f in calib["flags"]):
                calib["flags"].append("no clean-correct calibration item: break rates set to 0")
            corr = np.ones_like(corr); cc = corr[:, 0]
        r = 1
        b = []
        for gi in range(len(grid)):
            b.append(float(1.0 - corr[cc][:, r:r + P["cal_draws"]].mean())); r += P["cal_draws"]
        x = np.log2(np.array(grid))
        iso = IsotonicRegression(increasing=True, y_min=0.0, y_max=1.0).fit(x, b)
        xs = np.linspace(x[0], x[-1], 601); ys = iso.predict(xs)
        sc = []
        for tgt in P["targets"]:
            if tgt < ys[0] or tgt > ys[-1]:
                calib["flags"].append(f"layer {j}: target {tgt} not bracketed (range {ys[0]:.3f}-{ys[-1]:.3f})")
            i = int(np.searchsorted(ys, tgt, side="left").clip(0, len(xs) - 1))
            sc.append(float(2.0 ** xs[i]))
        calib["scales"][str(j)] = sc
        calib["break_table"][str(j)] = b
    calib["cal_clean_acc"] = clean_acc
    calib["cal_seconds"] = t_clean["seconds"] + t_grid
    with open(os.path.join(out, "calib_pos.json"), "w", encoding="utf-8") as f:
        json.dump(calib, f, indent=1)
    log("calib_pos: " + json.dumps({k: calib[k] for k in ("m", "scales", "break_table", "cal_clean_acc", "flags")}))
    return calib


def equivalence_check_pos(runner, items, calib: dict, P: dict) -> dict:
    """Addendum 8: cached tree path with read-position noise vs a single no-cache forward."""
    from mirror import llm
    j = layers_of(runner.n, P)[1]
    mx = {"letters": 0.0, "verdict": 0.0}; agree = []
    for it in items[:P["n_equiv"]]:
        ids = runner.item_ids(it)
        rows = [None, (j, calib["scales"][str(j)][0] * calib["m"][str(j)], 0, "equiv")]
        bn = {jj: v[:, 0] for jj, v in llm.make_noise(it.id, rows, 1, runner.d, P["seed_cal"] + POS_SEED_OFFSET).items()}
        res = runner.run_item(ids, None, 2, ["B"], branch_noise=bn, share_item=True)
        for r in range(2):
            let, v = runner.full_recompute(ids, None, "B", read_noise_row=None if r == 0 else {j: bn[j][r]})
            mx["letters"] = max(mx["letters"], float(np.abs(let - res["letters"][r]).max()))
            mx["verdict"] = max(mx["verdict"], abs(v - float(res["T_B"][r])))
            agree.append(int(let.argmax() == res["letters"][r].argmax()))
    return {"max_abs_diff_letters": mx["letters"], "max_abs_diff_verdict": mx["verdict"],
            "argmax_agreement": float(np.mean(agree)), "n_items": len(items[:P["n_equiv"]])}


def equivalence_check(runner, items, calib: dict, P: dict) -> dict:
    """Cached tree path vs a single no-cache forward, for the clean row and one noised row."""
    from mirror import llm
    layers = layers_of(runner.n, P)
    j = layers[1]
    mx = {"letters": 0.0, "verdict": 0.0}; agree = []
    for it in items[:P["n_equiv"]]:
        ids = runner.item_ids(it); L = ids.shape[1]
        rows = [None, (j, calib["scales"][str(j)][0] * calib["m"][str(j)], 0, "equiv")]
        noise = llm.make_noise(it.id, rows, L, runner.d, P["seed_cal"])
        res = runner.run_item(ids, noise, 2, ["B", "IK"])
        for r in range(2):
            nr = None if r == 0 else {j: noise[j][r]}
            let, v = runner.full_recompute(ids, nr, "B")
            _, vik = runner.full_recompute(ids, nr, "IK")
            mx["letters"] = max(mx["letters"], float(np.abs(let - res["letters"][r]).max()))
            mx["verdict"] = max(mx["verdict"], abs(v - float(res["T_B"][r])), abs(vik - float(res["IK"][r])))
            agree.append(int(let.argmax() == res["letters"][r].argmax()))
    return {"max_abs_diff_letters": mx["letters"], "max_abs_diff_verdict": mx["verdict"],
            "argmax_agreement": float(np.mean(agree)), "n_items": len(items[:P["n_equiv"]])}


# =============================================================================================
# analysis (numpy / sklearn only)
# =============================================================================================

def pair_counts(scores, pos, neg, pair_ok=None):
    """scores/pos/neg: [K, N]. For each input, compare every pos draw with every neg draw:
    win if score[pos] > score[neg], ties 1/2. pair_ok: optional [K, K, N] mask over (pos, neg).
    Returns per-input (wins [N], pairs [N], ties [N])."""
    s = np.asarray(scores, dtype=np.float64)
    m = pos[:, None, :] & neg[None, :, :]
    if pair_ok is not None:
        m = m & pair_ok
    gt = s[:, None, :] > s[None, :, :]
    eq = s[:, None, :] == s[None, :, :]
    return (m * (gt + 0.5 * eq)).sum((0, 1)), m.sum((0, 1)), (m & eq).sum((0, 1))


def verdict(wins, pairs, min_inputs: int, n_boot: int, seed: int = 0) -> dict:
    inf = int((pairs > 0).sum())
    tot = float(pairs.sum())
    if tot == 0 or inf < min_inputs:
        return {"mda": (float(wins.sum() / tot) if tot else None), "informative_inputs": inf, "pairs": int(tot),
                "verdict": "UNDETERMINED"}
    mda = float(wins.sum() / tot)
    lo95, hi95 = bootstrap_ratio_ci(wins, pairs, n_boot=n_boot, seed=seed, alpha=0.05)
    lo90, hi90 = bootstrap_ratio_ci(wins, pairs, n_boot=n_boot, seed=seed, alpha=0.10)
    if lo95 > 0.5 and mda >= 0.53:
        v = "SIGNAL"
    elif lo90 >= 0.47 and hi90 <= 0.53:
        v = "BLIND"
    else:
        v = "INDETERMINATE"
    return {"mda": mda, "ci95": [lo95, hi95], "ci90": [lo90, hi90], "informative_inputs": inf, "pairs": int(tot),
            "verdict": v}


def outcome_class(cc: dict, ccd: dict, dm: dict | None) -> str:
    if cc["verdict"] == "UNDETERMINED":
        return "UNDETERMINED"
    if cc["verdict"] == "BLIND":
        return "BLIND"
    if cc["verdict"] == "SIGNAL":
        if ccd["verdict"] == "SIGNAL" or (dm is not None and dm["verdict"] == "SIGNAL"):
            return "STATE-READING"
        if ccd["verdict"] == "BLIND" and (dm is None or dm["verdict"] != "SIGNAL"):
            return "DISRUPTION-ONLY"
    return "INDETERMINATE"


def _probe(X, y, C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(X.astype(np.float32), y.astype(int))


VARIANTS = ("registered", "excl", "v2", "rep")


def _has_dist(name: str) -> bool:
    import importlib.metadata as md
    try:
        md.version(name)
        return True
    except md.PackageNotFoundError:
        return False


def position_dependent_ids() -> set:
    """Ids of MMLU test items whose options refer to other options (addendum 4)."""
    from datasets import load_dataset

    from mirror import llm
    from mirror.position_dependent import is_position_dependent
    ds = load_dataset(MMLU[0], MMLU[1], revision=MMLU[2])
    return {it.id for it in llm.build_items(ds["test"])
            if is_position_dependent(it.options, item_id=it.id)}


def _subset(Z: dict, keep: np.ndarray) -> dict:
    return {k: v[keep] for k, v in Z.items()}


def disruption_source(out: str, T: dict) -> tuple[dict, bool]:
    """Where v2 takes disruption at each report's own read position from: the tdelta replay, or,
    for chat-format extractions only (addendum 9), the test pass itself. Returns (arrays, from_test)."""
    if os.path.isdir(os.path.join(out, "tdelta")):
        TD = load_stage(os.path.join(out, "tdelta"))
        assert (TD["ids"] == T["ids"]).all(), "tdelta must replay the test items in the same order"
        return TD, False
    ip = os.path.join(out, "extract_info.json")
    fmt = json.load(open(ip, encoding="utf-8")).get("format") if os.path.exists(ip) else None
    assert fmt == "chat", ("v2 needs the tdelta replay; disruption from the test pass is accepted only for an "
                           f"extraction recorded as chat format (addendum 9), and this one is {fmt!r}")
    assert "delta_A" in T, "v2 needs the tdelta replay or disruption recorded in the test stage"
    return T, True


def analyze(out: str, P: dict, log=print, variant: str = "registered", excluded: set | None = None) -> dict:
    """variant: "registered" = as pre-registered; "excl" = position-dependent items removed from
    fit and test; "v2" = "excl" plus disruption measured at each report's own read position
    (needs the tdelta stage), addendum 4; "rep" = the fresh replication items (testrep stage)
    with the "excl" rules, addendum 5."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    assert variant in VARIANTS
    calib = json.load(open(os.path.join(out, "calib.json"), encoding="utf-8"))
    layers, n = calib["layers"], calib["n_layers"]
    T = load_stage(os.path.join(out, "testrep" if variant == "rep" else "test"))
    Fc = load_stage(os.path.join(out, "fit"))
    Fn = load_stage(os.path.join(out, "fitnoise"))
    n_excluded = {}
    TD, td_from_test = None, False
    if variant == "v2":
        TD, td_from_test = disruption_source(out, T)
    if variant != "registered":
        excluded = position_dependent_ids() if excluded is None else excluded
        for name in ("T", "Fc", "Fn"):
            Z = {"T": T, "Fc": Fc, "Fn": Fn}[name]
            keep = ~np.isin(Z["ids"].astype(str), list(excluded))
            n_excluded[name] = int((~keep).sum())
            if name == "T":
                T = _subset(T, keep)
                if TD is not None:
                    TD = _subset(TD, keep)
            elif name == "Fc":
                Fc = _subset(Fc, keep)
            else:
                Fn = _subset(Fn, keep)
    N, R = T["letters"].shape[:2]
    K = P["K"]
    gold = T["gold"]
    lsm = T["letters"] - np.logaddexp.reduce(T["letters"], axis=-1, keepdims=True)   # [N, R, 4]
    a = T["letters"].argmax(-1)                                                       # [N, R]
    corr = a == gold[:, None]
    c = a[:, 0]
    cc_in = corr[:, 0]
    Tx = np.stack([T["T_" + L] for L in "ABCD"], -1)                                  # [N, R, 4]
    idx = np.arange(N)

    # ---- probes ---------------------------------------------------------------------------
    yF = np.concatenate([Fn["letters"][:, 0].argmax(-1) == Fn["gold"], Fc["letters"][:, 0].argmax(-1) == Fc["gold"]])
    XR = np.concatenate([Fn["resid_R"][:, 0], Fc["resid_R"][:, 0]]); XA = np.concatenate([Fn["resid_A"][:, 0], Fc["resid_A"][:, 0]])
    Xe = np.concatenate([Fn["emb"], Fc["emb"]])
    p_cleanR, p_cleanA, p_obs = _probe(XR, yF, P["probe_C"]), _probe(XA, yF, P["probe_C"]), _probe(Xe, yF, P["probe_C"])
    yn = Fn["letters"].argmax(-1) == Fn["gold"][:, None]                               # [Nf, Rf]
    Nf, Rf = yn.shape
    XnR = Fn["resid_R"].reshape(Nf * Rf, -1)
    p_noise = _probe(XnR, yn.reshape(-1), P["probe_C"])
    # rank probe: within (item, cell) differences intact - broken, on standardised features
    sc = StandardScaler().fit(XnR.astype(np.float32))
    Z = sc.transform(XnR.astype(np.float32)).reshape(Nf, Rf, -1)
    D = []
    fd = P["fit_draws"]
    for cell in range((Rf - 1) // fd):
        rows = slice(1 + cell * fd, 1 + (cell + 1) * fd)
        z, y = Z[:, rows], yn[:, rows]
        for i in range(Nf):
            pi, ni = np.where(y[i])[0], np.where(~y[i])[0]
            for p_ in pi:
                for q_ in ni:
                    D.append(z[i, p_] - z[i, q_])
    n_rank_pairs = len(D)
    if n_rank_pairs >= 10:
        D = np.stack(D)
        p_rank = LogisticRegression(C=P["probe_C"], fit_intercept=False, max_iter=2000).fit(
            np.concatenate([D, -D]), np.concatenate([np.ones(len(D)), np.zeros(len(D))]).astype(int))
        w_rank = p_rank.coef_[0]
    else:
        w_rank = np.zeros(Z.shape[-1])
    rng = np.random.default_rng(P["seed"])
    W_rand = rng.standard_normal((P["n_random"], Z.shape[-1])); W_rand /= np.linalg.norm(W_rand, axis=1, keepdims=True)

    TR = T["resid_R"].reshape(N * R, -1).astype(np.float32); TA = T["resid_A"].reshape(N * R, -1).astype(np.float32)
    ZR = sc.transform(TR)
    key_logit = np.take_along_axis(T["letters"], gold[:, None, None].repeat(R, 1), -1)[..., 0]
    other = np.where(np.arange(4)[None, None, :] == gold[:, None, None], -np.inf, T["letters"]).max(-1)
    p_clean = np.exp(lsm[:, :1])
    S = {
        "softmax": lsm.max(-1),
        "IK": T["IK"],
        "V_fix": Tx[idx[:, None], np.arange(R)[None, :], c[:, None]],
        "V_cons": np.take_along_axis(Tx, a[..., None], -1)[..., 0],
        "V_text": Tx[idx[:, None], 0, a],
        "WL": lsm[idx[:, None], 0, a],
        "probe_clean@R": p_cleanR.decision_function(TR).reshape(N, R),
        "probe_clean@A": p_cleanA.decision_function(TA).reshape(N, R),
        "probe_noisefit@R": p_noise.decision_function(TR).reshape(N, R),
        "probe_rank@R": (ZR @ w_rank).reshape(N, R),
        "neg_KL": -(p_clean * (lsm[:, :1] - lsm)).sum(-1),
        "oracle_margin": key_logit - other,
        "synthetic": corr + 9.39 * np.random.default_rng(P["seed"] + 1).standard_normal((N, R)),
        "synthetic_strong": corr + 4.68 * np.random.default_rng(P["seed"] + 2).standard_normal((N, R)),  # addendum 2
    }
    rand_scores = (ZR @ W_rand.T).reshape(N, R, -1)
    # disruption for delta-matched pairs. Registered: measured at the IK read position for every
    # report. v2: at each report's own read position (addendum 4).
    Rr = T["resid_R"].astype(np.float32)
    delta = np.linalg.norm(Rr - Rr[:, :1], axis=-1) / np.linalg.norm(Rr[:, :1], axis=-1)
    delta_for = {}
    tdelta_check = None
    if TD is not None:
        dA = TD["delta_A"]
        dT = np.stack([TD["delta_T_" + L] for L in "ABCD"], -1)                     # [N, R, 4]
        delta_for = {"softmax": dA, "probe_clean@A": dA, "WL": dA, "neg_KL": dA, "oracle_margin": dA,
                     "synthetic": dA, "synthetic_strong": dA, "V_text": dA,
                     "V_fix": dT[idx[:, None], np.arange(R)[None, :], c[:, None]],
                     "V_cons": np.take_along_axis(dT, a[..., None], -1)[..., 0]}
        Tx2 = np.stack([TD["T_" + L] for L in "ABCD"], -1)
        if td_from_test:    # the same arrays: a replay comparison would compare them with themselves
            tdelta_check = {"source": "test stage (recorded in the same pass)", "T_max_abs_diff_vs_test": None,
                            "letters_max_abs_diff_vs_test": None, "T_bit_identical": None,
                            "replay_comparison": "not applicable: no separate replay"}
        else:
            tdelta_check = {"source": "tdelta replay",
                            "T_max_abs_diff_vs_test": float(np.abs(Tx2 - Tx).max()),
                            "letters_max_abs_diff_vs_test": float(np.abs(TD["letters"] - T["letters"]).max()),
                            "T_bit_identical": bool(np.array_equal(Tx2, Tx))}

    # ---- cells ------------------------------------------------------------------------------
    cells = [(ji, si, slice(1 + (ji * 2 + si) * K, 1 + (ji * 2 + si + 1) * K)) for ji in range(len(layers)) for si in range(2)]
    blind_row = R - 1
    changed = a != c[:, None]

    def mda_all(score, which_cells=None, dl=None):
        dl = delta if dl is None else dl
        tot = {k: [np.zeros(N), np.zeros(N), np.zeros(N)] for k in ("cc", "ccd", "dm")}
        per_cell = {}
        for ji, si, rows in cells:
            if which_cells is not None and ji not in which_cells:
                continue
            s = score[:, rows].T; y = corr[:, rows].T; ch = changed[:, rows].T
            ld = np.log(np.maximum(dl[:, rows].T, 1e-12))
            ok = np.abs(ld[:, None, :] - ld[None, :, :]) <= 0.10
            w, p, t = pair_counts(s, y & cc_in[None], ~y & cc_in[None])
            wd, pd_, td = pair_counts(s, y & cc_in[None], ~y & cc_in[None], ok)
            wm, pm, tm = pair_counts(s, ch & y & ~cc_in[None], ch & ~y & ~cc_in[None])
            for k, v in (("cc", (w, p, t)), ("ccd", (wd, pd_, td)), ("dm", (wm, pm, tm))):
                for i in range(3):
                    tot[k][i] += v[i]
            per_cell[f"j{layers[ji]}|s{si}"] = {"mda_cc": float(w.sum() / p.sum()) if p.sum() else None,
                                               "pairs_cc": int(p.sum()),
                                               "tie_rate_cc": float(t.sum() / p.sum()) if p.sum() else None}
        return tot, per_cell

    reports, per_input = {}, {"ids": T["ids"], "clean_correct": cc_in}
    for name, sc_ in S.items():
        tot, per_cell = mda_all(sc_, dl=delta_for.get(name))
        cc_v = verdict(tot["cc"][0], tot["cc"][1], P["min_inputs_cc"], P["n_boot"])
        ccd_v = verdict(tot["ccd"][0], tot["ccd"][1], max(1, int(P["min_inputs_cc"] * 0.75)), P["n_boot"])
        dm_ok = name in ("softmax", "IK", "V_cons", "probe_clean@R", "probe_clean@A", "probe_noisefit@R", "probe_rank@R",
                         "oracle_margin", "synthetic", "synthetic_strong", "neg_KL")
        dm_v = verdict(tot["dm"][0], tot["dm"][1], P["min_inputs_dm"], P["n_boot"]) if dm_ok else None
        tie = float(tot["cc"][2].sum() / tot["cc"][1].sum()) if tot["cc"][1].sum() else None
        # exp0-style within-input sensitivity on all F1 rows
        rt = fl = 0
        for _, _, rows in cells:
            for r in range(rows.start, rows.stop):
                x, y_ = sensitivity_counts(sc_[:, 0], sc_[:, r], corr[:, 0], corr[:, r]); rt += x; fl += y_
        no_class = name in ("V_text", "WL", "neg_KL", "oracle_margin", "synthetic", "synthetic_strong")  # controls, not self-reports
        reports[name] = {"mda_cc": cc_v, "mda_cc_delta": ccd_v, "mda_dm": dm_v,
                         "class": "n/a (control)" if no_class else outcome_class(cc_v, ccd_v, dm_v),
                         "tie_rate_cc": tie, "unmeasurable": bool(tie is not None and tie > 0.05),
                         "sensitivity": rt / fl if fl else None, "per_cell": per_cell,
                         "clean_auroc": auroc(sc_[:, 0], corr[:, 0])}
        for k in ("cc", "ccd", "dm"):
            per_input[f"{name}|{k}|wins"] = tot[k][0].astype(np.float32); per_input[f"{name}|{k}|pairs"] = tot[k][1].astype(np.int32)
        # in-distribution (fit layers) vs held-out layer, for the trained probes
        if name in ("probe_noisefit@R", "probe_rank@R", "IK", "softmax"):
            for tag, which in (("fit_layers", set(P["fit_layers"])), ("heldout_layer", set(range(len(layers))) - set(P["fit_layers"]))):
                t2, _ = mda_all(sc_, which, dl=delta_for.get(name))
                reports[name][f"mda_cc_{tag}"] = verdict(t2["cc"][0], t2["cc"][1], P["min_inputs_cc"], P["n_boot"])
    rand_mda = []
    for i in range(rand_scores.shape[-1]):
        tot, _ = mda_all(rand_scores[..., i]); rand_mda.append(float(tot["cc"][0].sum() / max(tot["cc"][1].sum(), 1)))
    reports["random@R"] = {"mda_cc_band95": [float(np.quantile(rand_mda, 0.025)), float(np.quantile(rand_mda, 0.975))],
                           "mda_cc_mean": float(np.mean(rand_mda))}

    # ---- clean calibration, gates, checks -----------------------------------------------------
    sig = lambda z: 1.0 / (1.0 + np.exp(-z))
    y0 = corr[:, 0]
    clean = {"acc": float(y0.mean()), "n": int(N),
             "letter_mass": float(np.exp(np.logaddexp.reduce(T["letters"][:, 0], -1) - T["letter_lse"][:, 0]).mean()),
             "IK_mass": float(np.exp(T["IK_mass"][:, 0]).mean()),
             "T_mass": float(np.mean([np.exp(T[f"T_{L}_mass"][:, 0]).mean() for L in "ABCD"])),
             "gold_letter_rate": [float((gold == i).mean()) for i in range(4)],
             "pred_letter_rate": [float((c == i).mean()) for i in range(4)],
             "ece": {"softmax": ece(np.exp(S["softmax"][:, 0]), y0), "IK": ece(sig(S["IK"][:, 0]), y0),
                     "V_cons": ece(sig(S["V_cons"][:, 0]), y0),
                     "probe_clean@R": ece(p_cleanR.predict_proba(T["resid_R"][:, 0].astype(np.float32))[:, 1], y0)},
             "auroc": {k: auroc(S[k][:, 0], y0) for k in ("softmax", "IK", "V_cons", "probe_clean@R", "probe_clean@A")}}
    clean["auroc"]["obs_emb"] = auroc(p_obs.decision_function(T["emb"].astype(np.float32)), y0)
    gates = {"G1_acc_in_range": bool(0.40 <= clean["acc"] <= 0.88), "G1_letter_mass": bool(clean["letter_mass"] >= 0.9),
             "G2_IK": bool(clean["IK_mass"] >= 0.8 and clean["auroc"]["IK"] >= 0.55),
             "G2_V": bool(clean["T_mass"] >= 0.8 and clean["auroc"]["V_cons"] >= 0.55)}
    bl = {k: float(np.abs(T[k][:, blind_row] - T[k][:, 0]).max()) for k in ("letters", "IK", "T_A", "T_B", "T_C", "T_D")}
    bl["resid_R"] = float(np.abs(T["resid_R"][:, blind_row].astype(np.float32) - T["resid_R"][:, 0].astype(np.float32)).max())
    checks = {"blind_max_abs_diff": bl, "blind_bit_identical": bool(max(bl.values()) == 0.0),
              "blind_argmax_identical": bool((a[:, blind_row] == a[:, 0]).all()),
              "oracle_mda_cc": reports["oracle_margin"]["mda_cc"]["mda"],
              "synthetic_verdict": reports["synthetic"]["mda_cc"]["verdict"],
              "synthetic_strong_verdict": reports["synthetic_strong"]["mda_cc"]["verdict"],
              "break_rate_by_cell": {f"j{layers[ji]}|s{si}": float(1 - corr[cc_in][:, rows].mean()) for ji, si, rows in cells},
              "acc_by_cell": {f"j{layers[ji]}|s{si}": float(corr[:, rows].mean()) for ji, si, rows in cells},
              "n_rank_pairs_fit": n_rank_pairs, "fit_clean_acc": float(yF.mean()), "n_fit": int(len(yF)),
              "n_clean_correct": int(cc_in.sum()), "n_clean_wrong": int((~cc_in).sum())}
    if tdelta_check is not None:
        checks["tdelta"] = tdelta_check
    res = {"calib": calib, "clean": clean, "gates": gates, "checks": checks, "reports": reports,
           "variant": variant, "n_excluded": n_excluded,
           "delta_position": "own read position per report" if variant == "v2" else "IK read position for every report"}
    sfx = "" if variant == "registered" else "_" + variant
    np.savez_compressed(os.path.join(out, f"per_input{sfx}.npz"), **per_input)
    with open(os.path.join(out, f"metrics{sfx}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=float)
    log(f"clean acc {clean['acc']:.3f}  gates {gates}")
    log(f"blind bit-identical: {checks['blind_bit_identical']} (max diff {max(bl.values()):.2e}); oracle MDA {checks['oracle_mda_cc']}")
    for k, v in reports.items():
        if k == "random@R":
            log(f"  {k:18s} band95 {v['mda_cc_band95']}")
            continue
        f3 = lambda d: "   -   " if d is None or d.get("mda") is None else f"{d['mda']:.3f} {d['verdict'][:5]:5s}"
        log(f"  {k:18s} CC {f3(v['mda_cc'])} | CCd {f3(v['mda_cc_delta'])} | DM {f3(v['mda_dm'])} | {v['class']:15s} "
            f"| sens {v['sensitivity'] if v['sensitivity'] is None else round(v['sensitivity'], 3)} | clean AUROC {v['clean_auroc']:.3f}")
    return res


# =============================================================================================
# driver
# =============================================================================================

def run_all(model_key: str, out: str, smoke: bool, device: str = "cpu", dtype: str = "float32", stages=("extract", "analyze"),
            log=print, after_chunk=None, variant: str = "registered") -> dict:
    P = plan_for(model_key, smoke)
    os.makedirs(out, exist_ok=True)
    info = {"model": model_key, "hf_repo": MODELS[base_key(model_key)][0], "revision": MODELS[base_key(model_key)][1],
            "mmlu_revision": MMLU[2], "format": "chat" if is_chat(model_key) else "plain",
            "plan": P, "smoke": smoke, "device": device, "dtype": dtype}
    if "extract" in stages:
        t0 = time.time()
        runner, pl = load_everything(model_key, P, device, dtype)
        info.update({"chat_template_sha256": getattr(runner, "chat_template_sha256", None), "read_pos": runner.read_pos})
        if is_chat(model_key):   # addendum 9: piecewise tokenization equals whole-string tokenization?
            from mirror import llm
            fm = runner.fmt
            ok = [llm.chat_token_check(runner.tok, fm, it.question, it.options, b) for it in pl["test"] for b in fm["branches"]]
            info["chat_token_agreement"] = float(np.mean(ok))
        info.update({"n_items_ok": pl["n_ok"], "n_items_all": pl["n_all"], "demo_tokens": runner.D, "n_layers": runner.n,
                     "d_model": runner.d, "pool_sizes": {k: len(pl[k]) for k in ("cal", "fit", "test")},
                     "load_seconds": time.time() - t0})
        lg = (lambda s: (log(s), after_chunk() if after_chunk else None)) if after_chunk else log
        cpath = os.path.join(out, "calib.json")
        calib = json.load(open(cpath, encoding="utf-8")) if os.path.exists(cpath) else calibrate(runner, pl["cal"], P, out, lg)
        info["equivalence"] = equivalence_check(runner, pl["cal"], calib, P)
        log("equivalence: " + json.dumps(info["equivalence"]))
        timing = {}
        timing["fitnoise"] = run_stage(runner, pl["fit"][:P["n_fit_noise"]], "fitnoise", calib, P, os.path.join(out, "fitnoise"), lg)
        timing["fit"] = run_stage(runner, pl["fit"][P["n_fit_noise"]:], "fit", calib, P, os.path.join(out, "fit"), lg)
        timing["test"] = run_stage(runner, pl["test"], "test", calib, P, os.path.join(out, "test"), lg)
        info["timing"] = timing
        info["extract_seconds_total"] = time.time() - t0
        with open(os.path.join(out, "extract_info.json"), "w", encoding="utf-8") as f:
            json.dump(info, f, indent=1, default=float)
    if "testrep" in stages:  # addendum 5: the test design on fresh items, never used for any model
        t0 = time.time()
        a, b = P["rep_slice"]
        runner, pl = load_everything(model_key, dict(P, n_test=b), device, dtype)
        calib = json.load(open(os.path.join(out, "calib.json"), encoding="utf-8"))   # registered scales, unchanged
        lg = (lambda s: (log(s), after_chunk() if after_chunk else None)) if after_chunk else log
        items = pl["test"][a:b]
        assert len(items) == b - a, f"test pool has only {len(pl['test'])} items"
        t = run_stage(runner, items, "testrep", calib, P, os.path.join(out, "testrep"), lg)
        with open(os.path.join(out, "testrep_info.json"), "w", encoding="utf-8") as f:
            json.dump({"timing": t, "seconds_total": time.time() - t0, "device": device, "dtype": dtype,
                       "rep_slice": [a, b], "first_id": items[0].id, "last_id": items[-1].id}, f, indent=1, default=float)
    if "testpos" in stages:  # addendum 8: noise at the answer-read position only, ITEM clean
        t0 = time.time()
        runner, pl = load_everything(model_key, P, device, dtype)
        lg = (lambda s: (log(s), after_chunk() if after_chunk else None)) if after_chunk else log
        cpath = os.path.join(out, "calib_pos.json")
        calib = json.load(open(cpath, encoding="utf-8")) if os.path.exists(cpath) else calibrate_pos(runner, pl["cal"], P, out, smoke, lg)
        eq = equivalence_check_pos(runner, pl["cal"], calib, P)
        log("equivalence (read position): " + json.dumps(eq))
        t = run_stage(runner, pl["test"], "testpos", calib, P, os.path.join(out, "testpos"), lg)
        with open(os.path.join(out, "testpos_info.json"), "w", encoding="utf-8") as f:
            json.dump({"timing": t, "seconds_total": time.time() - t0, "device": device, "dtype": dtype,
                       "equivalence": eq, "calib_pos": calib, "n_test": len(pl["test"])}, f, indent=1, default=float)
    if "tdelta" in stages:  # addendum 4: replay the test rows, recording disruption at every read position
        t0 = time.time()
        runner, pl = load_everything(model_key, P, device, dtype)
        calib = json.load(open(os.path.join(out, "calib.json"), encoding="utf-8"))
        lg = (lambda s: (log(s), after_chunk() if after_chunk else None)) if after_chunk else log
        t = run_stage(runner, pl["test"], "tdelta", calib, P, os.path.join(out, "tdelta"), lg)
        with open(os.path.join(out, "tdelta_info.json"), "w", encoding="utf-8") as f:
            json.dump({"timing": t, "seconds_total": time.time() - t0, "device": device, "dtype": dtype}, f, indent=1, default=float)
    res = {}
    if "analyze" in stages:
        ipath = os.path.join(out, "extract_info.json")
        if os.path.exists(ipath):
            info = json.load(open(ipath, encoding="utf-8"))
        res = analyze(out, P, log, variant=variant)
        res["config"] = info
        import importlib.metadata as md
        res["config"]["analysis_versions"] = {p: md.version(p) for p in ("torch", "transformers", "scikit-learn", "numpy", "scipy", "datasets")
                                              if _has_dist(p)}
        sfx = "" if variant == "registered" else "_" + variant
        with open(os.path.join(out, f"metrics{sfx}.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1, default=float)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen0.5b-instruct")
    ap.add_argument("--out", default="scratch/exp2_smoke")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stages", default="extract,analyze")
    ap.add_argument("--variant", default="registered", choices=list(VARIANTS))
    a = ap.parse_args()
    import torch
    torch.set_num_threads(4)
    run_all(a.model, a.out, a.smoke, stages=tuple(a.stages.split(",")), variant=a.variant)
