"""Modal entry point for exp2. Non-interactive batch only:

    modal run experiments/exp2_modal.py --model qwen1.5b-instruct --smoke     # GPU smoke, ~5 min
    modal run experiments/exp2_modal.py --model qwen1.5b-instruct             # full run
    modal run experiments/exp2_modal.py --model qwen1.5b-instruct --dtype float32   # fp32 robustness run
    modal run experiments/exp2_modal.py --model qwen7b-instruct --dtype float32 --gpu L40S   # 7B fp32 (addendum 3)
    modal run experiments/exp2_modal.py --observer-pairs qwen7b-instruct:qwen1.5b-instruct   # -> cross_observer_qwen.json
    modal run experiments/exp2_modal.py --pcmatch all                                        # addendum 6 -> pc_matched.json
    modal run experiments/exp2_modal.py --rdd all                                            # addendum 7 -> rdd.json, rows_*.npz
    modal run --detach experiments/exp2_modal.py --model qwen7b-base --stages testpos --spawn   # addendum 8, GPU
    modal run experiments/exp2_modal.py --readpos all                                        # addendum 8 -> readpos.json
    modal run --detach experiments/exp2_modal.py --model qwen7b-instruct-chat --stages download,extract --spawn   # addendum 9

Stages: download (CPU) -> extract (one L4 GPU, chunked and resumable) -> analyze (CPU).
Weights, datasets and per-chunk activations live on the Volume `mirror-cache`; only the compact
outputs (metrics.json, per_input.npz) are written back into results/exp2/ of the local checkout.
torch / transformers are imported only inside the remote functions, so the launching machine
needs nothing but `modal`.
"""
from __future__ import annotations

import os

import modal

app = modal.App("mirror-exp2")
volume = modal.Volume.from_name("mirror-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    # numpy / scipy / scikit-learn / accelerate / safetensors were unpinned for the runs up to
    # addendum 4 (resolved at image build on 2026-11-30); pinned from here on.
    .pip_install("torch==2.15.0", "transformers==5.24.1", "datasets==5.2.0", "accelerate==1.16.0", "safetensors==0.8.0",
                 "numpy==2.5.3", "scipy==1.18.1", "scikit-learn==1.9.1")
    .env({"HF_HOME": "/cache/hf", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("mirror", "experiments")
)
GPU = "L4"
RATE_PER_HOUR = {"L4": 0.80, "L40S": 1.95, "A100-80GB": 2.50, "cpu_core": 0.047, "gib": 0.008}  # approximate list prices, for the cost estimate only


def _name(model: str, smoke: bool, dtype: str) -> str:
    return model + ("_fp32" if dtype == "float32" else "") + ("_smoke" if smoke else "")


def _dir(model: str, smoke: bool, dtype: str) -> str:
    return "/cache/exp2/" + _name(model, smoke, dtype)


@app.function(image=image, volumes={"/cache": volume}, cpu=2, memory=4096, timeout=3600)
def download(model: str):
    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    from experiments.exp2 import MMLU, MODELS, base_key
    repo, rev = MODELS[base_key(model)]
    snapshot_download(repo, revision=rev, allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json"])
    load_dataset(MMLU[0], MMLU[1], revision=MMLU[2])
    volume.commit()
    return f"cached {repo}@{rev[:8]}"


@app.function(image=image, volumes={"/cache": volume}, gpu=GPU, cpu=2, memory=16384, timeout=6 * 3600,
              retries=modal.Retries(max_retries=3, backoff_coefficient=1.0, initial_delay=5.0))
def extract(model: str, smoke: bool = False, dtype: str = "bfloat16", gpu: str = GPU, mem_gib: int = 16,
            stage: str = "extract", launch_git: dict | None = None):
    import json
    import time

    import torch

    from experiments.exp2 import run_all
    os.environ["HF_HUB_OFFLINE"] = "1"
    t0 = time.time()
    out = _dir(model, smoke, dtype)
    run_all(model, out, smoke, device="cuda", dtype=dtype, stages=(stage,), after_chunk=volume.commit)
    info_name = "extract_info.json" if stage == "extract" else f"{stage}_info.json"
    info = json.load(open(os.path.join(out, info_name), encoding="utf-8"))
    hours = (time.time() - t0) / 3600
    info["launch_git"] = launch_git   # the launching checkout's revision (None for runs before this field)
    info["modal"] = {"gpu": gpu, "gpu_name": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
                     "this_invocation_hours": hours,
                     "this_invocation_est_usd": hours * (RATE_PER_HOUR[gpu] + 2 * RATE_PER_HOUR["cpu_core"] + mem_gib * RATE_PER_HOUR["gib"]),
                     "note": "a preempted and resumed job only reports its last invocation here; extract_seconds_total likewise"}
    json.dump(info, open(os.path.join(out, info_name), "w", encoding="utf-8"), indent=1, default=float)
    volume.commit()
    return json.loads(json.dumps(info, default=float))  # plain JSON types only: the caller has no torch


@app.function(image=image, volumes={"/cache": volume}, cpu=4, memory=16384, timeout=3600)
def analyze(model: str, smoke: bool = False, dtype: str = "bfloat16", variant: str = "registered"):
    from experiments.exp2 import run_all
    os.environ["HF_HUB_OFFLINE"] = "1"
    out = _dir(model, smoke, dtype)
    run_all(model, out, smoke, stages=("analyze",), variant=variant)
    volume.commit()
    sfx = "" if variant == "registered" else "_" + variant
    return {f"metrics{sfx}.json": open(os.path.join(out, f"metrics{sfx}.json"), "rb").read(),
            f"per_input{sfx}.npz": open(os.path.join(out, f"per_input{sfx}.npz"), "rb").read()}


def observer_filename(pairs: str) -> str:
    """cross_observer_<family>.json, named after the targets' model family, which is what
    experiments/exp2_followup.py reads (X1: qwen, X2: olmo)."""
    fams = {p.split(":")[0].split("2-")[0].split("-")[0].rstrip("0123456789.b") for p in pairs.split(",")}
    fams = {"olmo" if f.startswith("olmo") else "qwen" if f.startswith("qwen") else f for f in fams}
    if len(fams) != 1:
        raise ValueError(f"observer pairs mix target families {sorted(fams)}; run one family per call or pass --observer-out")
    return f"cross_observer_{fams.pop()}.json"


@app.function(image=image, volumes={"/cache": volume}, cpu=4, memory=16384, timeout=1800)
def observer(pairs: str, exclude: bool = False):
    """Addendum 3: cross-model input-only observer. pairs = "target:feature,target:feature".
    exclude: drop position-dependent items (addendum 4)."""
    import json

    from experiments.exp2_observer import cross_observer
    os.environ["HF_HUB_OFFLINE"] = "1"
    excluded = None
    if exclude:
        from experiments.exp2 import position_dependent_ids
        excluded = position_dependent_ids()
    out = {}
    for pr in pairs.split(","):
        tgt, feat = pr.split(":")
        out[pr] = cross_observer(_dir(tgt, False, "bfloat16"), _dir(feat, False, "bfloat16"), excluded=excluded)
    return json.loads(json.dumps(out, default=float))


# addendum 6: the registered (model, stage) sets. "test" is each model's original test set (bf16);
# "testrep" is the addendum-5 fresh questions.
PC_REGISTERED = ("qwen1.5b-base:test,qwen1.5b-instruct:test,qwen7b-base:test,qwen7b-instruct:test,"
                 "olmo2-7b-base:test,olmo2-7b-instruct:test,olmo2-7b-base:testrep,olmo2-7b-instruct:testrep")


@app.function(image=image, volumes={"/cache": volume}, cpu=4, memory=16384, timeout=3600)
def pc_control(jobs: str, baselines: dict | None = None, smoke: bool = False):
    """Addendum 6: V_fix on pairs matched on the model's own probability of the displayed letter.
    jobs: "model:stage,model:stage". baselines: {"model|stage": the committed unmatched V_fix
    MDA_CC}, read from git by the launcher; a set without one is INVALID unless smoke."""
    import json

    from experiments.exp2 import plan_for, position_dependent_ids
    from experiments.exp2_pcmatch import RULE, overall, pc_matched, summary
    os.environ["HF_HUB_OFFLINE"] = "1"
    excluded = position_dependent_ids()
    models = {}
    for m, s in (tuple(j.split(":")) for j in jobs.split(",")):
        models[f"{m}|{s}"] = pc_matched(_dir(m, smoke, "bfloat16"), plan_for(m, smoke), s, excluded,
                                        baseline_mda_cc=(baselines or {}).get(f"{m}|{s}"), require_baseline=not smoke)
    res = {"rule": RULE, "jobs": jobs, "models": models, "overall": overall(models), "summary": summary(models)}
    return json.loads(json.dumps(res, default=float))


# addendum 7: the same (model, stage) sets as addendum 6
RDD_REGISTERED = PC_REGISTERED


@app.function(image=image, volumes={"/cache": volume}, cpu=4, memory=16384, timeout=3600)
def rdd_control(jobs: str, smoke: bool = False):
    """Addendum 7: the discontinuity test at the flip. For each "model:stage", exports the compact
    per-row arrays (float32) and evaluates from exactly those arrays, so the git-side recomputation
    (python -m experiments.exp2_rdd --from-rows) starts from the same numbers."""
    import io
    import json

    import numpy as np

    from experiments.exp2 import load_stage, plan_for, position_dependent_ids
    from experiments.exp2_rdd import assemble, evaluate_rows, rows_from_stage, set_seed, summary
    os.environ["HF_HUB_OFFLINE"] = "1"
    excluded = position_dependent_ids()
    models, arrays, rows = {}, {}, {}
    for m, s in (tuple(j.split(":")) for j in jobs.split(",")):
        out, P = _dir(m, smoke, "bfloat16"), plan_for(m, smoke)
        calib = json.load(open(os.path.join(out, "calib.json"), encoding="utf-8"))
        Z = rows_from_stage(load_stage(os.path.join(out, s)), excluded, len(calib["layers"]), P["K"])
        models[f"{m}|{s}"] = evaluate_rows(Z, P, set_seed(f"{m}|{s}"))
        arrays[f"{m}|{s}"] = Z
        buf = io.BytesIO()
        np.savez_compressed(buf, **Z)
        rows[f"{m}|{s}"] = buf.getvalue()
    res = assemble(models, arrays)
    res.update({"jobs": jobs, "summary": summary(models)})
    return {"result": json.loads(json.dumps(res, default=float)), "rows": rows}


# addendum 8: noise at the answer-read position only; all six models, original test items
POS_REGISTERED = "qwen1.5b-base,qwen1.5b-instruct,qwen7b-base,qwen7b-instruct,olmo2-7b-base,olmo2-7b-instruct"


@app.function(image=image, volumes={"/cache": volume}, cpu=4, memory=16384, timeout=3600)
def pos_control(models: str, item_noise: dict | None = None, smoke: bool = False):
    """Addendum 8: export the testpos per-row arrays (float32) and evaluate from them.
    item_noise: {model: the committed v2 V_fix result under ITEM noise}, for side-by-side reporting."""
    import io
    import json

    import numpy as np

    from experiments.exp2 import load_stage, plan_for, position_dependent_ids
    from experiments.exp2_pos import RULE, evaluate, overall, rows_from_stage, summary
    os.environ["HF_HUB_OFFLINE"] = "1"
    excluded = position_dependent_ids()
    res_m, rows, info = {}, {}, {}
    for m in models.split(","):
        out, P = _dir(m, smoke, "bfloat16"), plan_for(m, smoke)
        calib = json.load(open(os.path.join(out, "calib_pos.json"), encoding="utf-8"))
        _require_complete(out, "testpos")
        Z = rows_from_stage(load_stage(os.path.join(out, "testpos")), excluded, len(calib["layers"]), P["K"])
        res_m[m] = evaluate(Z, P)
        res_m[m]["calib_pos"] = {k: calib[k] for k in ("m", "scales", "break_table", "flags", "grid", "cal_clean_acc")}
        res_m[m]["item_noise_v2"] = (item_noise or {}).get(m)
        ip = os.path.join(out, "testpos_info.json")
        info[m] = json.load(open(ip, encoding="utf-8")) if os.path.exists(ip) else None
        buf = io.BytesIO()
        np.savez_compressed(buf, **Z)
        rows[m] = buf.getvalue()
    res = {"rule": RULE, "models": res_m, "overall": overall(res_m), "summary": summary(res_m),
           "extract_info": info}
    return {"result": json.loads(json.dumps(res, default=float)), "rows": rows}


def _stage_ids(d: str):
    import glob

    import numpy as np
    files = sorted(glob.glob(os.path.join(d, "chunk_*.npz")))
    return np.concatenate([np.load(f)["ids"] for f in files]).astype(str) if files else np.array([], dtype=str)


def _require_complete(out: str, stage: str):
    """Refuse to export a stage that is still running or was cut short: its completion record
    (<stage>_info.json, written only after the last chunk) must exist, and its item ids must be
    exactly the registered test stage's, in order."""
    import json
    ip = os.path.join(out, f"{stage}_info.json")
    if not os.path.exists(ip):
        raise RuntimeError(f"{out}: {stage} has no completion record ({stage}_info.json); wait for the GPU job to finish")
    n = json.load(open(ip, encoding="utf-8")).get("n_test")
    got, ref = _stage_ids(os.path.join(out, stage)), _stage_ids(os.path.join(out, "test"))
    if n is not None and len(got) != n:
        raise RuntimeError(f"{out}: {stage} has {len(got)} items, its completion record says {n}")
    if len(ref) and (len(got) != len(ref) or (got != ref).any()):
        raise RuntimeError(f"{out}: {stage} item ids are not the registered test items ({len(got)} vs {len(ref)})")


def _git_state() -> dict:
    import subprocess
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "experiments", "mirror"],
                                    capture_output=True, text=True).stdout.strip())
        return {"sha": sha, "code_dirty": dirty}
    except Exception:
        return {"sha": None, "code_dirty": None}


def committed_item_noise(models: str) -> dict:
    """The v2 (corrected) V_fix result under ITEM noise for each model, from git HEAD."""
    import json
    import subprocess
    out = {}
    for m in models.split(","):
        try:
            d = json.loads(subprocess.check_output(["git", "show", f"HEAD:results/exp2/{m}/metrics_v2.json"]).decode("utf-8"))
            r = d["reports"]["V_fix"]
            out[m] = {"mda_cc": r["mda_cc"], "mda_cc_delta": r["mda_cc_delta"], "class": r["class"]}
        except Exception:
            pass
    return out


def committed_baselines(jobs: str) -> tuple[dict, dict]:
    """The unmatched V_fix MDA_CC for each "model:stage", read from the metrics files committed
    at git HEAD (not from the working tree, and not from the Modal volume)."""
    import json
    import subprocess
    vals, src = {}, {}
    for m, s in (tuple(j.split(":")) for j in jobs.split(",")):
        path = f"results/exp2/{m}/" + ("metrics_excl.json" if s == "test" else "metrics_rep.json")
        try:
            d = json.loads(subprocess.check_output(["git", "show", "HEAD:" + path]).decode("utf-8"))
            vals[f"{m}|{s}"] = d["reports"]["V_fix"]["mda_cc"]["mda"]
            src[f"{m}|{s}"] = path
        except Exception:
            pass  # no baseline: the remote marks that set INVALID
    return vals, src


@app.local_entrypoint()
def main(model: str = "", smoke: bool = False, stages: str = "download,extract,analyze", dtype: str = "bfloat16",
         spawn: bool = False, gpu: str = GPU, observer_pairs: str = "", observer_out: str = "",
         variant: str = "registered", pcmatch: str = "", rdd: str = "", readpos: str = ""):
    """Stages: download, extract, tdelta (addendum 4: replay test rows to record disruption at every
    read position), testrep (addendum 5: the test design on fresh items), analyze.
    --variant registered|excl|v2|rep selects the analysis (addenda 4 and 5)."""
    """--spawn (use with `modal run --detach`): start extract with .spawn() and return at once, so a
    dropped local connection cannot cancel the GPU call. Check progress with `modal app logs <app-id>`;
    run `--stages analyze` once the app has stopped."""
    assert dtype in ("bfloat16", "float32") and gpu in RATE_PER_HOUR
    if pcmatch:  # addendum 6. "all" writes results/exp2/pc_matched.json; anything else only prints
        import json
        import subprocess
        if pcmatch == "smoke":
            res = pc_control.remote("qwen1.5b-instruct:test", None, True)
        else:
            jobs = PC_REGISTERED if pcmatch == "all" else pcmatch
            baselines, src = committed_baselines(jobs)
            res = pc_control.remote(jobs, baselines, False)
            res["baseline_source"] = {"git_rev": "HEAD", "paths": src}
        text = res.pop("summary")
        if pcmatch == "all":
            try:
                res["launch_git_sha"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
            except Exception:
                pass
            os.makedirs(os.path.join("results", "exp2"), exist_ok=True)
            with open(os.path.join("results", "exp2", "pc_matched.json"), "w", encoding="utf-8") as f:
                json.dump(res, f, indent=1)
            print("wrote results/exp2/pc_matched.json")
        print(text.encode("ascii", "replace").decode("ascii"))
        return
    if rdd:  # addendum 7. "all" writes results/exp2/rdd.json and the per-row arrays; anything else only prints
        import json
        import subprocess
        out = rdd_control.remote("qwen1.5b-instruct:test", True) if rdd == "smoke" else \
            rdd_control.remote(RDD_REGISTERED if rdd == "all" else rdd, False)
        res = out["result"]
        text = res.pop("summary")
        if rdd == "all":
            try:
                res["launch_git_sha"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
            except Exception:
                pass
            for key, data in out["rows"].items():
                m, s = key.split("|")
                os.makedirs(os.path.join("results", "exp2", m), exist_ok=True)
                with open(os.path.join("results", "exp2", m, f"rows_{s}.npz"), "wb") as f:
                    f.write(data)
            with open(os.path.join("results", "exp2", "rdd.json"), "w", encoding="utf-8") as f:
                json.dump(res, f, indent=1)
            print("wrote results/exp2/rdd.json and results/exp2/<model>/rows_<stage>.npz")
        print(text.encode("ascii", "replace").decode("ascii"))
        return
    if readpos:  # addendum 8. "all" writes results/exp2/readpos.json and rows_testpos.npz; else only prints
        import json
        import subprocess
        ms = "qwen1.5b-instruct" if readpos == "smoke" else (POS_REGISTERED if readpos == "all" else readpos)
        out = pos_control.remote(ms, committed_item_noise(ms), readpos == "smoke")
        res = out["result"]
        text = res.pop("summary")
        if readpos == "all":
            try:
                res["launch_git_sha"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
                res["launch_git_sha_is"] = ("the revision of this CPU export (--readpos all); the GPU runs record "
                                            "theirs in extract_info.<model>.launch_git")
            except Exception:
                pass
            for m, data in out["rows"].items():
                os.makedirs(os.path.join("results", "exp2", m), exist_ok=True)
                with open(os.path.join("results", "exp2", m, "rows_testpos.npz"), "wb") as f:
                    f.write(data)
            with open(os.path.join("results", "exp2", "readpos.json"), "w", encoding="utf-8") as f:
                json.dump(res, f, indent=1)
            print("wrote results/exp2/readpos.json and results/exp2/<model>/rows_testpos.npz")
        print(text.encode("ascii", "replace").decode("ascii"))
        return
    if observer_pairs:
        import json
        name = observer_out or observer_filename(observer_pairs)
        if variant != "registered":
            name = name.replace(".json", "_excl.json")
        res = observer.remote(observer_pairs, variant != "registered")
        os.makedirs(os.path.join("results", "exp2"), exist_ok=True)
        with open(os.path.join("results", "exp2", name), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        print("wrote results/exp2/" + name)
        print(json.dumps(res, indent=1))
        return
    st = stages.split(",")
    mem = 32 if gpu != GPU else 16
    ex = extract.with_options(gpu=gpu, memory=mem * 1024) if gpu != GPU else extract
    if "download" in st:
        print(download.remote(model))
    gstage = next((g for g in ("testpos", "testrep", "tdelta", "extract") if g in st), None)
    if gstage and spawn:
        call = ex.spawn(model, smoke, dtype, gpu, mem, gstage, _git_state())
        print(gstage, "spawned:", call.object_id, "- the client can exit now; run --stages analyze when the app stops")
        return
    if gstage:
        info = ex.remote(model, smoke, dtype, gpu, mem, gstage, _git_state())
        print("extract done:", {k: info.get(k) for k in ("timing", "equivalence", "modal")})
    if "analyze" in st:
        files = analyze.remote(model, smoke, dtype, variant)
        dest = os.path.join("results", "exp2", _name(model, smoke, dtype))
        os.makedirs(dest, exist_ok=True)
        for name, data in files.items():
            if name.endswith(".json"):  # stamp the code version the analysis was launched from
                import json
                import subprocess
                d = json.loads(data.decode("utf-8"))
                try:
                    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
                    # the code only: untracked notes or result files elsewhere do not make the analysis code dirty
                    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "experiments", "mirror"],
                                                capture_output=True, text=True).stdout.strip())
                except Exception:
                    sha, dirty = None, None
                d.setdefault("config", {})["launch_git"] = {"sha": sha, "dirty": dirty}
                data = json.dumps(d, indent=1, default=float).encode("utf-8")
            with open(os.path.join(dest, name), "wb") as f:
                f.write(data)
        print("wrote", dest)
