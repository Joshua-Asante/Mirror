"""Modal entry point for exp2. Non-interactive batch only:

    modal run experiments/exp2_modal.py --model qwen1.5b-instruct --smoke     # GPU smoke, ~5 min
    modal run experiments/exp2_modal.py --model qwen1.5b-instruct             # full run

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
    .pip_install("torch==2.15.0", "transformers==5.24.1", "datasets==5.2.0", "accelerate", "safetensors",
                 "numpy", "scipy", "scikit-learn")
    .env({"HF_HOME": "/cache/hf", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("mirror", "experiments")
)
GPU = "L4"
RATE_PER_HOUR = {"L4": 0.80, "cpu_core": 0.047, "gib": 0.008}  # approximate list prices, for the cost estimate only


def _dir(model: str, smoke: bool) -> str:
    return f"/cache/exp2/{model}{'_smoke' if smoke else ''}"


@app.function(image=image, volumes={"/cache": volume}, cpu=2, memory=4096, timeout=3600)
def download(model: str):
    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    from experiments.exp2 import MMLU, MODELS
    repo, rev = MODELS[model]
    snapshot_download(repo, revision=rev, allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json"])
    load_dataset(MMLU[0], MMLU[1], revision=MMLU[2])
    volume.commit()
    return f"cached {repo}@{rev[:8]}"


@app.function(image=image, volumes={"/cache": volume}, gpu=GPU, cpu=2, memory=16384, timeout=6 * 3600,
              retries=modal.Retries(max_retries=3, backoff_coefficient=1.0, initial_delay=5.0))
def extract(model: str, smoke: bool = False):
    import json
    import time

    import torch

    from experiments.exp2 import run_all
    os.environ["HF_HUB_OFFLINE"] = "1"
    t0 = time.time()
    out = _dir(model, smoke)
    torch.set_float32_matmul_precision("high")
    run_all(model, out, smoke, device="cuda", dtype="bfloat16", stages=("extract",), after_chunk=volume.commit)
    info = json.load(open(os.path.join(out, "extract_info.json")))
    hours = (time.time() - t0) / 3600
    info["modal"] = {"gpu": GPU, "gpu_name": torch.cuda.get_device_name(0), "torch": torch.__version__,
                     "this_invocation_hours": hours,
                     "this_invocation_est_usd": hours * (RATE_PER_HOUR[GPU] + 2 * RATE_PER_HOUR["cpu_core"] + 16 * RATE_PER_HOUR["gib"]),
                     "note": "a preempted and resumed job only reports its last invocation here; extract_seconds_total likewise"}
    json.dump(info, open(os.path.join(out, "extract_info.json"), "w"), indent=1, default=float)
    volume.commit()
    return info


@app.function(image=image, volumes={"/cache": volume}, cpu=4, memory=16384, timeout=3600)
def analyze(model: str, smoke: bool = False):
    from experiments.exp2 import run_all
    out = _dir(model, smoke)
    run_all(model, out, smoke, stages=("analyze",))
    volume.commit()
    return {"metrics.json": open(os.path.join(out, "metrics.json"), "rb").read(),
            "per_input.npz": open(os.path.join(out, "per_input.npz"), "rb").read()}


@app.local_entrypoint()
def main(model: str, smoke: bool = False, stages: str = "download,extract,analyze"):
    st = stages.split(",")
    if "download" in st:
        print(download.remote(model))
    if "extract" in st:
        info = extract.remote(model, smoke)
        print("extract done:", {k: info.get(k) for k in ("timing", "equivalence", "modal")})
    if "analyze" in st:
        files = analyze.remote(model, smoke)
        dest = os.path.join("results", "exp2", model + ("_smoke" if smoke else ""))
        os.makedirs(dest, exist_ok=True)
        for name, data in files.items():
            with open(os.path.join(dest, name), "wb") as f:
                f.write(data)
        print("wrote", dest)
