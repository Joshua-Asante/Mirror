"""exp0: calibrated is not the same as introspective.

See PREREG_exp0.md and PREREG_exp0_addendum.md. Run:

    python -m experiments.exp0 --seed 0 --out results/exp0/seed0
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from mirror import tasks
from mirror.interventions import gaussian_noise, residual_rms
from mirror.metrics import auroc, ece, reliability, sensitivity_counts
from mirror.model import ModelConfig, save
from mirror.reports import Observer, Probe, softmax_conf
from mirror.train import run, train_task_model

CONFIG = dict(
    model=dict(d_model=64, n_heads=4, n_layers=3, d_mlp=256, max_len=tasks.T),
    train=dict(lr=1e-3, batch_size=256, max_steps=20000, eval_every=50, stop_acc=0.72,
               window=(0.60, 0.85)),
    n_stop_eval=4000, n_fit=20000, n_test=10000,
    observer=dict(d_model=64, n_heads=4, n_layers=2, d_mlp=256, epochs=40),
    scales=[0.25, 0.5, 1.0, 2.0, 4.0], draws=3,
)
SMOKE = dict(model=dict(d_model=16, n_heads=2, n_layers=2, d_mlp=32, max_len=tasks.T),
             train=dict(lr=1e-3, batch_size=64, max_steps=40, eval_every=20, stop_acc=None,
                        window=(0.0, 1.0)),
             n_stop_eval=200, n_fit=600, n_test=400,
             observer=dict(d_model=16, n_heads=2, n_layers=1, d_mlp=32, epochs=2),
             scales=[1.0, 4.0], draws=2)


def main(seed: int, out: str, smoke: bool = False):
    torch.set_num_threads(4)
    C = SMOKE if smoke else CONFIG
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    log_lines = []

    def log(s):
        print(s, flush=True); log_lines.append(s)

    # ---- data -------------------------------------------------------------------------
    rng = np.random.default_rng(10_000 + seed)
    stop_eval = tasks.sample_unique(rng, C["n_stop_eval"], "fit")
    fit = tasks.sample_unique(rng, C["n_fit"], "fit")
    test = tasks.sample_unique(rng, C["n_test"], "test")

    # ---- task model -------------------------------------------------------------------
    mcfg = ModelConfig(**C["model"])
    model, tinfo = train_task_model(mcfg, seed, eval_batch=stop_eval, log=log, **C["train"])
    n = mcfg.n_layers
    save(model, os.path.join(out, "task_model.pt"), {"train": {k: v for k, v in tinfo.items() if k != "history"}})

    lg_fit, R_fit = run(model, fit.tokens)
    lg_te, R_te = run(model, test.tokens)
    y_fit = (lg_fit.argmax(1) == fit.target)
    y_te = (lg_te.argmax(1) == test.target)
    log(f"task model: stop step {tinfo['stop_step']}, stop-eval acc {tinfo['stop_acc']:.4f}, "
        f"fit acc {y_fit.mean():.4f}, test acc {y_te.mean():.4f}")

    # ---- reports (all fit on clean fit-split data) ------------------------------------
    probes = [Probe().fit(R_fit[k], y_fit) for k in range(n + 1)]
    oc = C["observer"]
    obs = Observer(ModelConfig(d_model=oc["d_model"], n_heads=oc["n_heads"], n_layers=oc["n_layers"],
                               d_mlp=oc["d_mlp"], max_len=tasks.T, n_out=2), seed=seed + 7,
                   epochs=oc["epochs"]).fit(fit.tokens, y_fit.astype(int))
    obs_te = obs.score(test.tokens)

    names = ["observer"] + [f"probe@{k}" for k in range(n + 1)] + ["softmax"]

    def scores(R, lg):
        s = {"observer": obs_te}
        for k in range(n + 1):
            s[f"probe@{k}"] = probes[k].score(R[k])
        s["softmax"] = softmax_conf(lg)
        return s

    S_clean = scores(R_te, lg_te)
    clean = {r: {"auroc": auroc(S_clean[r], y_te),
                 "ece": ece(S_clean[r], y_te)}
             for r in names}
    acc_by_len = {int(L): float(y_te[test.lengths == L].mean()) for L in np.unique(test.lengths)}
    n_by_len = {int(L): int((test.lengths == L).sum()) for L in np.unique(test.lengths)}
    for r in names:
        log(f"clean {r:10s} AUROC {clean[r]['auroc']:.4f} ECE {clean[r]['ece']:.4f}")

    # ---- interventions ----------------------------------------------------------------
    rms = residual_rms(model, fit.tokens)
    log("residual RMS: " + ", ".join(f"r{j}={v:.3f}" for j, v in enumerate(rms)))
    per = {}  # (j, s) -> pooled over draws
    pooled = {r: {"score": [], "corr": [], "right": 0, "flips": 0} for r in names}
    pooled_by_j = {j: {r: [0, 0] for r in names} for j in range(n + 1)}
    for j in range(n + 1):
        for si, s in enumerate(C["scales"]):
            acc_s, cell = [], {r: {"score": [], "corr": [], "right": 0, "flips": 0} for r in names}
            for d in range(C["draws"]):
                hk = gaussian_noise(len(test.tokens), tasks.T, mcfg.d_model, s * rms[j],
                                    seed=seed * 100_000 + j * 1000 + si * 10 + d)
                lg_i, R_i = run(model, test.tokens, hooks={f"resid.{j}": hk})
                y_i = (lg_i.argmax(1) == test.target)
                acc_s.append(float(y_i.mean()))
                S_i = scores(R_i, lg_i)
                for r in names:
                    rt, fl = sensitivity_counts(S_clean[r], S_i[r], y_te, y_i)
                    for tgt in (cell[r], pooled[r]):
                        tgt["score"].append(S_i[r]); tgt["corr"].append(y_i)
                        tgt["right"] += rt; tgt["flips"] += fl
                    pooled_by_j[j][r][0] += rt; pooled_by_j[j][r][1] += fl
                    # P4 measurement check: probe@k must be bit-identical when j > k
                    if r.startswith("probe@") and j > int(r[6:]):
                        assert np.array_equal(S_i[r], S_clean[r]), (r, j)
            per[f"{j},{s}"] = {
                "acc": float(np.mean(acc_s)),
                "reports": {r: {"auroc": auroc(np.concatenate(cell[r]["score"]), np.concatenate(cell[r]["corr"])),
                                "sens": cell[r]["right"] / cell[r]["flips"] if cell[r]["flips"] else None,
                                "flips": cell[r]["flips"]} for r in names}}
            log(f"j={j} s={s:<4} acc {np.mean(acc_s):.3f} | " + " ".join(
                f"{r}:{per[f'{j},{s}']['reports'][r]['sens'] if per[f'{j},{s}']['reports'][r]['sens'] is None else round(per[f'{j},{s}']['reports'][r]['sens'], 3)}"
                for r in names))

    inter = {}
    for r in names:
        sc = np.concatenate(pooled[r]["score"]); co = np.concatenate(pooled[r]["corr"])
        inter[r] = {"auroc": auroc(sc, co), "ece": ece(sc, co),
                    "mean_score": float(sc.mean()), "acc": float(co.mean()),
                    "sens": pooled[r]["right"] / pooled[r]["flips"] if pooled[r]["flips"] else None,
                    "flips": pooled[r]["flips"]}
    sens_by_j = {r: {j: (pooled_by_j[j][r][0] / pooled_by_j[j][r][1] if pooled_by_j[j][r][1] else None)
                     for j in range(n + 1)} for r in names}
    final = f"probe@{n}"
    rel = {"clean": reliability(S_clean[final], y_te),
           "intervened": reliability(np.concatenate(pooled[final]["score"]), np.concatenate(pooled[final]["corr"]))}

    # probe@0 sensitivity excluding j=0 (the only intervention it can see)
    p0 = [pooled_by_j[j]["probe@0"] for j in range(1, n + 1)]
    p0_excl = sum(a for a, _ in p0) / max(1, sum(b for _, b in p0))

    # ---- predictions --------------------------------------------------------------------
    best_input = max(clean["observer"]["auroc"], clean["probe@0"]["auroc"])
    P = {
        "P1": {"observer_auroc": clean["observer"]["auroc"], "probe0_auroc": clean["probe@0"]["auroc"]},
        "P2": {"best_input_only_auroc": best_input, "final_probe_auroc": clean[final]["auroc"],
               "gap": clean[final]["auroc"] - best_input},
        "P3": {"final_probe_sens": inter[final]["sens"], "softmax_sens": inter["softmax"]["sens"],
               "observer_sens": inter["observer"]["sens"], "probe0_sens_j_ge_1": p0_excl,
               "probe0_sens_j0": sens_by_j["probe@0"][0]},
        "P4": {"blind_cells_checked": "assert passed: probe@k bit-identical for all j>k",
               "sens_j_gt_k": {f"k={k},j={j}": sens_by_j[f"probe@{k}"][j]
                               for k in range(n + 1) for j in range(k + 1, n + 1)}},
        "P5": {"clean_ece": clean[final]["ece"], "intervened_ece": inter[final]["ece"],
               "intervened_mean_p": inter[final]["mean_score"], "intervened_acc": inter[final]["acc"],
               "overconfidence": inter[final]["mean_score"] - inter[final]["acc"]},
    }
    res = {"seed": seed, "smoke": smoke, "config": C,
           "task_model": {"stop_step": tinfo["stop_step"], "stop_eval_acc": tinfo["stop_acc"],
                          "fallback": tinfo["fallback"], "test_acc": float(y_te.mean()),
                          "fit_acc": float(y_fit.mean()), "acc_by_len": acc_by_len, "n_by_len": n_by_len,
                          "history": tinfo["history"]},
           "rms": rms, "clean": clean, "intervened_pooled": inter, "sens_by_j": sens_by_j,
           "per_cell": per, "reliability": rel, "predictions": P,
           "observer_val_log": obs.log, "runtime_s": time.time() - t0}
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    with open(os.path.join(out, "log.txt"), "w") as f:
        f.write("\n".join(log_lines) + "\n")
    log(json.dumps(P, indent=1, default=float))
    log(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/exp0/seed0")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    main(a.seed, a.out, a.smoke)
