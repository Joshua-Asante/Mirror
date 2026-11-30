"""Exploratory diagnostics for exp0 (NOT pre-registered; run after the confirmatory results).

Why does the clean-fit final-layer probe have chance-level within-input sensitivity while
softmax confidence tracks the intervention? Checks:

  D1  random-direction control: sensitivity of a random linear readout of r_3 (chance level).
  D2  within-length AUROC: how much of each report's clean AUROC survives holding L fixed.
  D3  probe on LN_f(r_3), the normalised state the unembedding actually reads.
  D4  probe@3 fit on *intervened* data (noise at r_1, r_2, s in {0.25, 0.5}), tested on fresh
      draws at every layer: is the relevant information linearly present at all?
  D6  flip discrimination (FD) for each report: controls for a generic shift under noise.
  D7  matched-draw AUROC (K=8 noise draws per input at the same layer and scale).
  D5  input-only probe that can see the input: logistic regression on all positions of r_0
      (fixes the P1 design flaw that probe@0 at '=' sees a constant).

    python -m experiments.exp0_diagnostics --run results/exp0/seed0
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from experiments.exp0 import CONFIG
from mirror import tasks
from mirror.interventions import gaussian_noise, residual_rms
from mirror.metrics import auroc, flip_discrimination, matched_draw_counts, sensitivity
from mirror.model import load
from mirror.reports import Observer, Probe, softmax_conf
from mirror.model import ModelConfig
from mirror.train import run, to_t


@torch.no_grad()
def r0_all_positions(model, tokens):
    _, rs = model(to_t(tokens), return_resid=True)
    return rs[0].reshape(len(tokens), -1).numpy()


def ln_final(model, R3):
    with torch.no_grad():
        return model.ln_f(torch.as_tensor(R3)).numpy()


def within_length_auroc(score, y, lengths):
    vals, w = [], []
    for L in np.unique(lengths):
        m = lengths == L
        a = auroc(score[m], y[m])
        if not np.isnan(a):
            vals.append(a); w.append(m.sum())
    return float(np.average(vals, weights=w))


def main(run_dir: str, threads: int):
    torch.set_num_threads(threads)
    m = json.load(open(os.path.join(run_dir, "metrics.json")))
    seed = m["seed"]
    model, _ = load(os.path.join(run_dir, "task_model.pt"))
    C = CONFIG
    rng = np.random.default_rng(10_000 + seed)  # identical data to the confirmatory run
    _stop = tasks.sample_unique(rng, C["n_stop_eval"], "fit")
    fit = tasks.sample_unique(rng, C["n_fit"], "fit")
    test = tasks.sample_unique(rng, C["n_test"], "test")
    n = model.n_layers
    d = model.cfg.d_model

    lg_fit, R_fit = run(model, fit.tokens); lg_te, R_te = run(model, test.tokens)
    y_fit = lg_fit.argmax(1) == fit.target; y_te = lg_te.argmax(1) == test.target
    rms = residual_rms(model, fit.tokens)
    out = {"seed": seed}

    p3 = Probe().fit(R_fit[n], y_fit)
    pln = Probe().fit(ln_final(model, R_fit[n]), y_fit)
    obs = Observer(ModelConfig(d_model=64, n_heads=4, n_layers=2, d_mlp=256, max_len=tasks.T, n_out=2),
                   seed=seed + 7, epochs=40).fit(fit.tokens, y_fit.astype(int))
    p0all = Probe().fit(r0_all_positions(model, fit.tokens), y_fit)

    # D4: probe fit on intervened passes over the fit set
    Xi, yi = [], []
    for j in (1, 2):
        for si, s in enumerate((0.25, 0.5)):
            hk = gaussian_noise(len(fit.tokens), tasks.T, d, s * rms[j], seed=900_000 + seed * 100 + j * 10 + si)
            lg_i, R_i = run(model, fit.tokens, hooks={f"resid.{j}": hk})
            Xi.append(R_i[n]); yi.append(lg_i.argmax(1) == fit.target)
    pint = Probe().fit(np.concatenate([R_fit[n]] + Xi), np.concatenate([y_fit] + yi))

    rng_dir = np.random.default_rng(seed)
    W = rng_dir.standard_normal((20, d))

    clean_scores = {
        "observer": obs.score(test.tokens), "probe@3": p3.score(R_te[n]),
        "probe@3_ln": pln.score(ln_final(model, R_te[n])), "probe@3_int": pint.score(R_te[n]),
        "probe@0_allpos": p0all.score(r0_all_positions(model, test.tokens)),
        "softmax": softmax_conf(lg_te),
    }
    out["D2_clean_auroc"] = {k: auroc(v, y_te) for k, v in clean_scores.items()}
    out["D2_within_length_auroc"] = {k: within_length_auroc(v, y_te, test.lengths) for k, v in clean_scores.items()}

    fd = {}
    sens = {k: {} for k in ["probe@3", "probe@3_ln", "probe@3_int", "softmax", "random_dir"]}
    for j in range(n + 1):
        for si, s in enumerate((0.25, 0.5, 1.0)):
            hk = gaussian_noise(len(test.tokens), tasks.T, d, s * rms[j], seed=800_000 + seed * 100 + j * 10 + si)
            lg_i, R_i = run(model, test.tokens, hooks={f"resid.{j}": hk})
            y_i = lg_i.argmax(1) == test.target
            key = f"j={j},s={s}"
            sens["probe@3"][key] = sensitivity(clean_scores["probe@3"], p3.score(R_i[n]), y_te, y_i)
            sens["probe@3_ln"][key] = sensitivity(clean_scores["probe@3_ln"], pln.score(ln_final(model, R_i[n])), y_te, y_i)
            sens["probe@3_int"][key] = sensitivity(clean_scores["probe@3_int"], pint.score(R_i[n]), y_te, y_i)
            sens["softmax"][key] = sensitivity(clean_scores["softmax"], softmax_conf(lg_i), y_te, y_i)
            sens["random_dir"][key] = float(np.mean([sensitivity(R_te[n] @ w, R_i[n] @ w, y_te, y_i) for w in W]))
            for nm, sc_i in (("probe@3", p3.score(R_i[n])), ("probe@3_int", pint.score(R_i[n])), ("softmax", softmax_conf(lg_i))):
                fd.setdefault(nm, {})[key] = flip_discrimination(clean_scores[nm], sc_i, y_te, y_i)
    out["D1_D3_D4_sensitivity"] = sens
    out["sensitivity_mean"] = {k: float(np.mean(list(v.values()))) for k, v in sens.items()}
    out["D6_flip_discrimination"] = fd
    K = 8
    mda = {k: {} for k in ["probe@3", "probe@3_ln", "probe@3_int", "softmax", "random_dir"]}
    for j in range(n + 1):
        for si, s in enumerate((0.25, 0.5, 1.0)):
            S = {k: [] for k in mda}; Y = []
            for kd in range(K):
                hk = gaussian_noise(len(test.tokens), tasks.T, d, s * rms[j], seed=700_000 + seed * 1000 + j * 100 + si * 10 + kd)
                lg_i, R_i = run(model, test.tokens, hooks={f"resid.{j}": hk})
                Y.append(lg_i.argmax(1) == test.target)
                S["probe@3"].append(p3.score(R_i[n])); S["probe@3_ln"].append(pln.score(ln_final(model, R_i[n])))
                S["probe@3_int"].append(pint.score(R_i[n])); S["softmax"].append(softmax_conf(lg_i))
                S["random_dir"].append(R_i[n] @ W[0])
            for k in mda:
                w, pr = matched_draw_counts(np.stack(S[k]), np.stack(Y))
                mda[k][f"j={j},s={s}"] = {"auroc": w / pr if pr else None, "pairs": pr}
    out["D7_matched_draw_auroc"] = mda
    out["mda_pooled"] = {k: float(np.average([c["auroc"] for c in v.values() if c["auroc"] is not None],
                                             weights=[c["pairs"] for c in v.values() if c["auroc"] is not None]))
                         for k, v in mda.items()}
    out["fd_mean"] = {k: float(np.nanmean(list(v.values()))) for k, v in fd.items()}
    with open(os.path.join(run_dir, "diagnostics.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ["D2_clean_auroc", "D2_within_length_auroc", "sensitivity_mean", "fd_mean", "mda_pooled", "D7_matched_draw_auroc"]}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/exp0/seed0")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    main(a.run, a.threads)
