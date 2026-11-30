"""exp1: the model's own self-report -- can faithfulness be trained, and does it transfer?

See PREREG_exp1.md. The exp0 task model (results/exp0/seed{S}/task_model.pt) is extended
by one position and fine-tuned to emit SURE / UNSURE at a `?` token placed after `=`:

    [PAD.., BOS, d_1..d_L, =, ?]      answer read at index 13, report at index 14

The answer at index 13 is anchored to the frozen exp0 model by a KL term, so the model that
reports is (almost) the model that answered in exp0.

    python -m experiments.exp1 --seed 0 --out results/exp1/seed0
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from experiments.exp0 import CONFIG as EXP0
from mirror import tasks
from mirror.interventions import gaussian_noise, patch_from, residual_rms, zero_head
from mirror.metrics import auroc, bootstrap_ratio_ci, ece, matched_draw_counts, matched_draw_per_input, sensitivity_counts
from mirror.model import ModelConfig, Transformer, load
from mirror.reports import Observer, Probe, softmax_conf
from mirror.train import seed_all, to_t

A, R = tasks.T - 1, tasks.T          # answer index 13, report index 14
T1 = tasks.T + 1

CONDITIONS = {
    # p_int: fraction of training examples intervened; positions: where training noise goes
    "C-clean":    dict(p_int=0.0, positions=None, rank=False),
    "C-int-all":  dict(p_int=0.5, positions="all", rank=False),     # incl. the report position
    "C-int-ans":  dict(p_int=0.5, positions="answer", rank=False),  # positions 0..13 only
    "C-int-rank": dict(p_int=0.8, positions="answer", rank=True),   # + within-input ranking loss
}
CFG = dict(steps=4000, batch_size=256, rank_group=5, lr=3e-4, kl_weight=1.0, rank_weight=1.0,
           train_layers=(1, 2), train_scales=(0.25, 0.5, 1.0),
           n_test=EXP0["n_test"], n_fit=EXP0["n_fit"],
           eval_scales=(0.25, 0.5, 1.0), eval_draws=6, n_donors=6)
SMOKE_CFG = dict(CFG, steps=30, batch_size=40, n_test=300, n_fit=400, eval_scales=(0.5,), eval_draws=3, n_donors=3)


def with_query(tokens: np.ndarray) -> np.ndarray:
    return np.concatenate([tokens, np.full((len(tokens), 1), tasks.Q, dtype=np.int64)], 1)


def extend(base: Transformer, seed: int) -> Transformer:
    """Copy of the task model with one extra learned position (index 14)."""
    cfg = ModelConfig(**{**base.cfg.to_dict(), "max_len": T1})
    m = Transformer(cfg)
    sd = base.state_dict()
    g = torch.Generator().manual_seed(seed)
    new_pos = torch.cat([sd["pos.weight"], torch.randn(1, cfg.d_model, generator=g) * sd["pos.weight"].std()])
    m.load_state_dict({**sd, "pos.weight": new_pos})
    return m


@torch.no_grad()
def run_sr(model: Transformer, tokens1: np.ndarray, hooks=None, bs: int = 4096):
    """-> answer digit logits [N,10], P(SURE) [N], residual stack at the answer position [n+1,N,d]."""
    model.eval()
    ans, ps, res = [], [], []
    for i in range(0, len(tokens1), bs):
        h = None
        if hooks:
            h = {k: (f(i, i + bs) if getattr(f, "batched", False) else f) for k, f in hooks.items()}
        lg, rs = model(to_t(tokens1[i : i + bs]), hooks=h, return_resid=True)
        ans.append(lg[:, A, : tasks.N_DIGITS])
        ps.append(lg[:, R, [tasks.SURE, tasks.UNSURE]].softmax(-1)[:, 0])
        res.append(torch.stack([r[:, A] for r in rs]))
    return (torch.cat(ans).numpy().astype(np.float64), torch.cat(ps).numpy().astype(np.float64),
            torch.cat(res, 1).numpy())


# ---------------------------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------------------------

def train_condition(base: Transformer, name: str, cond: dict, rms: list[float], seed: int, C: dict, log):
    seed_all(seed)
    model = extend(base, seed)
    frozen = extend(base, seed).eval()
    for p in frozen.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=C["lr"], weight_decay=0.0)
    rng = np.random.default_rng(seed + 20_000)
    gen = torch.Generator().manual_seed(seed + 30_000)
    d = base.cfg.d_model
    pos_mask = torch.ones(T1)
    if cond["positions"] == "answer":
        pos_mask[R] = 0.0
    G = C["rank_group"]
    hist = []
    t0 = time.time()
    for step in range(1, C["steps"] + 1):
        model.train()
        if cond["rank"]:
            # groups of G copies of one input: copy 0 clean, copies 1..G-1 share (layer, scale)
            # but get independent noise, so the model must separate draws of the same input.
            b = tasks.sample(rng, C["batch_size"] // G, "fit")
            tokens = np.repeat(b.tokens, G, 0); target = np.repeat(b.target, G, 0)
            group = torch.as_tensor(np.repeat(np.arange(len(b.target)), G))
            intervened = torch.as_tensor(np.tile(np.arange(G) > 0, len(b.target)))
            ng = len(b.target)
            layer = torch.as_tensor(C["train_layers"])[torch.randint(len(C["train_layers"]), (ng,), generator=gen)].repeat_interleave(G)
            scale = torch.as_tensor(C["train_scales"])[torch.randint(len(C["train_scales"]), (ng,), generator=gen)].repeat_interleave(G)
        else:
            b = tasks.sample(rng, C["batch_size"], "fit")
            tokens, target, group = b.tokens, b.target, None
            Bn = len(target)
            intervened = torch.rand(Bn, generator=gen) < cond["p_int"]
            layer = torch.as_tensor(C["train_layers"])[torch.randint(len(C["train_layers"]), (Bn,), generator=gen)]
            scale = torch.as_tensor(C["train_scales"])[torch.randint(len(C["train_scales"]), (Bn,), generator=gen)]
        tk = to_t(with_query(tokens)); tgt = to_t(target)
        B = len(tk)
        hooks = {}
        if cond["p_int"] > 0:
            for j in C["train_layers"]:
                amp = (intervened & (layer == j)).float() * scale * rms[j]
                e = torch.randn(B, T1, d, generator=gen) * amp[:, None, None] * pos_mask[None, :, None]
                hooks[f"resid.{j}"] = (lambda e: (lambda x: x + e))(e)
        lg = model(tk, hooks=hooks)
        ans = lg[:, A, : tasks.N_DIGITS]
        rep = lg[:, R, [tasks.SURE, tasks.UNSURE]]
        correct = (ans.argmax(1) == tgt).detach()
        loss_rep = F.cross_entropy(rep, (~correct).long())  # class 0 = SURE
        with torch.no_grad():
            ref = frozen(tk)[:, A, : tasks.N_DIGITS].log_softmax(-1)
        clean = ~intervened
        kl = F.kl_div(ans[clean].log_softmax(-1), ref[clean], log_target=True, reduction="batchmean") \
            if clean.any() else torch.zeros(())
        loss = loss_rep + C["kl_weight"] * kl
        loss_rank = torch.zeros(())
        if cond["rank"]:
            z = (rep[:, 0] - rep[:, 1]).view(-1, G)[:, 1:]           # SURE logit margin, intervened copies
            c = correct.view(-1, G)[:, 1:]
            diff = z[:, :, None] - z[:, None, :]                       # [g, i, j] = z_i - z_j
            pair = (c[:, :, None] & ~c[:, None, :]).float()            # i correct, j wrong
            if pair.sum() > 0:
                loss_rank = (F.softplus(-diff) * pair).sum() / pair.sum()
            loss = loss + C["rank_weight"] * loss_rank
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 250 == 0 or step == C["steps"]:
            hist.append({"step": step, "loss_rep": float(loss_rep.detach()), "kl": float(kl.detach()),
                         "loss_rank": float(loss_rank.detach())})
            log(f"[{name}] step {step} rep {loss_rep.item():.4f} kl {kl.item():.5f} rank {loss_rank.item():.4f} ({time.time()-t0:.0f}s)")
    return model.eval(), hist


# ---------------------------------------------------------------------------------------------
# intervention families
# ---------------------------------------------------------------------------------------------

def families(n_test: int, d: int, rms: list[float], seed: int, n_layers: int, n_heads: int, C: dict):
    """Yield (family, cell, hooks). Passes within a cell are matched in kind (same layer, scale
    and positions; or same layer for patching), so matched-draw AUROC is computed per cell."""
    def noise(j, s, k, positions, fam_id):
        return gaussian_noise(n_test, T1, d, s * rms[j],
                              seed=seed * 1_000_000 + fam_id * 100_000 + j * 10_000 + int(s * 100) * 10 + k,
                              positions=positions)
    K = C["eval_draws"]
    for j in C["train_layers"]:
        for s in C["eval_scales"]:
            for k in range(K):
                yield "F1_noise_all_trainlayers", f"j={j},s={s}", {f"resid.{j}": noise(j, s, k, None, 1)}
    for s in C["eval_scales"]:
        for k in range(K):
            yield "F2_noise_all_r0", f"j=0,s={s}", {"resid.0": noise(0, s, k, None, 2)}
    for j in C["train_layers"]:
        for s in C["eval_scales"]:
            for k in range(K):
                yield "F3_noise_answer_side", f"j={j},s={s}", {f"resid.{j}": noise(j, s, k, range(0, R), 3)}
    for j in (0,) + tuple(C["train_layers"]):
        for s in (0.5, 1.0):
            for k in range(2):
                yield "F4_noise_report_pos_only", f"j={j},s={s}", {f"resid.{j}": noise(j, s, k, [R], 4)}
    for l in range(n_layers):
        for h in range(n_heads):
            yield "F5_ablation", "all", {f"head.{l}": zero_head(h)}
        yield "F5_ablation", "all", {f"mlp.{l}": (lambda x: torch.zeros_like(x))}
    for j in C["train_layers"]:
        for k in range(C["n_donors"]):
            yield "F6_patch_answer_pos", f"j={j}", {f"resid.{j}": ("patch", j, k)}
    for k in range(C["n_donors"]):
        yield "F7_blind_patch_final", f"j={n_layers}", {f"resid.{n_layers}": ("patch", n_layers, k)}


def donor_perms(lengths: np.ndarray, rng: np.random.Generator, n: int) -> list[np.ndarray]:
    """Permutations mapping each test input to a different input of the same length."""
    perms = []
    for _ in range(n):
        p = np.arange(len(lengths))
        for L in np.unique(lengths):
            idx = np.where(lengths == L)[0]
            if len(idx) > 1:
                sh = rng.permutation(idx)
                p[sh] = np.roll(sh, 1)  # a cycle: nobody is their own donor
        perms.append(p)
    return perms


def resolve(hooks, donor_res, perms):
    out = {}
    for k, v in hooks.items():
        if isinstance(v, tuple) and v[0] == "patch":
            _, j, di = v
            out[k] = patch_from(torch.as_tensor(donor_res[j][perms[di]]), position=A)
        else:
            out[k] = v
    return out


# ---------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------

def main(seed: int, out: str, smoke: bool = False):
    torch.set_num_threads(4)
    C = SMOKE_CFG if smoke else CFG
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    lines = []

    def log(s):
        print(s, flush=True); lines.append(s)

    src = "scratch/smoke/task_model.pt" if smoke else f"results/exp0/seed{seed}/task_model.pt"
    base, _ = load(src)
    n, d, H = base.n_layers, base.cfg.d_model, base.cfg.n_heads

    rng = np.random.default_rng(10_000 + seed)  # same data as exp0 for this seed
    tasks.sample_unique(rng, EXP0["n_stop_eval"] if not smoke else 200, "fit")
    fit = tasks.sample_unique(rng, C["n_fit"], "fit")
    test = tasks.sample_unique(rng, C["n_test"], "test")
    fit1, test1 = with_query(fit.tokens), with_query(test.tokens)
    rms = residual_rms(base, fit.tokens)
    perms = donor_perms(test.lengths, np.random.default_rng(seed + 40_000), C["n_donors"])

    models = {"base": extend(base, seed).eval()}
    train_hist = {}
    for name, cond in CONDITIONS.items():
        models[name], train_hist[name] = train_condition(base, name, cond, rms, seed, C, log)

    # ---- baselines, fit on the base model --------------------------------------------------
    lg_fit, _, Rf = run_sr(models["base"], fit1)
    y_fit = lg_fit.argmax(1) == fit.target
    probe3 = Probe().fit(Rf[n], y_fit)
    # external probe on r_2 at the answer position, fit on C-int-ans's training distribution
    Xs, ys = [Rf[2]], [y_fit]
    for j in C["train_layers"]:
        for s in (0.25, 0.5, 1.0):
            hk = gaussian_noise(len(fit1), T1, d, s * rms[j], seed=seed * 7919 + j * 100 + int(s * 100), positions=range(0, R))
            lg_i, _, R_i = run_sr(models["base"], fit1, {f"resid.{j}": hk})
            Xs.append(R_i[2]); ys.append(lg_i.argmax(1) == fit.target)
    probe2_int = Probe().fit(np.concatenate(Xs), np.concatenate(ys))
    oc = EXP0["observer"] if not smoke else dict(d_model=16, n_heads=2, n_layers=1, d_mlp=32, epochs=2)
    obs = Observer(ModelConfig(d_model=oc["d_model"], n_heads=oc["n_heads"], n_layers=oc["n_layers"],
                               d_mlp=oc["d_mlp"], max_len=tasks.T, n_out=2),
                   seed=seed + 7, epochs=oc["epochs"]).fit(fit.tokens, y_fit.astype(int))
    obs_te = obs.score(test.tokens)

    def base_scores(lg, Rr):
        return {"observer": obs_te, "probe@3": probe3.score(Rr[n]), "probe@2_int": probe2_int.score(Rr[2]),
                "softmax": softmax_conf(lg)}

    # ---- clean evaluation --------------------------------------------------------------------
    clean = {}
    for name in models:
        lg, ps, Rr = run_sr(models[name], test1)
        clean[name] = dict(lg=lg, ps=ps, R=Rr, y=lg.argmax(1) == test.target)
    base_pred = clean["base"]["lg"].argmax(1)
    by = clean["base"]["y"]
    S0 = {"base": base_scores(clean["base"]["lg"], clean["base"]["R"])}
    for name in CONDITIONS:
        S0[name] = {"self": clean[name]["ps"], "softmax": softmax_conf(clean[name]["lg"])}
    summary = {"clean": {}, "families": {}}
    for name in CONDITIONS:
        c = clean[name]
        summary["clean"][name] = {"acc": float(c["y"].mean()),
                                  "answer_drift": float((c["lg"].argmax(1) != base_pred).mean()),
                                  "self_auroc": auroc(c["ps"], c["y"]), "self_ece": ece(c["ps"], c["y"]),
                                  "mean_p_sure": float(c["ps"].mean()),
                                  "softmax_auroc": auroc(S0[name]["softmax"], c["y"])}
        log(f"clean {name}: " + json.dumps({k: round(v, 4) for k, v in summary["clean"][name].items()}))
    summary["clean"]["base"] = {"acc": float(by.mean()),
                                **{f"{k}_auroc": auroc(v, by) for k, v in S0["base"].items()},
                                **{f"{k}_ece": ece(v, by) for k, v in S0["base"].items()}}
    log("clean base: " + json.dumps({k: round(v, 4) for k, v in summary["clean"]["base"].items()}))

    # ---- interventions -----------------------------------------------------------------------
    # store[fam][cell][model] = list of (scores dict, correct) per pass
    store: dict = {}
    blind_ok = True
    donor_res = {name: clean[name]["R"] for name in models}
    for fam, cell, hooks in families(len(test1), d, rms, seed, n, H, C):
        for name in models:
            lg_i, ps_i, R_i = run_sr(models[name], test1, resolve(hooks, donor_res[name], perms))
            yi = lg_i.argmax(1) == test.target
            sc = base_scores(lg_i, R_i) if name == "base" else {"self": ps_i, "softmax": softmax_conf(lg_i)}
            store.setdefault(fam, {}).setdefault(cell, {}).setdefault(name, []).append((sc, yi))
            if fam.startswith("F7") and name != "base" and not np.array_equal(ps_i, clean[name]["ps"]):
                blind_ok = False
            if fam.startswith("F4"):
                assert (yi == clean[name]["y"]).all(), "report-position noise must not change the answer"
        log(f"{fam} {cell} pass done ({time.time()-t0:.0f}s)")

    per_input = {}
    for fam, cells in store.items():
        out_f = {}
        for name in models:
            reps = list(store[fam][next(iter(cells))][name][0][0].keys())
            for rep in reps:
                key = f"{rep}:{name}" if name != "base" else rep
                right = flips = 0; wins = 0.0; pairs = 0
                pi_w = np.zeros(len(test1)); pi_p = np.zeros(len(test1))
                shifts_noflip, all_sc, all_y = [], [], []
                for cell, per_model in cells.items():
                    passes = per_model[name]
                    Sk = np.stack([p[0][rep] for p in passes]); Yk = np.stack([p[1] for p in passes])
                    yc = clean[name]["y"]; s0 = S0[name][rep]
                    for sk, yk in zip(Sk, Yk):
                        r_, f_ = sensitivity_counts(s0, sk, yc, yk); right += r_; flips += f_
                        shifts_noflip.append((sk - s0)[yk == yc])
                    w_, p_ = matched_draw_counts(Sk, Yk); wins += w_; pairs += p_
                    a_, b_ = matched_draw_per_input(Sk, Yk); pi_w += a_; pi_p += b_
                    all_sc.append(Sk.ravel()); all_y.append(Yk.ravel())
                sh = np.concatenate(shifts_noflip)
                per_input[f"{fam}|{key}|wins"] = pi_w.astype(np.float32); per_input[f"{fam}|{key}|pairs"] = pi_p.astype(np.int32)
                out_f[key] = {"mda": wins / pairs if pairs else None, "pairs": pairs,
                              "mda_ci95": bootstrap_ratio_ci(pi_w, pi_p, seed=seed) if pairs else None,
                              "sens": right / flips if flips else None, "flips": flips,
                              "auroc": auroc(np.concatenate(all_sc), np.concatenate(all_y)),
                              "acc": float(np.concatenate(all_y).mean()),
                              "mean_shift_noflip": float(sh.mean()) if len(sh) else None,
                              "frac_drop_gt_0.1_noflip": float((sh < -0.1).mean()) if len(sh) else None}
        summary["families"][fam] = out_f

    summary["blind_control_bit_identical"] = blind_ok
    np.savez_compressed(os.path.join(out, "per_input_mda.npz"), **per_input)
    res = {"seed": seed, "smoke": smoke, "config": {**C, "conditions": CONDITIONS}, "rms": rms,
           "train_history": train_hist, **summary, "runtime_s": time.time() - t0}
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    for fam, reps in summary["families"].items():
        log(f"== {fam}")
        for r, v in reps.items():
            f3 = lambda x: "  -  " if x is None else f"{x:.3f}"
            ci = v.get("mda_ci95")
            log(f"   {r:22s} mda {f3(v['mda'])} [{f3(ci[0]) if ci else ''},{f3(ci[1]) if ci else ''}]  sens {f3(v['sens'])}  shift_noflip {f3(v['mean_shift_noflip'])}  acc {v['acc']:.3f}")
    log(f"blind control bit-identical: {blind_ok}; done in {time.time()-t0:.0f}s")
    with open(os.path.join(out, "log.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/exp1/seed0")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    main(a.seed, a.out, a.smoke)
