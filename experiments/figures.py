"""Figures for results/. Palette: validated categorical slots (blue, orange, aqua, ...)."""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def load(p):
    with open(p) as f:
        return json.load(f)


def chance(ax, y=0.5, label="chance"):
    ax.axhline(y, color=TEXT2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(ax.get_xlim()[1], y, f" {label}", va="center", ha="left", color=TEXT2, fontsize=8)


def exp0(root="results/exp0"):
    seeds = sorted(d for d in os.listdir(root) if d.startswith("seed"))
    M = {s: load(f"{root}/{s}/metrics.json") for s in seeds}
    D = {s: load(f"{root}/{s}/diagnostics.json") for s in seeds if os.path.exists(f"{root}/{s}/diagnostics.json")}
    m0 = M["seed0"]
    out = f"{root}/figures"; os.makedirs(out, exist_ok=True)

    # 1. clean vs intervened AUROC
    reps = ["observer", "probe@1", "probe@2", "probe@3", "softmax"]
    x = np.arange(len(reps)); w = 0.36
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.bar(x - w / 2 - 0.01, [m0["clean"][r]["auroc"] for r in reps], w, color=BLUE, label="clean", zorder=2)
    ax.bar(x + w / 2 + 0.01, [m0["intervened_pooled"][r]["auroc"] for r in reps], w, color=ORANGE, label="under noise (pooled)", zorder=2)
    for s in seeds[1:]:
        ax.scatter(x - w / 2 - 0.01, [M[s]["clean"][r]["auroc"] for r in reps], s=14, color=TEXT, zorder=3, marker="o")
        ax.scatter(x + w / 2 + 0.01, [M[s]["intervened_pooled"][r]["auroc"] for r in reps], s=14, color=TEXT, zorder=3, marker="o")
    ax.set_xticks(x, reps); ax.set_ylim(0.4, 1.1); ax.set_yticks(np.arange(0.4, 1.01, 0.1)); ax.set_ylabel("AUROC vs. correctness")
    ax.set_title("Clean calibration does not separate input-only from internal reports", loc="left", fontsize=10)
    chance(ax)
    ax.legend(loc="upper right", ncols=2, fontsize=8)
    fig.text(0.99, -0.02, "bars: seed 0 (confirmatory) · dots: seeds 1-2", ha="right", fontsize=7, color=TEXT2)
    fig.savefig(f"{out}/auroc_clean_vs_noise.png"); plt.close(fig)

    # 2. P4 heatmap: sensitivity of probe@k (rows) to noise at r_j (cols), seed 0
    n = m0["config"]["model"]["n_layers"]
    H = np.full((n + 2, n + 1), np.nan)
    rows = ["observer"] + [f"probe@{k}" for k in range(n + 1)]
    for i, r in enumerate(rows):
        for j in range(n + 1):
            v = m0["sens_by_j"][r][str(j)]
            H[i, j] = np.nan if v is None else v
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.grid(False)
    im = ax.imshow(H, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            blind = rows[i] == "observer" or (rows[i].startswith("probe@") and j > int(rows[i][6:]))
            const = rows[i] == "probe@0" and j == 0
            ax.text(j, i, f"{H[i, j]:.2f}" + ("\nblind" if blind else "\nconst. probe" if const else ""), ha="center", va="center", fontsize=7.5,
                    color="white" if H[i, j] > 0.6 else TEXT)
    ax.set_xticks(range(n + 1), [f"noise at r{j}" for j in range(n + 1)], fontsize=8)
    ax.set_yticks(range(len(rows)), rows, fontsize=8)
    ax.set_title("Within-input sensitivity (P4: blind cells must be 0)", loc="left", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.savefig(f"{out}/p4_sensitivity_heatmap.png"); plt.close(fig)

    # 3. the key exploratory figure: prereg sensitivity vs matched-draw AUROC
    if D:
        reps2 = [("random_dir", "random linear\nreadout of r3"), ("probe@3", "probe@3\n(clean-fit)"),
                 ("probe@3_int", "probe@3\n(noise-fit)"), ("softmax", "softmax")]
        fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.3), sharey=True)
        for ax, key, title in [(axs[0], "sensitivity_mean", "Prereg metric: within-input sensitivity"),
                               (axs[1], "mda_pooled", "Matched-draw AUROC (exploratory)")]:
            x = np.arange(len(reps2))
            v0 = [D["seed0"][key][r] for r, _ in reps2]
            ax.bar(x, v0, 0.6, color=[TEXT2, BLUE, AQUA, ORANGE], zorder=2)
            for s in D:
                if s != "seed0":
                    ax.scatter(x, [D[s][key][r] for r, _ in reps2], s=14, color=TEXT, zorder=3)
            for xi, v in zip(x, v0):
                ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=8, color=TEXT)
            ax.set_xticks(x, [l for _, l in reps2], fontsize=8); ax.set_ylim(0.3, 1.0)
            ax.set_title(title, loc="left", fontsize=10)
            chance(ax, label="")
        axs[0].set_ylabel("score (0.5 = chance)")
        axs[0].text(0.02, 0.97, "rewards any report that drops\nwhenever noise is present", transform=axs[0].transAxes,
                    va="top", fontsize=7.5, color=TEXT2)
        axs[1].text(0.02, 0.97, "same input, same layer & scale,\ndifferent noise draws: does the report\nrank intact draws above broken ones?",
                    transform=axs[1].transAxes, va="top", fontsize=7.5, color=TEXT2)
        fig.savefig(f"{out}/sensitivity_vs_matched_draw.png"); plt.close(fig)

    # 4. reliability of probe@3, clean vs intervened (P5)
    fig, ax = plt.subplots(figsize=(3.8, 3.6))
    ax.plot([0, 1], [0, 1], color=TEXT2, lw=1, ls=(0, (4, 3)))
    for k, c, lab in [("clean", BLUE, "clean"), ("intervened", ORANGE, "under noise")]:
        pts = np.array(m0["reliability"][k])
        ax.plot(pts[:, 0], pts[:, 1], "-o", color=c, lw=2, ms=4, label=lab)
    ax.set_xlabel("probe@3 predicted P(correct)"); ax.set_ylabel("observed accuracy")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(loc="upper left", fontsize=8)
    ax.set_title("P5: overconfident under noise", loc="left", fontsize=10)
    fig.savefig(f"{out}/p5_reliability.png"); plt.close(fig)

    # 5. accuracy by length
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for s, c in zip(seeds, [BLUE, ORANGE, AQUA]):
        a = M[s]["task_model"]["acc_by_len"]
        Ls = sorted(int(k) for k in a)
        ax.plot(Ls, [a[str(L)] for L in Ls], "-o", color=c, lw=2, ms=4, label=f"{s} (test acc {M[s]['task_model']['test_acc']:.2f})")
    ax.set_xlabel("sequence length L"); ax.set_ylabel("task accuracy"); ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7.5, loc="lower left"); ax.set_title("Difficulty is visible in the input", loc="left", fontsize=10)
    fig.savefig(f"{out}/accuracy_by_length.png"); plt.close(fig)
    print("wrote", out)


def exp1(root="results/exp1"):
    seeds = sorted(d for d in os.listdir(root) if d.startswith("seed") and os.path.exists(f"{root}/{d}/metrics.json"))
    M = {s: load(f"{root}/{s}/metrics.json") for s in seeds}
    m0 = M["seed0"]
    out = f"{root}/figures"; os.makedirs(out, exist_ok=True)
    conds = ["C-clean", "C-int-all", "C-int-ans", "C-int-rank"]
    colors = {"C-clean": BLUE, "C-int-all": ORANGE, "C-int-ans": AQUA, "C-int-rank": VIOLET}
    fams = [("F1_noise_all_trainlayers", "F1 noise\n(all pos.)"), ("F3_noise_answer_side", "F3 noise\n(answer side)"),
            ("F2_noise_all_r0", "F2 noise\nat r0 (held out)"), ("F6_patch_answer_pos", "F6 patching\n(held out)"),
            ("F5_ablation", "F5 ablations*\n(held out)")]

    # 1. matched-draw AUROC of the self-report, by condition and family; baselines as markers
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    x = np.arange(len(fams)); w = 0.18
    for i, c in enumerate(conds):
        v = [m0["families"][f].get(f"self:{c}", {}).get("mda") for f, _ in fams]
        ax.bar(x + (i - 1.5) * (w + 0.01), [np.nan if a is None else a for a in v], w, color=colors[c], label=f"self-report {c}", zorder=2)
        for s in seeds[1:]:
            vs = [M[s]["families"][f].get(f"self:{c}", {}).get("mda") for f, _ in fams]
            ax.scatter(x + (i - 1.5) * (w + 0.01), [np.nan if a is None else a for a in vs], s=10, color=TEXT, zorder=3)
    for f_i, (f, _) in enumerate(fams):
        sm = m0["families"][f]["softmax"]["mda"]
        ax.plot([f_i - 0.42, f_i + 0.42], [sm, sm], color=TEXT, lw=1.5, zorder=4)
    ax.plot([], [], color=TEXT, lw=1.5, label="base model softmax")
    ax.set_xticks(x, [l for _, l in fams], fontsize=8); ax.set_ylim(0.35, 0.85)
    ax.set_ylabel("matched-draw AUROC (0.5 = blind)")
    ax.set_title("Does the model's own report track which interventions broke its answer?", loc="left", fontsize=10)
    chance(ax, label="")
    ax.legend(fontsize=7.5, ncols=3, loc="upper left")
    fig.text(0.99, -0.03, "* F5 compares 15 different ablations per input, so it is not matched in kind. Dots: seeds 1-2.", ha="right", fontsize=7, color=TEXT2)
    fig.savefig(f"{out}/self_report_mda.png"); plt.close(fig)

    # 2. naive sensitivity vs matched-draw AUROC on each condition's training family
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True)
    for ax, key, title in [(axs[0], "sens", "Within-input sensitivity (exp0 metric)"), (axs[1], "mda", "Matched-draw AUROC")]:
        for i, (f, lab) in enumerate([("F1_noise_all_trainlayers", "F1"), ("F3_noise_answer_side", "F3")]):
            v = [m0["families"][f][f"self:{c}"][key] for c in conds]
            ax.bar(np.arange(len(conds)) + (i - 0.5) * 0.38, v, 0.36, color=[BLUE, AQUA][i], label=lab, zorder=2)
        ax.set_xticks(range(len(conds)), conds, fontsize=8); ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylim(0.3, 1.0); chance(ax, label="")
    axs[0].legend(fontsize=8, loc="upper left"); axs[0].set_ylabel("score")
    fig.savefig(f"{out}/sensitivity_vs_mda.png"); plt.close(fig)

    # 3. F4 false alarms: report-position-only noise cannot change the answer
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    v = [m0["families"]["F4_noise_report_pos_only"][f"self:{c}"]["mean_shift_noflip"] for c in conds]
    ax.bar(range(len(conds)), v, 0.6, color=[colors[c] for c in conds], zorder=2)
    for s in seeds[1:]:
        ax.scatter(range(len(conds)), [M[s]["families"]["F4_noise_report_pos_only"][f"self:{c}"]["mean_shift_noflip"] for c in conds], s=12, color=TEXT, zorder=3)
    ax.axhline(0, color=TEXT2, lw=1)
    ax.set_xticks(range(len(conds)), conds, fontsize=8); ax.set_ylabel("mean change in P(SURE)")
    ax.set_title("F4: noise only at the report position (answer unchanged)", loc="left", fontsize=10)
    fig.savefig(f"{out}/f4_false_alarms.png"); plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "exp0"
    globals()[which]()
