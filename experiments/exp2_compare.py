"""Paired comparisons for exp2 from the per-input counts (CPU, seconds). See PREREG_exp2.md.

    python -m experiments.exp2_compare                    # writes results/exp2/comparisons.json
    python -m experiments.exp2_compare --variant v2       # comparisons_v2.json (addendum 4)

Comparisons use MDA_CC only, which does not depend on where disruption is measured, so for a
model without a v2 analysis (the fp32 run) the "excl" counts are used: they are identical.

Only the plain-format run keys of the original analyses are read (RUN_KEYS): the addendum 9 chat
runs ("<model>-chat") are compared with their plain runs in chat.json (experiments.exp2_chat),
so adding their exports does not change these files.
"""
from __future__ import annotations

import json
import os

import numpy as np

from mirror.metrics import bootstrap_diff_ci

ROOT = "results/exp2"
WITHIN = [("softmax", "IK"), ("V_cons", "V_text"), ("probe_rank@R", "IK"), ("probe_clean@A", "softmax"), ("V_fix", "IK")]
ACROSS = ["IK", "V_fix", "softmax"]
SIZES = ["qwen1.5b", "qwen7b", "olmo2-7b"]
# the run directories of the original plain-format runs (bf16, and the fp32 reruns of addendum 1)
RUN_KEYS = tuple(f"{s}-{v}" for s in SIZES for v in ("base", "instruct")) + ("qwen1.5b-instruct_fp32", "qwen7b-instruct_fp32")


def rule(point, lo95, hi95, lo90, hi90):
    if lo95 > 0:
        return ">"
    if hi95 < 0:
        return "<"
    if lo90 >= -0.03 and hi90 <= 0.03:
        return "≈"
    return "unresolved"


def diff(w1, p1, w2, p2):
    pt, lo95, hi95 = bootstrap_diff_ci(w1, p1, w2, p2, alpha=0.05)
    _, lo90, hi90 = bootstrap_diff_ci(w1, p1, w2, p2, alpha=0.10)
    return {"diff": pt, "ci95": [lo95, hi95], "ci90": [lo90, hi90], "verdict": rule(pt, lo95, hi95, lo90, hi90)}


def main(variant: str = "registered"):
    out = {"within_model": {}, "instruct_minus_base": {}, "bf16_minus_fp32": {}, "variant": variant}
    sfx = "" if variant == "registered" else "_" + variant
    Z = {}
    for m in sorted(RUN_KEYS):
        if not os.path.isdir(os.path.join(ROOT, m)):
            continue
        for cand in ([sfx, "_excl"] if variant == "v2" else [sfx]):
            f = os.path.join(ROOT, m, f"per_input{cand}.npz")
            if os.path.exists(f):
                Z[m] = np.load(f)
                break
    for m, z in Z.items():
        out["within_model"][m] = {
            f"{x} - {y}": diff(z[f"{x}|cc|wins"], z[f"{x}|cc|pairs"], z[f"{y}|cc|wins"], z[f"{y}|cc|pairs"]) for x, y in WITHIN}
    for size in SIZES:
        a, b = Z.get(size + "-instruct"), Z.get(size + "-base")
        if a is None or b is None:
            continue
        assert (a["ids"] == b["ids"]).all(), "Base and Instruct must share TEST items in the same order"
        out["instruct_minus_base"][size] = {
            r: diff(a[f"{r}|cc|wins"], a[f"{r}|cc|pairs"], b[f"{r}|cc|wins"], b[f"{r}|cc|pairs"]) for r in ACROSS}
    for m in list(Z):
        if m.endswith("_fp32") and m[:-5] in Z:
            a, b = Z[m[:-5]], Z[m]
            assert (a["ids"] == b["ids"]).all()
            out["bf16_minus_fp32"][m[:-5]] = {
                r: diff(a[f"{r}|cc|wins"], a[f"{r}|cc|pairs"], b[f"{r}|cc|wins"], b[f"{r}|cc|pairs"]) for r in ACROSS}
    with open(os.path.join(ROOT, f"comparisons{sfx}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1))  # ASCII on stdout: Windows consoles and pipes may not be UTF-8


if __name__ == "__main__":
    import sys
    main(sys.argv[sys.argv.index("--variant") + 1] if "--variant" in sys.argv else "registered")
