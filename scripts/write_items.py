"""Write results/exp2/items.json: the MMLU item ids in each pool (per tokenizer family, because the
256-token length filter uses the target model's tokenizer) and the ids excluded as
position-dependent (addendum 4). Checks the test pools against the ids stored with the results.

    python -m scripts.write_items
"""
import json

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

from experiments.exp2 import MMLU, PLAN, PLAN_7B, position_dependent_ids
from mirror import llm

TOKENIZERS = {"qwen2.5": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
              "olmo2": ("allenai/OLMo-2-1124-7B", "7df9a82518afdecae4e8c026b27adccc8c1f0032")}
CHECK = {"qwen2.5": [("qwen1.5b-instruct", 1000), ("qwen7b-instruct", 600)], "olmo2": [("olmo2-7b-instruct", 600)]}

ds = load_dataset(MMLU[0], MMLU[1], revision=MMLU[2])
items = llm.build_items(ds["test"])
excluded = sorted(position_dependent_ids())
out = {"mmlu": {"repo": MMLU[0], "config": MMLU[1], "revision": MMLU[2]},
       "position_dependent_excluded": excluded, "pools": {}}
for fam, (repo, rev) in TOKENIZERS.items():
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    pl = llm.pools(items, tok, PLAN["max_item_tokens"], PLAN["n_cal"], PLAN["n_fit"], PLAN["n_test"])
    out["pools"][fam] = {"tokenizer": f"{repo}@{rev}", "n_items_after_length_filter": pl["n_ok"],
                         "cal": [it.id for it in pl["cal"]], "fit": [it.id for it in pl["fit"]],
                         "fit_noise": [it.id for it in pl["fit"][:PLAN["n_fit_noise"]]],
                         "test": [it.id for it in pl["test"]],
                         "test_600_for_7b_models": [it.id for it in pl["test"][:PLAN_7B["n_test"]]]}
    for model, n in CHECK[fam]:
        stored = np.load(f"results/exp2/{model}/per_input.npz")["ids"].astype(str).tolist()
        assert stored == out["pools"][fam]["test"][:n], f"{model}: stored test ids differ from the rebuilt pool"
        print(f"{model}: {n} stored test ids match the rebuilt pool")
with open("results/exp2/items.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print({fam: {k: len(v) for k, v in p.items() if isinstance(v, list)} for fam, p in out["pools"].items()}, len(excluded), "excluded")
