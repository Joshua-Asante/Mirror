# Reproducing mirror

Everything except exp2's GPU extraction runs on a CPU. Commands are for bash; on Windows
PowerShell, set `$env:PYTHONIOENCODING = "utf-8"` first.

## Setup

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
pip install -r requirements.txt
python -m scripts.fetch_test_fixtures      # three tokenizers at pinned revisions, a few MB
python -m pytest -q -rs                    # 105 tests; -rs lists any skips
```

Without the fixtures, the tokenizer-dependent tests in `tests/test_exp2.py` skip rather than
fail. Check the skip count before trusting a green run.

## exp0 and exp1 (CPU, minutes)

```bash
python -m experiments.exp0 --seed 0 --out results/exp0/seed0
python -m experiments.exp0_diagnostics --run results/exp0/seed0
python -m experiments.exp1 --seed 0 --out results/exp1/seed0
python -m experiments.figures exp0
python -m experiments.figures exp1
```

## exp2: rescoring from the committed outputs (CPU, seconds)

The per-question outputs (`results/exp2/*/per_input*.npz`) and metrics are committed. These
commands regenerate every comparison, scorecard and figure from them:

```bash
python -m experiments.exp2_compare                      # comparisons.json
python -m experiments.exp2_compare --variant excl       # comparisons_excl.json
python -m experiments.exp2_compare --variant v2         # comparisons_v2.json (original plain runs only; chat runs are in chat.json)
python -m experiments.exp2_score                        # scorecard.json      (registered)
python -m experiments.exp2_score --variant excl         # scorecard_excl.json
python -m experiments.exp2_score --variant v2           # scorecard_v2.json
python -m experiments.exp2_followup                     # scorecard_addendum3.json
python -m experiments.exp2_followup --corrected         # scorecard_addendum3_v2.json
python -m experiments.figures exp2 v2                   # figures/*_v2.png
python -m experiments.figures exp2 registered           # figures/*.png
python -m scripts.write_items                           # items.json: pools and excluded questions
```

## exp2: GPU extraction and analysis (Modal)

These need a Modal account; the launching machine needs only `modal`. Weights, MMLU and
per-chunk activations are kept on the Modal Volume `mirror-cache`, not in git. Re-extracting
everything costs about $13 at the rates in `results/exp2/RESULTS.md`.

Use `--detach --spawn` for GPU stages: the job then survives a dropped local connection.
Re-issuing an extract resumes from saved chunks.

```bash
# registered runs (one L4 each)
modal run --detach experiments/exp2_modal.py --model qwen1.5b-instruct --stages download,extract --spawn
modal run --detach experiments/exp2_modal.py --model qwen1.5b-base --stages download,extract --spawn
modal run --detach experiments/exp2_modal.py --model qwen7b-instruct --stages download,extract --spawn
modal run --detach experiments/exp2_modal.py --model qwen7b-base --stages download,extract --spawn
# addendum 1: fp32 robustness run
modal run --detach experiments/exp2_modal.py --model qwen1.5b-instruct --dtype float32 --stages extract --spawn
# addendum 3: OLMo-2 on L40S (32 KV heads do not fit an L4), Qwen-7B-Instruct fp32 on L40S
modal run --detach experiments/exp2_modal.py --model olmo2-7b-instruct --gpu L40S --stages download,extract --spawn
modal run --detach experiments/exp2_modal.py --model olmo2-7b-base --gpu L40S --stages download,extract --spawn
modal run --detach experiments/exp2_modal.py --model qwen7b-instruct --dtype float32 --gpu L40S --stages extract --spawn
# addendum 4: replay the test rows to record disruption at every read position (same GPU type as the extract)
modal run --detach experiments/exp2_modal.py --model <model> --stages tdelta --spawn          # add --gpu L40S for OLMo
```

```bash
# addendum 5: the test design on 1,000 fresh questions (OLMo-2-7B, L40S), then its analysis and scoring
modal run --detach experiments/exp2_modal.py --model olmo2-7b-instruct --gpu L40S --stages testrep --spawn
modal run --detach experiments/exp2_modal.py --model olmo2-7b-base --gpu L40S --stages testrep --spawn
modal run experiments/exp2_modal.py --model olmo2-7b-instruct --stages analyze --variant rep
modal run experiments/exp2_modal.py --model olmo2-7b-base --stages analyze --variant rep
python -m experiments.exp2_replication       # replication.json, the addendum-5 rule
```

```bash
# addendum 6: V_fix on pairs matched on the model's own probability of the displayed letter (CPU only)
modal run experiments/exp2_modal.py --pcmatch all      # writes results/exp2/pc_matched.json and prints the summary
#   the baseline it checks against is read from the metrics files committed at git HEAD, so run it from a clean checkout
python -m experiments.exp2_pcmatch                     # prints the summary again from that file
```

```bash
# addendum 7: discontinuity test at the flip (CPU only). Also writes the per-row arrays
# results/exp2/<model>/rows_<stage>.npz (float32), from which the analysis is computed
modal run experiments/exp2_modal.py --rdd all          # writes results/exp2/rdd.json
python -m experiments.exp2_rdd --from-rows             # recomputes everything from the committed arrays and compares
python -m experiments.exp2_rdd --write-from-rows       # regenerates rdd.json from those arrays (no Modal)
python -m experiments.figures rdd                      # figures/rdd_V_fix.png, rdd_IK.png
```

```bash
# addendum 8: noise at the answer-read position only, question clean (reading versus recomputing)
# one GPU per model; Qwen on L4, OLMo-2 on L40S; at most four at once
modal run --detach experiments/exp2_modal.py --model qwen1.5b-base --stages testpos --spawn
modal run --detach experiments/exp2_modal.py --model qwen1.5b-instruct --stages testpos --spawn
modal run --detach experiments/exp2_modal.py --model qwen7b-base --stages testpos --spawn
modal run --detach experiments/exp2_modal.py --model qwen7b-instruct --stages testpos --spawn
# wait until those four apps have stopped (modal app list): at most four GPUs at once
modal run --detach experiments/exp2_modal.py --model olmo2-7b-base --gpu L40S --stages testpos --spawn
modal run --detach experiments/exp2_modal.py --model olmo2-7b-instruct --gpu L40S --stages testpos --spawn
# wait until all six GPU apps have stopped (modal app list). The export refuses a model whose
# testpos stage has no completion record (testpos_info.json), has a duplicated item, or whose
# item ids are not the registered test items in results/exp2/items.json, so a run still in
# progress, or a short sample, cannot be exported by mistake. --from-rows and --write-from-rows
# check the committed rows against the same manifest.
modal run experiments/exp2_modal.py --readpos all      # CPU: results/exp2/readpos.json and <model>/rows_testpos.npz
python -m experiments.exp2_pos --from-rows             # recomputes everything from the committed arrays and compares
python -m experiments.exp2_pos --write-from-rows       # regenerates readpos.json from those arrays with the current code
```

`readpos.json` records `launch_git_sha`, the revision the CPU export ran from. The six GPU runs
of addendum 8 did not record their own revision. GPU runs launched from now on record it in
`<stage>_info.json` as `launch_git` (exported in `extract_info.<model>.launch_git`). That names
the invocation only. A rerun against the same volume reuses existing chunks, so which launch
produced each chunk is recorded separately, in `<run>/chunk_origins.json` and `chunk_origins` in
the same record. A reused chunk keeps its launch, or "unknown" if it predates the record.

```bash
# addendum 9: the three Instruct models in their own chat templates (the registered extract and v2 analysis)
modal run --detach experiments/exp2_modal.py --model qwen1.5b-instruct-chat --stages download,extract --spawn
modal run --detach experiments/exp2_modal.py --model qwen7b-instruct-chat --stages download,extract --spawn
modal run --detach experiments/exp2_modal.py --model olmo2-7b-instruct-chat --gpu L40S --stages download,extract --spawn
modal run experiments/exp2_modal.py --model qwen1.5b-instruct-chat --stages analyze --variant v2   # likewise the other two
python -m experiments.exp2_chat              # results/exp2/chat.json: chat versus plain, question by question
python -m experiments.exp2_chat --verify     # recomputes from the committed per-question files and compares
```

When each app has stopped (`modal app list`), run its analyses on CPU. Each writes into
`results/exp2/<model>/`:

```bash
modal run experiments/exp2_modal.py --model <model> --stages analyze                    # registered
modal run experiments/exp2_modal.py --model <model> --stages analyze --variant excl
modal run experiments/exp2_modal.py --model <model> --stages analyze --variant v2       # needs tdelta
modal run experiments/exp2_modal.py --model qwen7b-instruct --dtype float32 --stages analyze --variant excl
```

Cross-model observers (CPU). These write `cross_observer_<family>[_excl].json`:

```bash
modal run experiments/exp2_modal.py --observer-pairs "qwen7b-instruct:qwen1.5b-instruct,qwen7b-base:qwen1.5b-base,qwen1.5b-instruct:qwen7b-instruct,qwen1.5b-base:qwen7b-base"
modal run experiments/exp2_modal.py --observer-pairs "olmo2-7b-instruct:qwen7b-instruct,olmo2-7b-base:qwen7b-base"
# add --variant excl to each for the exclusion analysis
```

Then run the CPU rescoring commands above.

## Versions

- **Original runs:** torch 2.15.0, transformers 5.24.1 and datasets 5.2.0 in the Modal image.
  numpy, scipy and scikit-learn were unpinned, and resolved when the image was built on
  2026-11-30.
- **From now on:** the image pins numpy 2.5.3, scipy 1.18.1, scikit-learn 1.9.1, accelerate 1.16.0
  and safetensors 0.8.0.
- **Recorded per analysis:** new analyses record package versions in
  `config.analysis_versions`, and the launching commit in `config.launch_git` (its `dirty` flag
  covers `experiments/` and `mirror/` only, for analyses after addendum 9).
- **Local CPU runs here:** Python 3.13.
- **Pinned elsewhere:** model and MMLU revisions are in `experiments/exp2.py`.
