# Model-Merge

Reproduce five-expert weight merging and single-rollout evaluation for Qwen3.5-4B. This release contains **12 CPU merge implementations, two additional Task Arithmetic recipes and five evaluation harnesses**. No training, reward service, or private checkpoint paths are needed.

[Historical metrics](results/reference.json) · [Re-scored metrics](results/rescored.json) · [Scoring audit](RESULTS.md) · [Pinned model revisions](models.lock.json)

## Checkpoints

The common starting point is [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B). Expert order is fixed for vector coefficients, random masks and pairwise merges.

| CLI key | Public checkpoint | Evaluation split | Primary metric |
|---|---|---|---|
| sciknoweval | [Science QA](https://huggingface.co/fishsure/Qwen3.5-4B-sciknoweval-expert) | 405 custom L3 MCQ holdouts | accuracy |
| synlogic | [Logic](https://huggingface.co/fishsure/Qwen3.5-4B-synlogic-expert) | 350 Hard validation puzzles | verifier accuracy |
| scienceworld | [ScienceWorld](https://huggingface.co/fishsure/Qwen3.5-4B-scienceworld-expert) | 1,819 easy test variations | raw score and success |
| alfworld | [ALFWorld](https://huggingface.co/fishsure/Qwen3.5-4B-alfworld-expert) | 140 valid_seen + 134 valid_unseen | separate success rates |
| webshop | [WebShop](https://huggingface.co/fishsure/Qwen3.5-4B-webshop-expert) | 200 CAPO small test goals | score and success |

## Quick start

Use Linux, Python 3.12, Git, curl and Java 17. Install the appropriate PyTorch wheel for the CPU host first if needed. The inference server can run in a separate environment or machine. Allow about 55 GB for six source checkpoints plus about 10 GB per output. SVD-based merges need substantial additional host RAM.

```bash
git clone https://github.com/fishsure/Model-Merge.git
cd Model-Merge
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover
python prepare.py
python registry.py sciknoweval
python smoke_test.py models/sciknoweval
```

The smoke test sends one real example per domain through a local stub server with scripted actions. It checks integration only. To evaluate one expert directly, serve its directory instead of the merged directory below. To prepare just two domains use `python prepare.py sciknoweval synlogic`.

### Merge on CPU

```bash
python registry.py
python merge.py ta_sum
# Custom coefficients in the expert order above
python merge.py task_arithmetic --weights 1 0.8 1.2 1.4 1.2 --output models/custom
```

| Method | Frozen recipe |
|---|---|
| average | Elementwise mean of the five expert weights |
| task_arithmetic | Base + 0.4 × sum of five expert deltas |
| ta_sum | Same formula with scale 1.0 |
| ta_search | Coefficients 1, 0.8, 1.2, 1.4, 1.2 |
| ties | Global magnitude trimming per expert (nominal 20% retained, threshold ties included), sign election, disjoint mean |
| dare_linear | Retain 20% at random, rescale by 5, sum with scale 0.4 |
| dare_ties | Same dropout, then sign election and disjoint mean, scale 1 |
| ram, ram_plus | Shared-coordinate averaging and unique-coordinate scaling, r = 0 or 0.1 |
| sce | Per-tensor top 10% of nonzero variance, sign filtering and energy weighting |
| resmerge | Rank-one head and residual merge with a 0.20 head budget |
| cusd_ta | Common/unique decomposition, scale 0.4, beta 0.3 |
| dare_ties_svc | Spectral calibration with alpha 0.2. Run `python merge.py dare_ties` first |
| scf_rkl | Iterative pairwise replacement in the listed expert order, alpha 1.5 |

These are the implementations used for this model family, including our spectral fallbacks. See [core](merge_five_experts.py) and [spectral](merge_spectral_experts.py) for exact rules. CPU merges align the base to BF16, use FP32 arithmetic with selected FP64 statistics, write BF16 shards and record a merge manifest. Base-only tensors such as auxiliary MTP weights are excluded. Expert metadata is used for the output. DARE uses seed 20261210 and per-tensor PCG64 streams.

Use a fresh output directory. Avoid Python's `-O` option. Set `MERGE_MODELS` and `MERGE_DATA` to override the model and input roots. Pass `--dare-input` for a non-default DARE-TIES prerequisite.

### Run a model

Start a vLLM server with Qwen3.5 support in its own environment. For Ascend, use a compatible vLLM-Ascend installation. Adjust tensor parallelism for your hardware. The client sends token IDs to the completions endpoint so it can preserve domain-specific templates.

```bash
vllm serve models/ta_sum --served-model-name ta_sum --max-model-len 16384 --generation-config vllm --host 127.0.0.1 --port 8000
```

In the evaluation environment, use separate directories for the smoke and full runs.

```bash
python evaluate.py --model ta_sum --tokenizer models/ta_sum --limit 1 --out runs/smoke
python evaluate.py --model ta_sum --tokenizer models/ta_sum --out runs/ta_sum
python evaluate.py --model ta_sum --tokenizer models/ta_sum --tasks scienceworld webshop --out runs/agents
```

By default the endpoint is `http://127.0.0.1:8000/v1`. Override it with `--url`. If authentication is enabled, set `VLLM_API_KEY` in the environment. Use a trusted server. Use a distinct served name and output folder per checkpoint. Rerun an identical command to resume completed examples. Each folder contains input hashes, per-example records and `metrics.json`. Only a full five-domain run emits the aggregate.

## Protocol

Each full pass covers 3,048 examples. The original experiments used eight Ascend NPUs with veRL/vLLM. This portable runner processes one episode at a time and renders the history using the Qwen templates. Sampling, kernels, token boundaries, simulator versions and batching can change the scores. The archived results come from the original runs. They are not fresh measurements of this standalone runner.

- **SciKnowEval** uses [V2](https://huggingface.co/datasets/hicai-zju/SciKnowEval), L3 four-choice questions, normalized question deduplication, ambiguous-key exclusion, and a deterministic per-subject 80/10/10 split with seed 20260916. The 405 IDs are checked against the saved holdout. One response at temperature 0.6, top-p 0.95, up to 8,192 new tokens. Last valid answer tag or legacy final choice wins.
- **SynLogic** uses the complete [Hard validation set](https://huggingface.co/datasets/MiniMaxAI/SynLogic) and [upstream verifiers](https://github.com/MiniMax-AI/SynLogic), with bounded arithmetic and literal parsing in selected tasks. Greedy, 8,192 output tokens. Keep scoring in the main thread. See [the audit](RESULTS.md) before comparing to legacy results.
- **ScienceWorld** uses [ScienceWorld 1.2.3](https://github.com/allenai/ScienceWorld) with easy simplifications and the frozen grammar-state-v2-line-stop protocol. The action prompt omits the empty thinking prefix. Each state includes grammar templates, objects, inventory, observation and score. Maximum 40 turns, 64 tokens per action, repeated action/observation patience 4 and no-progress patience 20. Raw scores retain negative values. Success requires a final score of at least 100.
- **ALFWorld and WebShop** use [CAPO](https://github.com/AgentR1/CAPO) simulators with a preserved nonthinking prefix and greedy single-line actions, 96 tokens each. [ALFWorld](https://github.com/alfworld/alfworld) allows 20 turns. [WebShop](https://github.com/princeton-nlp/WebShop) allows 15 and uses the 1,000-product small catalog, [mirrored here](https://huggingface.co/datasets/YWZBrandon/webshop-data), with CAPO's index. Keep optional thefuzz and en_core_web_sm absent to match the original fallback scoring. WebShop scores are multiplied by 100.
- All domains disable thinking. Agent prompt/trajectory budgets are 2,048/14,336 for ScienceWorld and 2,048/6,144 for the other two. The five-domain average uses SKE accuracy, SynLogic accuracy, SW success, the mean of ALF Seen and Unseen, and WS success with equal weights. Raw environment scores are reported separately.

## Data and licensing

[prepare.py](prepare.py) pins upstream commits and verifies raw file hashes. The [split manifests](splits) contain identifiers only. Inputs, third-party code, model weights and generated traces stay local. Inspect the pinned dependencies before running them, including CAPO's serialized BM25 index. Only use trusted checkout directories and run in an isolated environment.

Original project code is distributed under the [Apache License 2.0](LICENSE). Model, dataset and simulator terms apply separately. This release covers evaluation and static merge baselines. It excludes training infrastructure and experimental WSP algorithms.
