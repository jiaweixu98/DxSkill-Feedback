# Native DxEvolve: Qwen or Gemma

The paper uses this native LangChain baseline.

This directory bootstraps [upstream DxEvolve](https://github.com/yhao-wang/DxEvolve)
at `64f6e5d9715dcbb77c21b835a56e01788fa31a24`, then applies our small API/clinical-data
adapter. The native ReAct executor/parser, diagnosis and experience prompts,
clinical tools, detailed training feedback, BGE embeddings and FAISS retrieval
are retained. Upstream's license remains in the checkout (`LICENSE.txt`).

The adapter supports both training and evaluation from a fresh checkout.

## Protocol

| Setting | Gemma | Qwen |
|---|---|---|
| Official model | `google/gemma-4-12B-it` | `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8` |
| Weight precision | BF16 | official FP8 |
| Thinking | off | non-thinking Instruct |
| Training | first 250 patients of the fixed training split, seeds 0/1 | same |
| Training context, diagnosis and native experience generation | 16,384 | same |
| Frozen evaluation | 400-patient test set, inference seeds 0/1 per memory | same |
| Evaluation context | 32,768 | same |
| Output cap per request | 8,192, bounded by remaining context | 4,096 |
| Native sampling | temperature 0.1, top-p 0.7, top-k 50 | same |
| Diagnosis budget | 20 actions, 900 seconds | same |
| Parallelism | sequential learning; 4 independent evaluation workers | same |

Two fresh training runs and four frozen evaluations. **Never import Qwen memories
for a Gemma self-learning comparison.** The runner checks training-model provenance.
PubMed/guideline retrieval are disabled; native experience search is enabled.
The agent receives no feedback and makes no memory updates on the test set. All 400 cases remain in the score denominator.
Both native Gracious Diagnosis and conservative diagnosis-only accuracy are reported;
the latter does not assess the DxSkill JSON format.

This is a method baseline, not a prompt/tool/sampling-matched ablation. Gemma here
uses native experience generation at 16K, not DxSkill's 64K skill reflection.
The new portable campaign keeps the server engine seed at 0 and explicitly seeds
individual requests by run/case/call. Historical runs also restarted the
engine per phase seed; do not claim bit-for-bit reproduction of those runs.

## 1. Prepare an isolated native checkout

From the root of the DxSkill checkout after preparing the splits:

```bash
export DXSKILL_PROJECT="$PWD"
bash baselines/dxevolve/setup.sh /absolute/path/DxEvolve-gemma
cd /absolute/path/DxEvolve-gemma
python3.12 -m venv .venv
source .venv/bin/activate
# Install a platform-appropriate CPU torch; the native agent itself needs no GPU.
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r "$DXSKILL_PROJECT/baselines/dxevolve/requirements.txt"
pip install -e "$DXSKILL_PROJECT"
python -m spacy download en_core_web_sm
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_lg-0.5.4.tar.gz
python -m nltk.downloader stopwords punkt punkt_tab
```

Use separate environments for the native agent and vLLM. The original package
freeze under `local_experiment/requirements-resolved.txt` is provenance, not a
cross-platform installation recipe. The official tokenizer JSON and Jinja template
are loaded directly for text-only Gemma, avoiding its newer configuration format
being misinterpreted by the native transformers 4.51 dependency.

Download official Gemma revision `707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7`
and BGE `BAAI/bge-large-en-v1.5` revision `d4aa6901d3a41ba39fb536a557fa166f842b0e09`.
Gemma access must already be granted to your account. Supply an authorized CDM
archive locally; clinical data and credentials are not distributed in this repo.

```bash
export DXEVOLVE_ARCHIVE=/absolute/path/mimic-cdm.zip
export DXEVOLVE_TOKENIZER=/absolute/path/official-gemma-snapshot
export DXEVOLVE_EMBEDDING=/absolute/path/bge-large-en-v1.5-snapshot
export DXEVOLVE_BASE_URL=http://127.0.0.1:8027/v1
export DXEVOLVE_MODEL=google/gemma-4-12B-it
python -m local_experiment.prepare_data
```

Preparation checks the archive hash, exact split files and patient disjointness.
It uses the same test set as DxSkill. Preserve the two split JSON files in
`$DXSKILL_PROJECT/splits/` without edits.

## 2. Start the model on your allocated GPU

In a **separate serving environment** with Gemma 4 support, on a GPU assigned to you:

```bash
CUDA_VISIBLE_DEVICES=YOUR_GPU python -m vllm.entrypoints.openai.api_server \
  --model /absolute/path/official-gemma-snapshot \
  --served-model-name google/gemma-4-12B-it \
  --revision 707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7 \
  --host 127.0.0.1 --port 8027 --tensor-parallel-size 1 \
  --dtype bfloat16 --max-model-len 32768 --max-num-seqs 4 \
  --gpu-memory-utilization 0.90 --seed 0 --language-model-only \
  --reasoning-parser gemma4 \
  --default-chat-template-kwargs '{"enable_thinking":false}' \
  > gemma-server.log 2>&1
```

Each request explicitly disables thinking using `chat_template_kwargs`.
Native DxEvolve uses text ReAct parsing, not the server's function-calling parser.
Keep this command, exact serving package versions, model download manifest and
server log with your results. The portable runner verifies the served model ID;
it cannot infer weight precision/revision or engine flags from that ID alone.
Check the startup log against the command before the pilot. The campaign never
allocates GPUs, starts servers, or stops another process.

## 3. CPU checks, training-only pilot, then full run

Back in the native environment and checkout:

```bash
CUDA_VISIBLE_DEVICES='' python -m unittest \
  local_experiment.test_boundaries local_experiment.test_portable -v
CUDA_VISIBLE_DEVICES='' python -m local_experiment.run_fixed \
  --phase train --seed 0 --limit 4 --output local_runs/gemma-pilot
```

Check all four `cases/*/record.json`: diagnosis completion, one new experience per
case, and valid `experience_update` responses in `requests.jsonl`. If the pilot
fails, inspect its trace before running the campaign. A syntactically accepted
experience is not proof of clinically useful content. **Discard the pilot memory.**

```bash
CUDA_VISIBLE_DEVICES='' python -m local_experiment.campaign \
  --output local_runs/gemma-250-confirmation400 \
  > gemma-campaign.log 2>&1
```

Use tmux or your scheduler to keep the process alive. Run the same command to
resume unchanged committed work; configuration/source changes refuse resume.
Training libraries are audited before testing. Evaluation freezes the library of
250 experiences and verifies it after each test case. Final `results.json` and `REPORT.md` are
written only after both training runs and all four evaluations pass audits.
Do not optimize Python with `-O` (the native adapter uses assertions).

For **Qwen**, set `DXEVOLVE_MODEL=Qwen/Qwen3-30B-A3B-Instruct-2507-FP8`, point the
tokenizer and separate model server at official revision
`5a5a776300a41aaa681dd7ff0106608ef2bc90db`, use its appropriate serving flags, and
choose new output/pilot directories. The settings select the historical 4K output
cap. The native parser, patient split and experience-learning method remain the same.
