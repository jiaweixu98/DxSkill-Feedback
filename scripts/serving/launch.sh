#!/usr/bin/env bash
# Launch a local vLLM replica on the explicitly selected GPUs.
set -euo pipefail

: "${GPU_IDS:?Set GPU_IDS explicitly, for example GPU_IDS=0 or GPU_IDS=0,1}"
if [[ ! "$GPU_IDS" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
  echo "GPU_IDS must be a comma-separated list of physical GPU indices." >&2
  exit 2
fi
IFS=',' read -r -a selected_gpus <<< "$GPU_IDS"
seen_gpus=","
for gpu in "${selected_gpus[@]}"; do
  if [[ "$seen_gpus" == *",$gpu,"* ]]; then
    echo "GPU_IDS contains a duplicate index." >&2
    exit 2
  fi
  seen_gpus+="$gpu,"
done
tp=${#selected_gpus[@]}
case "$tp" in
  1|2|4) ;;
  *) echo "Use one, two, or four GPUs per replica." >&2; exit 2 ;;
esac

model_name=${MODEL_NAME:-Qwen/Qwen3.8-27B-FP8}
if [[ "$model_name" != Qwen/Qwen3.8-27B-FP8 && -z "${MODEL_REVISION:-}" ]]; then
  echo "Set MODEL_REVISION when selecting another model." >&2
  exit 2
fi
command_args=(
  "${VLLM_BIN:-vllm}" serve "${MODEL_PATH:-$model_name}"
  --served-model-name "$model_name"
  --revision "${MODEL_REVISION:-017b9c7af6b5689d5dd426a76e0bc077eb5ca20a}"
  --host 127.0.0.1 --port "${PORT:-8000}"
  --tensor-parallel-size "$tp"
  --max-model-len "${MAX_MODEL_LEN:-16384}" --max-num-seqs "${MAX_NUM_SEQS:-1}"
  --gpu-memory-utilization 0.85
  --dtype bfloat16 --kv-cache-dtype auto
  --seed "${ENGINE_SEED:-0}"
  --enable-auto-tool-choice --tool-call-parser "${TOOL_PARSER:-qwen3_xml}"
  --language-model-only
)
if [[ "${REASONING_PARSER:-qwen3}" != none ]]; then
  command_args+=(--reasoning-parser "${REASONING_PARSER:-qwen3}")
fi
if [[ -n "${CHAT_TEMPLATE_KWARGS:-}" ]]; then
  command_args+=(--default-chat-template-kwargs "$CHAT_TEMPLATE_KWARGS")
fi
if [[ -n "${GENERATION_OVERRIDES:-}" ]]; then
  command_args+=(--override-generation-config "$GENERATION_OVERRIDES")
fi
if [[ "${EAGER_MODE:-1}" == 1 ]]; then
  command_args+=(--enforce-eager)
fi
if [[ "${1:-}" == "--dry-run" && "$#" == 1 ]]; then
  printf 'CUDA_VISIBLE_DEVICES=%q ' "$GPU_IDS"
  printf '%q ' "${command_args[@]}"
  printf '\n'
elif [[ "$#" != 0 ]]; then
  echo "Usage: GPU_IDS=0 bash scripts/serving/launch.sh [--dry-run]" >&2
  exit 2
else
  export CUDA_VISIBLE_DEVICES="$GPU_IDS"
  serving_bin=$(dirname "$(command -v "${command_args[0]}")")
  export PATH="$serving_bin:$PATH"
  unset VLLM_BIN
  exec "${command_args[@]}"
fi
