#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ROOT_DIR}/FastChat:${ROOT_DIR}/peft/src:${PYTHONPATH:-}"

BASE_MODEL="${BASE_MODEL:?Set BASE_MODEL to the LLaMA-2-7B-HF directory}"
TEST_DATA="${TEST_DATA:?Set TEST_DATA to a JSON or JSONL test set}"
CHECKPOINT="${CHECKPOINT:-${ROOT_DIR}/checkpoints/trafficmoe_wad_evd_mtd.pt}"
OUTPUT_FILE="${OUTPUT_FILE:-${ROOT_DIR}/results/predictions.jsonl}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "$(dirname "$OUTPUT_FILE")"
: > "$OUTPUT_FILE"

"$PYTHON_BIN" "${ROOT_DIR}/eval_multitaskmoelorav1.py" \
  --base_model_path "$BASE_MODEL" \
  --lora_model_path "$CHECKPOINT" \
  --test_data_path "$TEST_DATA" \
  --output_file "$OUTPUT_FILE" \
  --template_id llama-2 \
  --expert_names WAD,EVD,MTD \
  --lora_target_modules k_proj,v_proj,gate_proj,up_proj \
  --r_universal 16 \
  --lora_alpha_universal 16 \
  --r_specific 8 \
  --lora_alpha_specific 8 \
  --lora_dropout 0.05 \
  --max_new_tokens "${MAX_NEW_TOKENS:-10}" \
  --temperature "${TEMPERATURE:-0.1}" \
  --top_p "${TOP_P:-0.75}" \
  --device cuda
