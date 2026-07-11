#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ROOT_DIR}/FastChat:${ROOT_DIR}/peft/src:${PYTHONPATH:-}"

BASE_MODEL="${BASE_MODEL:?Set BASE_MODEL to the LLaMA-2-7B-HF directory}"
DATA_CONFIG="${DATA_CONFIG:?Set DATA_CONFIG to the five-file training index}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/output/trafficmoe_wad_evd_mtd}"
EXPERT_NAMES="${EXPERT_NAMES:-WAD,EVD,MTD}"
NUM_GPUS="${NUM_GPUS:-2}"
PYTHON_BIN="${PYTHON_BIN:-python}"
REPORT_TO="${REPORT_TO:-none}"
FLASH_ATTN="${FLASH_ATTN:-False}"

mkdir -p "$OUTPUT_DIR" "${ROOT_DIR}/logs"

"${PYTHON_BIN}" -m torch.distributed.run --standalone --nproc_per_node="$NUM_GPUS" \
  "${ROOT_DIR}/FastChat/fastchat/train/train_multitaskmoelorav1.py" \
  --model_name_or_path "$BASE_MODEL" \
  --data_path "$DATA_CONFIG" \
  --lazy_preprocess True \
  --expert_names "$EXPERT_NAMES" \
  --output_dir "$OUTPUT_DIR" \
  --overwrite_output_dir True \
  --fp16 False \
  --bf16 True \
  --num_train_epochs "${NUM_EPOCHS:-3}" \
  --per_device_train_batch_size "${TRAIN_BATCH_SIZE:-8}" \
  --per_device_eval_batch_size 2 \
  --gradient_accumulation_steps "${GRAD_ACCUM_STEPS:-2}" \
  --learning_rate "${LEARNING_RATE:-1e-4}" \
  --weight_decay 0.05 \
  --warmup_ratio 0.1 \
  --lr_scheduler_type constant_with_warmup \
  --logging_strategy steps \
  --logging_steps 1 \
  --evaluation_strategy no \
  --save_strategy no \
  --report_to "$REPORT_TO" \
  --run_name trafficmoe \
  --model_max_length "${MODEL_MAX_LENGTH:-4096}" \
  --gradient_checkpointing True \
  --lora_target_modules k_proj,v_proj,gate_proj,up_proj \
  --r_universal 16 \
  --lora_alpha_universal 16 \
  --r_specific 8 \
  --lora_alpha_specific 8 \
  --lora_dropout 0.05 \
  --q_lora False \
  --flash_attn "$FLASH_ATTN" \
  --ddp_find_unused_parameters False \
  --label_names labels \
  --deepspeed "${ROOT_DIR}/FastChat/fastchat/configs/ds_config_zero2.json" \
  2>&1 | tee "${ROOT_DIR}/logs/train.log"
