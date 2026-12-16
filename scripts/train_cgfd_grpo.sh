#!/usr/bin/env bash
# Unified launcher for CGFD-GRPO and all RL baselines / ablations.
# Usage:
#   bash scripts/train_cgfd_grpo.sh <model_tag: qwen4b|phi4|qwen9b> <arm> [max_steps=150] [output_dir]
# Supported arms:
#   ours | standard | dra | entropy | clip_higher | ours_no_div | ours_no_fork | ungated | ours_rand20 | ours_bot20
set -euo pipefail

MODEL_TAG="${1:-qwen4b}"
ARM="${2:-ours}"
MAX_STEPS="${3:-150}"
OUT_DIR="${4:-outputs/${MODEL_TAG}_${ARM}_s${MAX_STEPS}}"

case "$MODEL_TAG" in
  qwen4b)
    MODEL_ID="Qwen/Qwen3.5-4B"
    TARGET_MODULES="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
    ;;
  phi4)
    MODEL_ID="microsoft/Phi-4-mini-instruct"
    TARGET_MODULES="qkv_proj,o_proj,gate_up_proj,down_proj"
    ;;
  qwen9b)
    MODEL_ID="Qwen/Qwen3.5-9B"
    TARGET_MODULES="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
    ;;
  *)
    echo "Unknown MODEL_TAG: $MODEL_TAG (use qwen4b|phi4|qwen9b)" >&2
    exit 1
    ;;
esac

EPS_HIGH="0.2"
TRAIN_ARM="$ARM"
ENT_COEF="0.005"
if [ "$ARM" = "clip_higher" ]; then
  TRAIN_ARM="standard"
  EPS_HIGH="0.28"
fi

python3 src/train_grpo.py \
  --model_path "$MODEL_ID" \
  --train_data data/math_train.jsonl \
  --output_dir "$OUT_DIR" \
  --arm "$TRAIN_ARM" \
  --max_steps "$MAX_STEPS" \
  --num_generations 8 \
  --per_device_train_batch_size 8 \
  --generation_batch_size 16 \
  --gradient_accumulation_steps 2 \
  --max_completion_length 768 \
  --learning_rate 5e-5 \
  --beta 0.01 \
  --temperature 0.9 \
  --div_lambda 0.5 \
  --div_norm_scale 0.25 \
  --entropy_coef "$ENT_COEF" \
  --fork_entropy_coef 0.025 \
  --fork_quantile 0.20 \
  --epsilon_high "$EPS_HIGH" \
  --lora_r 16 \
  --lora_alpha 32 \
  --lora_target_modules "$TARGET_MODULES" \
  --embed_model BAAI/bge-small-en-v1.5 \
  --seed 42
