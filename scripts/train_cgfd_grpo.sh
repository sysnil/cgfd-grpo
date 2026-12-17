#!/usr/bin/env bash
# Unified launcher for CGFD-GRPO and all RL baselines / ablations.
# Matches the exact archived hyperparameters in results/runs/*/run_config.json.
# Usage:
#   bash scripts/train_cgfd_grpo.sh <model_tag: qwen4b|phi4|qwen9b> <arm> [max_steps=150] [output_dir] [seed=42]
# Supported arms:
#   ours | standard | dra | dra_density | entropy | clip_higher | ours_no_div | ours_no_fork | ungated | ours_rand20 | ours_bot20
set -euo pipefail

MODEL_TAG="${1:-qwen4b}"
ARM="${2:-ours}"
MAX_STEPS="${3:-150}"
OUT_DIR="${4:-outputs/${MODEL_TAG}_${ARM}_s${MAX_STEPS}}"
SEED="${5:-42}"
DATA_DIR="${DATA_DIR:-data}"

case "$MODEL_TAG" in
  qwen4b)
    MODEL_ID="Qwen/Qwen3.5-4B"
    TARGET_MODULES="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
    FORK_COEF="0.025"
    # Archived 4B CGFD used gen_bs=16; 4B Standard/DRA used gen_bs=32 (both yield 2,400 unique rollouts)
    if [ "$ARM" = "ours" ]; then GEN_BS="${GEN_BS:-16}"; else GEN_BS="${GEN_BS:-32}"; fi
    ;;
  phi4)
    MODEL_ID="microsoft/Phi-4-mini-instruct"
    TARGET_MODULES="qkv_proj,o_proj,gate_up_proj,down_proj"
    FORK_COEF="0.015"
    GEN_BS="${GEN_BS:-32}"
    ;;
  qwen9b)
    MODEL_ID="Qwen/Qwen3.5-9B"
    TARGET_MODULES="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
    FORK_COEF="0.025"
    GEN_BS="${GEN_BS:-32}"
    ;;
  *)
    echo "Unknown MODEL_TAG: $MODEL_TAG (use qwen4b|phi4|qwen9b)" >&2
    exit 1
    ;;
esac

EPS_HIGH="0.2"
TRAIN_ARM="$ARM"
ENT_COEF="${ENT_COEF:-0.005}"
DIV_LAMBDA="${DIV_LAMBDA:-0.4}"
if [ "$ARM" = "clip_higher" ]; then
  TRAIN_ARM="standard"
  EPS_HIGH="0.28"
fi

if [ ! -f "$DATA_DIR/math_train.jsonl" ]; then
  echo "Missing $DATA_DIR/math_train.jsonl — run: python3 scripts/prepare_datasets.py --out_dir $DATA_DIR" >&2
  exit 1
fi

python3 src/train_grpo.py \
  --model_path "$MODEL_ID" \
  --train_data "$DATA_DIR/math_train.jsonl" \
  --output_dir "$OUT_DIR" \
  --arm "$TRAIN_ARM" \
  --max_steps "$MAX_STEPS" \
  --num_generations 8 \
  --per_device_train_batch_size 8 \
  --generation_batch_size "$GEN_BS" \
  --gradient_accumulation_steps 2 \
  --max_completion_length 768 \
  --learning_rate 5e-5 \
  --beta 0.01 \
  --temperature 0.9 \
  --div_lambda "$DIV_LAMBDA" \
  --div_norm_scale 0.25 \
  --entropy_coef "$ENT_COEF" \
  --fork_entropy_coef "$FORK_COEF" \
  --fork_quantile 0.20 \
  --epsilon_high "$EPS_HIGH" \
  --lora_r 16 \
  --lora_alpha 32 \
  --lora_target_modules "$TARGET_MODULES" \
  --embed_model BAAI/bge-small-en-v1.5 \
  --seed "$SEED"
