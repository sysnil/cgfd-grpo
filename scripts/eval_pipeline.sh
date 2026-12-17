#!/usr/bin/env bash
# Unified evaluation script for MATH-500 (500 problems), 5 competition benchmarks, and NoveltyBench.
# Usage:
#   bash scripts/eval_pipeline.sh <base_model_id> <adapter_dir_or_none> <output_dir> [data_dir=data]
set -euo pipefail

MODEL_ID="${1:?Provide Hugging Face base model ID or local path}"
ADAPTER_DIR="${2:-none}"
OUT_DIR="${3:?Provide output directory}"
DATA_DIR="${4:-data}"

for req in "$DATA_DIR/math500_test.jsonl" "$DATA_DIR/cross_domain_eval.jsonl"; do
  if [ ! -f "$req" ]; then
    echo "Missing required dataset file: $req (run: python3 scripts/prepare_datasets.py --out_dir $DATA_DIR)" >&2
    exit 1
  fi
done

ADAPTER_ARGS=()
if [ "$ADAPTER_DIR" != "none" ] && [ -n "$ADAPTER_DIR" ]; then
  ADAPTER_ARGS=(--adapter_path "$ADAPTER_DIR")
fi

# 1. NoveltyBench (100 curated prompts, n=8) + MATH-500 prefix (200 problems)
python3 eval/evaluate_all.py \
  --model_path "$MODEL_ID" \
  "${ADAPTER_ARGS[@]}" \
  --math_data "$DATA_DIR/math500_test.jsonl" \
  --cross_data "$DATA_DIR/cross_domain_eval.jsonl" \
  --output_dir "$OUT_DIR"

# 2. Full 500-problem MATH-500 pass@1 / pass@8 / MDiv & level stratification
python3 eval/eval_math500_full.py \
  --model_path "$MODEL_ID" \
  "${ADAPTER_ARGS[@]}" \
  --math_data "$DATA_DIR/math500_test.jsonl" \
  --output_dir "$OUT_DIR"

# 3. Five competition benchmarks (AMC23, AIME24, AIME25, Minerva Math, OlympiadBench)
python3 eval/evaluate_extra_math.py \
  --model_path "$MODEL_ID" \
  "${ADAPTER_ARGS[@]}" \
  --data_dir "$DATA_DIR" \
  --benchmarks amc23,aime24,aime25,minerva,olympiad \
  --output_dir "$OUT_DIR"
