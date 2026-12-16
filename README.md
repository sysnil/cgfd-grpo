# Breaking Post-Training Homogenization: Correctness-Gated Strategy Diversity and Forking-Token Entropy Protection for Verifiable RL

Official code, evaluation suite, and full experimental artifacts for **CGFD-GRPO** (*Correctness-Gated Forking-Entropy and Strategy Diversity for GRPO*).

## Overview

Reinforcement learning with verifiable rewards (RLVR) reliably improves single-sample mathematical accuracy (`pass@1`), but induces **post-training homogenization**:
1. **Hard-problem knowledge collapse**: mode sharpening contracts accessible multi-path reasoning capacity below the untrained base model (e.g., `-10.0 pts` on AIME25 for `Phi-4-mini`).
2. **Cross-task homogenization spillover**: math-only RLVR leaks into unrelated open-ended creative writing (`NoveltyBench`).

We trace this fragility to an extreme `16x–420x` **functional entropy bifurcation** between top-20% strategic *forking tokens* (`14x–20x` enriched for reasoning decisions under a blinded 1,350-token audit) and deterministic execution tokens (`98.0%–98.7%` arithmetic/syntax in the bottom-20%).

**CGFD-GRPO** counters homogenization at only `+1.4%–2.6%` training overhead by pairing two complementary components:
- **Correctness-Gated Strategy-Skeleton Diversity** (`src/diversity_rewards.py`, `src/math_utils.py`): rewards semantic derivation novelty strictly within verified correct rollouts $S^+$, preventing diversity reward hacking on incorrect solutions.
- **Forking-Token Entropy Protection** (`src/trainer.py`): applies a selective entropy bonus exclusively to top-20% high-entropy forking positions per batch, preserving exploration where decisions occur without perturbing deterministic arithmetic execution.

---

## Pretrained LoRA Adapters (12 Core Models)

All 12 core trained LoRA adapters (`r=16, alpha=32`, ~82–110 MB each) covering 3 model families (`Qwen3.5-4B`, `Phi-4-mini-instruct`, `Qwen3.5-9B`) × 4 RL methods (`Standard GRPO`, `DRA-GRPO`, `Global Ent (0.005)`, `CGFD-GRPO`) are released in a single Hugging Face repository organized by subfolder:

| Base Model | Subfolder (`subfolder=...`) | MATH-500 p@1 / p@8 | MDiv | DeBERTa D@8 |
| :--- | :--- | :---: | :---: | :---: |
| `Qwen/Qwen3.5-4B` | `qwen3.5-4b/standard-grpo` | 54.2 / 67.0 | 0.027 | 4.12 |
| `Qwen/Qwen3.5-4B` | `qwen3.5-4b/dra-grpo` | 60.5 / 74.2 | 0.049 | 4.92 |
| `Qwen/Qwen3.5-4B` | `qwen3.5-4b/global-ent-0.005` | 61.1 / 72.2 | 0.042 | 4.30 |
| `Qwen/Qwen3.5-4B` | **`qwen3.5-4b/cgfd-grpo`** | **63.5 / 79.0** | **0.067** | **5.40** |
| `microsoft/Phi-4-mini-instruct` | `phi-4-mini/standard-grpo` | 60.4 / 73.6 | 0.042 | 3.75 |
| `microsoft/Phi-4-mini-instruct` | `phi-4-mini/dra-grpo` | 54.4 / 71.2 | 0.055 | 4.02 |
| `microsoft/Phi-4-mini-instruct` | `phi-4-mini/global-ent-0.005` | 61.0 / 74.4 | 0.048 | 4.04 |
| `microsoft/Phi-4-mini-instruct` | **`phi-4-mini/cgfd-grpo`** | 59.0 / 74.2 | **0.056** | **4.43** |
| `Qwen/Qwen3.5-9B` | `qwen3.5-9b/standard-grpo` | 61.4 / 68.6 | 0.031 | 3.63 |
| `Qwen/Qwen3.5-9B` | `qwen3.5-9b/dra-grpo` | 48.2 / 61.2 | 0.032 | 3.45 |
| `Qwen/Qwen3.5-9B` | `qwen3.5-9b/global-ent-0.005` | 67.1 / 77.8 | 0.046 | 3.85 |
| `Qwen/Qwen3.5-9B` | **`qwen3.5-9b/cgfd-grpo`** | 63.3 / 77.2 | **0.069** | **4.01** |

### Loading a LoRA Adapter

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen3.5-4B"
HF_REPO = "northwind-nlp/cgfd-grpo-lora-adapters"
SUBFOLDER = "qwen3.5-4b/cgfd-grpo"

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL, torch_dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(base_model, HF_REPO, subfolder=SUBFOLDER)
```

---

## Repository Structure

```text
.
├── src/
│   ├── train_grpo.py                 # Main GRPO / CGFD-GRPO / baseline & ablation training entry
│   ├── trainer.py                    # DiversityGRPOTrainer with selective forking/random/bottom entropy bonus
│   ├── diversity_rewards.py          # Correctness-gated S+ strategy-skeleton diversity reward & DRA-GRPO
│   └── math_utils.py                 # SymPy equivalence verifier & answer-masked strategy skeleton extractor
├── eval/
│   ├── evaluate_all.py               # MATH-500 & NoveltyBench rollout generation and core metrics
│   ├── eval_math500_full.py          # Full 500-problem MATH-500 pass@1/pass@8/MDiv & level stratification
│   ├── evaluate_extra_math.py        # AMC23, AIME24, AIME25, Minerva Math, OlympiadBench evaluation
│   ├── r9_budget2048_v2.py           # High-budget (2,048-token) exploration crossover evaluation
│   ├── r8_gpu0_anticirc_eval.py      # Cross-encoder (BGE/MPNet/E5/Qwen3), lexical (1-SB4), & DeBERTa-v3-Large audit
│   ├── r8_cpu_llm_partition.py       # Independent LLM semantic partition audit on NoveltyBench & MATH
│   ├── r12_math_strat_matched262.py  # 262-problem matched mathematical strategy audit + hypergeometric rarefaction
│   ├── r11_token_entropy_audit.py    # Blinded 1,350-token functional entropy role audit
│   ├── judge_api_panel.py            # Multi-family external judge panel (GLM-5.4, Kimi-3.1-Pro)
│   ├── judge_quality.py              # Local Qwen3.6-27B judge (for self-family bias meta-evaluation)
│   ├── compute_utility_and_overhead.py # NoveltyBench deduplicated utility & training wall-clock overhead
│   └── plot_acl_main_figures.py      # Publication figure generation scripts
├── scripts/
│   ├── prepare_datasets.py           # Prepares MATH train/test & NoveltyBench curated prompts
│   ├── prepare_extra_math.py         # Prepares AMC23, AIME24, AIME25, Minerva Math, OlympiadBench
│   ├── train_cgfd_grpo.sh            # Unified training launcher (all 3 models × baselines/ablations)
│   └── eval_pipeline.sh              # Unified evaluation launcher
└── results/                          # Complete structured experimental results across all 34 runs
    ├── runs/<run_name>/              # Per-run configs, train/reward logs, MATH-500, 5 competition benchmarks, judges
    ├── anticirc_audit/               # Cross-encoder, lexical, DeBERTa-v3-Large, and 262-problem strategy audit JSONs
    ├── budget2048_control/           # All 14 arms' 2,048-token budget control summaries
    └── token_entropy_audit/          # Blinded 1,350-token functional audit samples, traces, and summaries
```

---

## Quickstart

### 1. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Prepare Datasets

```bash
python3 scripts/prepare_datasets.py --out_dir data
python3 scripts/prepare_extra_math.py --out_dir data
```

### 3. Train CGFD-GRPO (or Baselines / Ablations)

```bash
# Train CGFD-GRPO on Qwen3.5-4B (150 steps, single 80GB A100)
bash scripts/train_cgfd_grpo.sh qwen4b ours 150

# Train baselines and ablations: standard | dra | entropy | clip_higher | ours_no_div | ours_no_fork | ours_rand20 | ours_bot20
bash scripts/train_cgfd_grpo.sh qwen4b standard 150
bash scripts/train_cgfd_grpo.sh phi4 ours 150
bash scripts/train_cgfd_grpo.sh qwen9b ours 150
```

### 4. Evaluate

```bash
bash scripts/eval_pipeline.sh Qwen/Qwen3.5-4B outputs/qwen4b_ours_s150/final_adapter outputs/qwen4b_ours_s150
```

For external LLM judge & independent mathematical strategy audits, copy `.env.example` to `.env` and set your `OPENAI_API_KEY` / `OPENAI_BASE_URL`.

---

## License

This project is released under the [MIT License](LICENSE). Base models (`Qwen3.5-4B`, `Qwen3.5-9B`, `Phi-4-mini-instruct`) remain subject to their respective upstream licenses.
