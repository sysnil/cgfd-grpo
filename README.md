<div align="center">

<h1>Breaking Post-Training Homogenization:<br/>Correctness-Gated Strategy Diversity and Forking-Token Entropy Protection for Verifiable RL</h1>

<p align="center">
  <a href="https://huggingface.co/northwind-nlp/cgfd-grpo-lora-adapters">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-12%20LoRA%20Adapters-FFD21E?style=for-the-badge" alt="Hugging Face LoRA Adapters"/>
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-blue?style=for-the-badge" alt="MIT License"/>
  </a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+"/>
  <img src="https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.6+"/>
  <img src="https://img.shields.io/badge/TRL%20%2B%20PEFT-LoRA%20GRPO-2E8B57?style=for-the-badge" alt="TRL + PEFT"/>
</p>

<p align="center">
  <a href="#-highlights">Highlights</a> •
  <a href="#-method-cgfd-grpo">Method</a> •
  <a href="#-main-empirical-results">Results</a> •
  <a href="#-mechanism--independent-audits">Mechanism & Audits</a> •
  <a href="#-12-pretrained-lora-adapters">LoRA Weights</a> •
  <a href="#-quickstart--reproducibility">Quickstart</a>
</p>

> **TL;DR** — Math-only verifiable RL (GRPO) causes both **hard-problem knowledge collapse** and **cross-task homogenization spillover**. We trace this to an extreme **16×–420× functional entropy bifurcation** (`14×–20×` decision enrichment in top-20% tokens) and propose **CGFD-GRPO**, where *selective entropy protection preserves **where** to explore and correctness-gated diversity shapes **what** to explore* — at only **+1.4%–2.6%** training overhead.

</div>

---

## ✨ Highlights

| Dimension | Key Finding |
| :--- | :--- |
| **Dual Failure Modes** | Standard math-only GRPO induces **hard-problem knowledge collapse** below the untrained base model (e.g., `-10.0 pts` on AIME25 for `Phi-4-mini`) and **cross-task homogenization spillover** onto open-ended writing (`-17.2%` NoveltyBench clusters $\text{Cl}_{20}$). |
| **Functional Entropy Bifurcation** | Across `Qwen3.5-4B`, `Phi-4-mini`, and `Qwen3.5-9B`, top-20% *forking tokens* have **16×–420×** higher conditional entropy than bottom-80% tokens. A blinded `GLM-5.4` audit of **1,350 tokens** confirms top-20% positions are **14×–20×** enriched for reasoning decisions ($p < 10^{-14}$), while **98.0%–98.7%** of bottom-20% tokens execute deterministic arithmetic/syntax. |
| **Difficulty-Monotonic Gain & Crossover** | On full MATH-500, CGFD-GRPO's $\Delta\text{pass@8}$ over Standard GRPO grows strictly with difficulty up to **+17.9 pts** (`4B` Level 5) and **+13.4 pts** (`9B` Level 5), and exhibits a cross-family **exploration crossover** under extended `2,048`-token budgets. |
| **Non-Circular Verification** | Diversity gains hold far beyond the training encoder (`bge-small`): corroborated by **4 encoders** (`BGE / MPNet / E5 / Qwen3`), lexical `1−Self-BLEU-4`, official **`DeBERTa-v3-Large`** NoveltyBench equivalence, training-side **`MPNet` encoder swap**, and a **262-problem matched `GLM-5.4` strategy audit** (`2.1×–2.5×` multi-strategy rate with exact hypergeometric rarefaction). |
| **Long-Horizon & Low Overhead** | Over **400-step** trajectories, $S^+$ semantic anchoring prevents behavioral narrowing (`+21%` MDiv, `5–0` neutral judge wins vs. `Fork-Only`) while adding only **+1.39%–2.55%** wall-clock training overhead. |

---

## 🧠 Method: CGFD-GRPO

<p align="center">
  <img src="assets/fig0_cgfd_architecture.png" alt="CGFD-GRPO Architecture" width="100%"/>
</p>
<p align="center">
  <em><b>Figure 1 (Paper Fig. 2):</b> Overview of <b>CGFD-GRPO</b>. (a) Group rollout sampling and SymPy verification partition completions into verified correct ($S^+$) and incorrect ($S^-$) trajectories. (b) Correctness-Gated Strategy-Skeleton Diversity rewards semantic novelty strictly within $S^+$ after masking answers and boilerplate. (c) Forking-Token Entropy Protection applies a selective entropy bonus solely to top-20% high-entropy tokens per batch, leaving deterministic bottom-80% arithmetic untouched by direct entropy-bonus gradients. (d) Joint online GRPO optimization.</em>
</p>

1. **Correctness-Gated Strategy-Skeleton Diversity** (`src/diversity_rewards.py`, `src/math_utils.py`):
   For each verified correct completion $i \in S^+$, we extract its answer-masked strategy skeleton $\psi(y_i)$, embed it with a frozen encoder, and compute its mean pairwise cosine distance $d_i$ to other distinct correct rollouts in $S^+$:
   $$R_i = \mathbb{I}[i \in S^+] \cdot \Big(1 + \lambda \cdot \mathrm{clip}\big(d_i / s,\; 0,\; 1\big)\Big)$$
   Incorrect rollouts ($j \in S^-$) strictly receive $R_j = 0$, preventing diversity reward hacking.

2. **Forking-Token Entropy Protection** (`src/trainer.py`):
   Rather than perturbing deterministic arithmetic tokens, we compute the batch-level $(1-q)$ quantile $\tau = Q_{0.80}(\mathrm{sg}(H_{\text{batch}}))$ and apply a sequence-normalized entropy bonus exclusively on high-entropy forking positions $m_{i,t} = \mathbb{I}[\mathrm{sg}(H_{i,t}) \ge \tau]$:
   $$\mathcal{L}_{\text{CGFD}} = \mathcal{L}_{\text{GRPO}} - \frac{\alpha_{\text{fork}}}{G}\sum_{i=1}^{G}\frac{1}{|y_i|}\sum_{t=1}^{|y_i|} m_{i,t}\, H_{i,t}$$

---

## 📊 Main Empirical Results

### 1. Pareto Frontier & Hard-Problem Knowledge Collapse

<p align="center">
  <img src="assets/fig1_pareto_and_collapse.png" alt="Pareto Frontier and Knowledge Collapse" width="96%"/>
</p>
<p align="center">
  <em><b>Figure 2 (Paper Fig. 1):</b> <b>(a)</b> On <code>Qwen3.5-4B</code>, CGFD-GRPO dominates the accuracy–utility Pareto frontier between full MATH-500 <code>pass@8</code> and cross-domain NoveltyBench utility (neutral <code>GLM-5.4</code> / <code>Kimi-3.1</code> mean). <b>(b)</b> On <code>Phi-4-mini</code>, standard GRPO, DRA-GRPO, and Global Entropy collapse <code>−10.0 pts</code> below Base on AIME25, whereas CGFD-GRPO stays above Base across all five competition benchmarks.</em>
</p>

| Model | Method | MATH-500 p@1 | MATH-500 p@8 | MDiv (BGE) | NoveltyBench $\text{Cl}_{20}$ | DeBERTa D@8 | $\mathrm{Util}_{0.8}@4$ (GLM / Kimi) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3.5-4B`** | Base | 38.6 | 55.2 | 0.030 | 2.18 | 4.65 | 3.74 / 3.70 |
| | Standard GRPO | 54.2 | 67.0 | 0.027 | 2.09 | 4.12 | 3.76 / 3.68 |
| | Clip-Higher ($\epsilon_{\text{high}}=0.28$) | 59.0 | 72.8 | 0.044 | 2.26 | 4.38 | 3.83 / 3.71 |
| | Global Ent ($\alpha=0.005$) | 61.1 | 72.2 | 0.042 | 2.34 | 4.30 | 3.92 / 3.79 |
| | DRA-GRPO | 60.5 | 74.2 | 0.049 | 2.07 | 4.92 | 3.86 / 3.80 |
| | **CGFD-GRPO (Ours)** | **63.5** | **79.0** | **0.067** | **2.65** | **5.40** | **4.02 / 4.03** |
| **`Phi-4-mini`** | Base | 47.2 | 75.8 | 0.060 | 2.39 | 4.65 | 3.76 / 3.86 |
| | Standard GRPO | 60.4 | 73.6 | 0.042 | 1.98 | 3.75 | 3.57 / 3.39 |
| | DRA-GRPO | 54.4 | 71.2 | 0.055 | 2.21 | 4.02 | 3.70 / 3.55 |
| | Global Ent ($\alpha=0.005$) | **61.0** | **74.4** | 0.048 | 2.13 | 4.04 | **3.76** / 3.57 |
| | **CGFD-GRPO (Ours)** | 59.0 | 74.2 | **0.056** | **2.25** | **4.43** | 3.70 / **3.64** |
| **`Qwen3.5-9B`** | Base | 42.9 | 56.2 | 0.026 | 2.30 | 4.31 | 3.89 / 3.94 |
| | Standard GRPO | 61.4 | 68.6 | 0.031 | 2.26 | 3.63 | 3.68 / 3.64 |
| | DRA-GRPO | 48.2 | 61.2 | 0.032 | 2.09 | 3.45 | 3.64 / 3.68 |
| | Global Ent ($\alpha=0.005$) | **67.1** | **77.8** | 0.046 | **2.47** | 3.85 | **4.08 / 4.06** |
| | **CGFD-GRPO (Ours)** | 63.3 | 77.2 | **0.069** | 2.33 | **4.01** | 3.92 / 3.92 |

### 2. Difficulty-Monotonic Gain Law & Six-Benchmark Strategy Diversity

<p align="center">
  <img src="assets/fig2_difficulty_and_mdiv.png" alt="Difficulty-Monotonic Gain Law and MDiv" width="96%"/>
</p>
<p align="center">
  <em><b>Figure 3 (Paper Fig. 3):</b> <b>(a)</b> Full MATH-500 $\Delta\text{pass@8}$ over Standard GRPO scales monotonically across Levels 1–5 on both <code>Qwen3.5-4B</code> (<code>+0.0 → +17.9 pts</code>) and <code>Qwen3.5-9B</code> (<code>+0.0 → +13.4 pts</code>). <b>(b)</b> Strategy diversity (MDiv) across all six math benchmarks (<code>1.5×–2.7×</code> Standard GRPO; 6-for-6 sweep on <code>9B</code>).</em>
</p>

> **Extended `2,048`-Token Budget Control (Exploration Crossover):** Even when eliminating tight truncation (`max_new_tokens=2048`), all three model families exhibit an **exploration crossover** — CGFD-GRPO expands multi-sample coverage (`pass@8/16`) above Standard GRPO: `Phi-4-mini` MATH-500 L5 reaches **73.1%** (`+7.4 pts` at `1.7%` truncation), `Qwen3.5-4B` leads AIME25 at **43.3%** (`+10.0 pts`), and `Qwen3.5-9B` leads AIME24 (**56.7%**, `+6.7 pts`) and AIME25 (**43.3%**, `+6.6 pts`).

---

## 🔬 Mechanism & Independent Audits

### 1. Blinded 1,350-Token Audit & Matched-Sparsity Mask Interventions

<p align="center">
  <img src="assets/fig3_mechanism_audit_mask.png" alt="Functional Entropy Audit and Mask Intervention" width="96%"/>
</p>
<p align="center">
  <em><b>Figure 4 (Paper Fig. 4):</b> <b>(a)</b> Blinded <code>GLM-5.4</code> functional audit of 1,350 tokens: top-20% positions are <code>14.0×</code> (<code>4B</code>) and <code>20.0×</code> (<code>Phi-4</code>) enriched for reasoning decisions, whereas <code>98.0%–98.7%</code> of bottom-20% tokens execute deterministic arithmetic/syntax. <b>(b)</b> Matched-sparsity mask intervention ($q=20\%$): adding entropy to <code>Bottom-20%</code> degrades below zero-entropy <code>Div-Only</code> (<code>−6.7 pts</code> L5), while <code>Top-20% (Ours)</code> outperforms <code>Random-20%</code> across math accuracy and official <code>DeBERTa</code> distinctness/utility.</em>
</p>

### 2. Long-Horizon 400-Step Stability

<p align="center">
  <img src="assets/fig4_long400_stability.png" alt="Long-Horizon 400-Step Stability" width="96%"/>
</p>
<p align="center">
  <em><b>Figure 5 (Paper Fig. 5):</b> Over an independent 400-step cosine trajectory on <code>Qwen3.5-4B</code>, selective protection keeps bottom-80% entropy bounded ($\le 1.81$ nats vs. Global Ent collapse at $10.99$ nats), while $S^+$ semantic anchoring sustains <code>+21%</code> BGE / <code>+27.6%</code> Qwen3 / <code>+45.7%</code> lexical <code>1−SB4</code> diversity, wins <code>5–0</code> on neutral <code>GLM-5.4</code> quality, reaches <code>81.4%</code> MATH-500 <code>pass@8</code>, and overtakes <code>Fork-Only</code> on official <code>DeBERTa</code> utility at steps 350–400.</em>
</p>

<details>
<summary><b>📈 Click to expand: High-Temperature Decoding Control (Appendix Fig. 6)</b></summary>
<br/>
<p align="center">
  <img src="assets/fig5_hightemp_control.png" alt="High-Temperature Decoding Control" width="94%"/>
</p>
<p align="center">
  <em>Raising inference temperature ($T \in \{1.0, 1.2, 1.4\}$) on Standard GRPO cannot match CGFD-GRPO's frontier: MATH <code>pass@1</code> drops <code>54.2% → 48.5%</code>, MDiv stalls at <code>0.039</code>, and $T=1.4$ drags NoveltyBench utility below the untrained Base model.</em>
</p>
</details>

---

## 🤗 12 Pretrained LoRA Adapters

All **12 core LoRA adapters** (`r=16`, `alpha=32`, `lora_dropout=0.05`) across 3 model families × 4 RL methods are hosted in a single repository:
👉 **[`northwind-nlp/cgfd-grpo-lora-adapters`](https://huggingface.co/northwind-nlp/cgfd-grpo-lora-adapters)**

| Base Model | Method | Hugging Face Subfolder | Full MATH-500 p@1 / p@8 | MDiv | DeBERTa D@8 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `Qwen/Qwen3.5-4B` | Standard GRPO | [`qwen3.5-4b/standard-grpo`](https://huggingface.co/northwind-nlp/cgfd-grpo-lora-adapters/tree/main/qwen3.5-4b/standard-grpo) | 54.2 / 67.0 | 0.027 | 4.12 |
| `Qwen/Qwen3.5-4B` | DRA-GRPO | [`qwen3.5-4b/dra-grpo`](https://huggingface.co/northwind-nlp/cgfd-grpo-lora-adapters/tree/main/qwen3.5-4b/dra-grpo) | 60.5 / 74.2 | 0.049 | 4.92 |
| `Qwen/Qwen3.5-4B` | Global Ent (`0.005`) | [`qwen3.5-4b/global-ent-0.005`](https://huggingface.co/northwind-nlp/cgfd-grpo-lora-adapters/tree/main/qwen3.5-4b/global-ent-0.005) | 61.1 / 72.2 | 0.042 | 4.30 |
| `Qwen/Qwen3.5-4B` | **CGFD-GRPO (Ours)** | **[`qwen3.5-4b/cgfd-grpo`](https://huggingface.co/northwind-nlp/cgfd-grpo-lora-adapters/tree/main/qwen3.5-4b/cgfd-grpo)** | **63.5 / 79.0** | **0.067** | **5.40** |
| `microsoft/Phi-4-mini-instruct` | Standard GRPO | [`phi-4-mini/standard-grpo`](https://huggingface.co/northwind-nlp/cgfd-grpo-lora-adapters/tree/main/phi-4-mini/standard-grpo) | 60.4 / 73.6 | 0.042 | 3.75 |
| `microsoft/Phi-4-mini-instruct` | DRA-GRPO | [`phi-4-mini/dra-grpo`](https://huggingface.co/northwind-nlp/cgfd-grpo-lora-adapters/tree/main/phi-4-mini/dra-grpo) | 54.4 / 71.2 | 0.055 | 4.02 |
| `microsoft/Phi-4-mini-instruct` | Global Ent (`0.005`) | [`phi-4-mini/global-ent-0.005`](https://huggingface.co/northwind-nlp/cgfd-grpo-lora-adapters/tree/main/phi-4-mini/global-ent-0.005) | **61.0 / 74.4** | 0.048 | 4.04 |
| `microsoft/Phi-4-mini-instruct` | **CGFD-GRPO (Ours)** | **[`phi-4-mini/cgfd-grpo`](https://huggingface.co/northwind-nlp/cgfd-grpo-lora-adapters/tree/main/phi-4-mini/cgfd-grpo)** | 59.0 / 74.2 | **0.056** | **4.43** |
| `Qwen/Qwen3.5-9B` | Standard GRPO | [`qwen3.5-9b/standard-grpo`](https://huggingface.co/northwind-nlp/cgfd-grpo-lora-adapters/tree/main/qwen3.5-9b/standard-grpo) | 61.4 / 68.6 | 0.031 | 3.63 |
| `Qwen/Qwen3.5-9B` | DRA-GRPO | [`qwen3.5-9b/dra-grpo`](https://huggingface.co/northwind-nlp/cgfd-grpo-lora-adapters/tree/main/qwen3.5-9b/dra-grpo) | 48.2 / 61.2 | 0.032 | 3.45 |
| `Qwen/Qwen3.5-9B` | Global Ent (`0.005`) | [`qwen3.5-9b/global-ent-0.005`](https://huggingface.co/northwind-nlp/cgfd-grpo-lora-adapters/tree/main/qwen3.5-9b/global-ent-0.005) | **67.1 / 77.8** | 0.046 | 3.85 |
| `Qwen/Qwen3.5-9B` | **CGFD-GRPO (Ours)** | **[`qwen3.5-9b/cgfd-grpo`](https://huggingface.co/northwind-nlp/cgfd-grpo-lora-adapters/tree/main/qwen3.5-9b/cgfd-grpo)** | 63.3 / 77.2 | **0.069** | **4.01** |

### Load Any Adapter in 6 Lines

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

## 🚀 Quickstart & Reproducibility

### 1. Environment Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Dataset Preparation

```bash
python3 scripts/prepare_datasets.py --out_dir data
python3 scripts/prepare_extra_math.py --out_dir data
```

### 3. Training (All 3 Models × Baselines & Ablations)

```bash
# CGFD-GRPO (150 steps, single 80GB A100)
bash scripts/train_cgfd_grpo.sh qwen4b ours 150
bash scripts/train_cgfd_grpo.sh phi4 ours 150
bash scripts/train_cgfd_grpo.sh qwen9b ours 150

# Baselines & ablations: standard | dra | entropy | clip_higher | ours_no_div | ours_no_fork | ungated | ours_rand20 | ours_bot20
bash scripts/train_cgfd_grpo.sh qwen4b standard 150
bash scripts/train_cgfd_grpo.sh qwen4b ours_rand20 150
bash scripts/train_cgfd_grpo.sh qwen4b ours_bot20 150
```

### 4. Evaluation & Independent Audits

```bash
# Full MATH-500 (500 problems) + 5 competition benchmarks + NoveltyBench
bash scripts/eval_pipeline.sh Qwen/Qwen3.5-4B outputs/qwen4b_ours_s150/final_adapter outputs/qwen4b_ours_s150

# Anti-circularity cross-encoder & official DeBERTa-v3-Large audit
python3 eval/r8_gpu0_anticirc_eval.py

# High-budget (2,048-token) exploration crossover evaluation
python3 eval/r9_budget2048_v2.py
```

For neutral external LLM judge (`GLM-5.4`, `Kimi-3.1-Pro`), 262-problem mathematical strategy audit, and 1,350-token functional audit, copy `.env.example` to `.env` and set `OPENAI_API_KEY` and `OPENAI_BASE_URL`.

---

<details>
<summary><b>📂 Click to expand: Full Repository & Results Artifact Map (490+ files)</b></summary>

```text
.
├── assets/                           # High-resolution paper architecture & empirical figures
├── src/
│   ├── train_grpo.py                 # Unified GRPO / CGFD-GRPO / baseline & ablation trainer CLI
│   ├── trainer.py                    # DiversityGRPOTrainer (top-20% / random-20% / bottom-20% selective entropy)
│   ├── diversity_rewards.py          # Correctness-gated S+ strategy-skeleton diversity reward & DRA-GRPO
│   └── math_utils.py                 # SymPy verifier & answer-masked strategy skeleton extractor
├── eval/
│   ├── evaluate_all.py               # MATH-500 & NoveltyBench rollout evaluation
│   ├── eval_math500_full.py          # Full 500-problem MATH-500 pass@1/pass@8/MDiv & level stratification
│   ├── evaluate_extra_math.py        # AMC23, AIME24, AIME25, Minerva Math, OlympiadBench evaluation
│   ├── r9_budget2048_v2.py           # 2,048-token budget control (exploration crossover)
│   ├── r8_gpu0_anticirc_eval.py      # 4-encoder (BGE/MPNet/E5/Qwen3), lexical (1-SB4), & DeBERTa-v3-Large audit
│   ├── r8_cpu_llm_partition.py       # Independent LLM semantic partition audit
│   ├── r12_math_strat_matched262.py  # 262-problem matched math strategy audit + hypergeometric rarefaction
│   ├── r11_token_entropy_audit.py    # Blinded 1,350-token functional entropy role audit
│   ├── judge_api_panel.py            # Multi-family external judge panel (GLM-5.4, Kimi-3.1-Pro)
│   ├── judge_quality.py              # Local Qwen3.6-27B judge (self-family bias meta-evaluation)
│   ├── compute_utility_and_overhead.py # NoveltyBench deduplicated utility & training wall-clock overhead
│   └── plot_acl_main_figures.py      # Paper figure generation script
├── scripts/
│   ├── prepare_datasets.py           # Prepares MATH train/test & NoveltyBench curated prompts
│   ├── prepare_extra_math.py         # Prepares AMC23, AIME24, AIME25, Minerva Math, OlympiadBench
│   ├── train_cgfd_grpo.sh            # Unified training launcher
│   └── eval_pipeline.sh              # Unified evaluation launcher
└── results/                          # Complete structured evaluation JSONs & logs across all 34 runs
    ├── runs/<run_name>/              # Per-run configs, train/reward logs, MATH-500, competition math, judges
    ├── anticirc_audit/               # Cross-encoder, lexical, DeBERTa-v3-Large, and 262-problem strategy audits
    ├── budget2048_control/           # All 14 arms' 2,048-token budget control summaries
    └── token_entropy_audit/          # Blinded 1,350-token functional audit samples, traces, and summaries
```

</details>

---

## 📄 License

Released under the [MIT License](LICENSE). Base models (`Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-9B`, `microsoft/Phi-4-mini-instruct`) remain subject to their respective upstream licenses.
