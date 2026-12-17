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

| Model | Method | MATH-500 p@1 | MATH-500 p@8 | MDiv (BGE) | NoveltyBench $\text{D2}$ | $\text{Cl}_{20}$ | DeBERTa D@8 | $\mathrm{Util}_{0.8}@4$ (GLM / Kimi) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3.5-4B`** | Base | 42.7 | 54.8 | 0.025 | 0.690 | 2.02 | 4.34 | 3.72 / 3.72 |
| | Standard GRPO | 54.2 | 67.0 | 0.027 | 0.694 | 2.09 | 4.12 | 3.75 / 3.66 |
| | Clip-Higher ($\epsilon_{\text{high}}=0.28$) | 59.6 | 72.8 | 0.033 | 0.694 | 2.13 | 4.22 | 3.81 / 3.74 |
| | Global Ent ($\alpha=0.005$) | 58.8 | 72.2 | 0.035 | 0.705 | 2.15 | 4.54 | 3.87 / 3.82 |
| | DRA-GRPO | 61.5 | 74.2 | 0.046 | 0.704 | 2.07 | 4.50 | 3.86 / 3.80 |
| | **CGFD-GRPO (Ours)** | **63.5** | **79.0** | **0.067** | **0.748** | **2.65** | **5.40** | **4.02 / 4.03** |
| **`Phi-4-mini`** | Base | 53.7 | 77.2 | 0.060 | 0.683 | 2.39 | 4.48 | 3.90 / 3.86 |
| | Standard GRPO | 59.4 | 77.2 | 0.042 | 0.668 | 1.98 | 4.15 | 3.53 / 3.39 |
| | DRA-GRPO | 53.8 | **78.4** | **0.061** | 0.669 | 1.99 | 4.09 | 3.55 / 3.50 |
| | Global Ent ($\alpha=0.005$) | **60.0** | **78.4** | 0.048 | 0.680 | 2.16 | 4.37 | **3.64** / 3.60 |
| | **CGFD-GRPO (Ours)** | 58.0 | 78.2 | 0.056 | **0.686** | **2.25** | **4.43** | 3.56 / **3.64** |
| **`Qwen3.5-9B`** | Base | 41.2 | 51.6 | 0.024 | 0.642 | 1.96 | 3.72 | 3.92 / 3.80 |
| | Standard GRPO | 57.7 | 68.6 | 0.030 | 0.636 | 1.97 | 3.78 | 3.79 / 3.74 |
| | DRA-GRPO | 47.2 | 58.4 | 0.028 | 0.660 | 1.95 | 3.66 | **3.95 / 3.88** |
| | Global Ent ($\alpha=0.005$) | **65.3** | **77.8** | 0.040 | 0.669 | **2.07** | 3.97 | 3.91 / **3.88** |
| | **CGFD-GRPO (Ours)** | 63.8 | 77.2 | **0.067** | **0.679** | 2.03 | **4.01** | 3.83 / 3.82 |

### 1b. Multi-Seed Stability (`Qwen3.5-4B`, `seed ∈ {42, 123, 456}`, mean ± std)

| Method | MATH p@1 | MATH p@8 | L5 p@8 | BGE MDiv | MPNet MDiv | DeBERTa D@8 | BGE $\mathrm{Util}_{0.8}@4$ (GLM / Kimi) | DeBERTa $\mathrm{Util}_{0.8}@4$ (GLM / Kimi) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Standard GRPO | 53.8 ± 2.4 | 66.7 ± 2.7 | 38.8 ± 3.4 | 0.0271 ± 0.0003 | 0.0404 ± 0.0010 | 4.29 ± 0.16 | 3.79 ± 0.07 / 3.73 ± 0.05 | 5.32 ± 0.14 / 5.13 ± 0.14 |
| DRA-GRPO | 57.3 ± 3.8 | 70.6 ± 3.3 | 44.3 ± 5.1 | 0.0421 ± 0.0094 | 0.0645 ± 0.0149 | 4.45 ± 0.06 | 3.76 ± 0.09 / 3.72 ± 0.10 | 5.39 ± 0.19 / 5.28 ± 0.14 |
| **CGFD-GRPO (Ours)** | **59.3 ± 6.5** | **75.5 ± 4.4** | **51.0 ± 6.2** | **0.0615 ± 0.0075** | **0.0931 ± 0.0112** | **5.22 ± 0.28** | **3.88 ± 0.13 / 3.83 ± 0.17** | **5.46 ± 0.16 / 5.35 ± 0.17** |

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
| `Qwen/Qwen3.5-4B` | DRA-GRPO | [`qwen3.5-4b/dra-grpo`](https://huggingface.co/northwind-nlp/cgfd-grpo-lora-adapters/tree/main/qwen3.5-4b/dra-grpo) | 61.5 / 74.2 | 0.046 | 4.50 |
| `Qwen/Qwen3.5-4B` | Global Ent (`0.005`) | [`qwen3.5-4b/global-ent-0.005`](https://huggingface.co/northwind-nlp/cgfd-grpo-lora-adapters/tree/main/qwen3.5-4b/global-ent-0.005) | 58.8 / 72.2 | 0.035 | 4.54 |
| `Qwen/Qwen3.5-4B` | **CGFD-GRPO (Ours)** | **[`qwen3.5-4b/cgfd-grpo`](https://huggingface.co/northwind-nlp/cgfd-grpo-lora-adapters/tree/main/qwen3.5-4b/cgfd-grpo)** | **63.5 / 79.0** | **0.067** | **5.40** |
| `microsoft/Phi-4-mini-instruct` | Standard GRPO | [`phi-4-mini/standard-grpo`](https://huggingface.co/northwind-nlp/cgfd-grpo-lora-adapters/tree/main/phi-4-mini/standard-grpo) | 59.4 / 77.2 | 0.042 | 4.15 |
| `microsoft/Phi-4-mini-instruct` | DRA-GRPO | [`phi-4-mini/dra-grpo`](https://huggingface.co/northwind-nlp/cgfd-grpo-lora-adapters/tree/main/phi-4-mini/dra-grpo) | 53.8 / **78.4** | **0.061** | 4.09 |
| `microsoft/Phi-4-mini-instruct` | Global Ent (`0.005`) | [`phi-4-mini/global-ent-0.005`](https://huggingface.co/northwind-nlp/cgfd-grpo-lora-adapters/tree/main/phi-4-mini/global-ent-0.005) | **60.0 / 78.4** | 0.048 | 4.37 |
| `microsoft/Phi-4-mini-instruct` | **CGFD-GRPO (Ours)** | **[`phi-4-mini/cgfd-grpo`](https://huggingface.co/northwind-nlp/cgfd-grpo-lora-adapters/tree/main/phi-4-mini/cgfd-grpo)** | 58.0 / 78.2 | 0.056 | **4.43** |
| `Qwen/Qwen3.5-9B` | Standard GRPO | [`qwen3.5-9b/standard-grpo`](https://huggingface.co/northwind-nlp/cgfd-grpo-lora-adapters/tree/main/qwen3.5-9b/standard-grpo) | 57.7 / 68.6 | 0.030 | 3.78 |
| `Qwen/Qwen3.5-9B` | DRA-GRPO | [`qwen3.5-9b/dra-grpo`](https://huggingface.co/northwind-nlp/cgfd-grpo-lora-adapters/tree/main/qwen3.5-9b/dra-grpo) | 47.2 / 58.4 | 0.028 | 3.66 |
| `Qwen/Qwen3.5-9B` | Global Ent (`0.005`) | [`qwen3.5-9b/global-ent-0.005`](https://huggingface.co/northwind-nlp/cgfd-grpo-lora-adapters/tree/main/qwen3.5-9b/global-ent-0.005) | **65.3 / 77.8** | 0.040 | 3.97 |
| `Qwen/Qwen3.5-9B` | **CGFD-GRPO (Ours)** | **[`qwen3.5-9b/cgfd-grpo`](https://huggingface.co/northwind-nlp/cgfd-grpo-lora-adapters/tree/main/qwen3.5-9b/cgfd-grpo)** | 63.8 / 77.2 | **0.067** | **4.01** |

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
pip install -r requirements.txt          # compatible minimum versions
# Or install exact A100 experimental versions:
# pip install -r requirements-lock.txt
```

### 2. Dataset Preparation

```bash
python3 scripts/prepare_datasets.py --out_dir data
python3 scripts/prepare_extra_math.py --out_dir data
```

> **Reproducibility & Implementation Notes:**
> - **Per-model archived hyperparameters** (exact match to `results/runs/*/run_config.json`): `div_lambda=0.4` across all three CGFD-GRPO main runs; `fork_entropy_coef=0.025` for `Qwen3.5-4B / 9B` and `0.015` for `Phi-4-mini` (handled automatically by `scripts/train_cgfd_grpo.sh`).
> - **DRA-GRPO baseline (`--arm dra` vs. `--arm dra_density`)**: Archived runs in `results/runs/*_dra_*` used the correctness-gated multiplicative group-novelty variant (`--arm dra`); we also provide `--arm dra_density` implementing inverse-similarity-density weighting on $S^+$ (Chen et al., ACL 2026 Eq. 5).
> - **Verifier & skeleton robustness fixes**: `src/math_utils.py` includes post-audit fixes for balanced nested `\boxed{...}` stripping, decimal fallback parsing, and dollar-wrapped `math_verify` calls (verified via `python3 -m unittest tests/test_math_utils.py`); `eval/eval_math500_full.py` supports `--force_rescore` to recompute metrics from saved raw completions.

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
