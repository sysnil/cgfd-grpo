import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from peft import PeftModel
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "src")
from math_utils import extract_answer, extract_strategy_skeleton, is_math_correct

MATH_SYS = (
    "You are a helpful mathematics assistant. Solve the problem step by step "
    "and put your final answer inside \\boxed{}."
)

MODELS = {
    "qwen4b": "Qwen/Qwen3.5-4B",
    "phi4": "microsoft/Phi-4-mini-instruct",
    "qwen9b": "Qwen/Qwen3.5-9B",
}

# Ordered so highest-priority comparisons finish first!
ARMS = [
    # Qwen3.5-4B core trio first
    ("qwen4b", "r1_base_qwen35_4b", False),
    ("qwen4b", "r1_standard_qwen35_4b", True),
    ("qwen4b", "r1_ours_qwen35_4b", True),
    # Phi-4-mini core trio next
    ("phi4", "r2_base_phi4_mini", False),
    ("phi4", "r2_standard_phi4_mini", True),
    ("phi4", "r2_ours_phi4_mini", True),
    # Qwen3.5-9B core trio next
    ("qwen9b", "r3_base_qwen35_9b", False),
    ("qwen9b", "r3_standard_qwen35_9b", True),
    ("qwen9b", "r3_ours_qwen35_9b", True),
    # Remaining key baselines + MPNet-train v2
    ("qwen4b", "r8_ours_mpnet_v2_qwen35_4b", True),
    ("qwen4b", "r14_dra_official_qwen35_4b", True),
    ("qwen4b", "r2_ent005_qwen35_4b", True),
    ("phi4", "r2_ent005_phi4_mini", True),
    ("qwen9b", "r3_ent005_qwen35_9b", True),
]


def pass_at_k(n: int, c: int, k: int) -> float:
    if n < k:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def mean_cos_dist(embs: np.ndarray) -> float:
    n = len(embs)
    if n <= 1:
        return 0.0
    sim = np.clip(embs @ embs.T, -1.0, 1.0)
    dist = np.clip(1.0 - sim, 0.0, 2.0)
    return float(dist[np.triu_indices(n, k=1)].mean())


def format_prompt(tok, problem: str) -> str:
    msgs = [{"role": "system", "content": MATH_SYS}, {"role": "user", "content": problem}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def generate_batch(model, tok, prompt_strs: list[str], k: int, max_new_tokens: int, temperature: float):
    expanded = [p for p in prompt_strs for _ in range(k)]
    enc = tok(expanded, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
    plen = enc["input_ids"].shape[1]
    with torch.inference_mode():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.95,
            pad_token_id=tok.pad_token_id,
        )
    grouped_txt, grouped_len = [], []
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id
    for i in range(len(prompt_strs)):
        base = i * k
        txts, lens = [], []
        for j in range(k):
            gen_ids = out[base + j][plen:]
            # True generated length excluding trailing pads
            valid_len = int((gen_ids != pad_id).sum().item()) if pad_id is not None else int(gen_ids.numel())
            # Also check if hit max_new_tokens without EOS
            txts.append(tok.decode(gen_ids, skip_special_tokens=True).strip())
            lens.append(valid_len)
        grouped_txt.append(txts)
        grouped_len.append(lens)
    return grouped_txt, grouped_len


def load_benchmarks(data_dir: Path):
    m500 = [json.loads(l) for l in open(data_dir / "math500_test.jsonl", encoding="utf-8")]
    m500_l5 = [r for r in m500 if int(r.get("level", 0)) == 5]
    aime24 = [json.loads(l) for l in open(data_dir / "aime24_test.jsonl", encoding="utf-8")]
    aime25 = [json.loads(l) for l in open(data_dir / "aime25_test.jsonl", encoding="utf-8")]
    return [
        ("math500_l5", m500_l5, 8),
        ("aime24", aime24, 16),
        ("aime25", aime25, 16),
    ]


def eval_arm(fam: str, run_name: str, has_adapter: bool, root: Path, out_dir: Path, benches, bge_enc, mpnet_enc, max_new_tokens: int, temp: float, seed: int):
    sum_file = out_dir / f"{run_name}_budget{max_new_tokens}_summary.json"
    if sum_file.exists():
        print(f"[budget{max_new_tokens}] SKIP cached {run_name}", flush=True)
        return json.loads(sum_file.read_text())

    model_path = MODELS[fam]
    adapter_path = root / run_name / "final_adapter"
    if has_adapter and not adapter_path.exists():
        print(f"[budget{max_new_tokens}] WARN missing adapter {adapter_path}, skipping", flush=True)
        return None

    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    use_trc = (fam != "phi4")
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=use_trc)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=use_trc,
        attn_implementation="sdpa",
        device_map="cuda:0",
    )
    if has_adapter:
        model = PeftModel.from_pretrained(model, str(adapter_path))
        model = model.merge_and_unload()
    model.eval()

    seq_bs = 32 if fam == "qwen9b" else 64
    arm_summary = {"run": run_name, "family": fam, "max_new_tokens": max_new_tokens, "benchmarks": {}}

    for bname, rows, k in benches:
        tb = time.time()
        pbs = max(1, seq_bs // k)
        rec_path = out_dir / f"{run_name}_{bname}_budget{max_new_tokens}.jsonl"
        records = []
        p1s, p8s, p16s, majs = [], [], [], []
        all_lens, all_tr, all_ok = [], [], []
        bge_mdivs, mp_mdivs = [], []

        for s in range(0, len(rows), pbs):
            batch = rows[s : s + pbs]
            p_strs = [format_prompt(tok, r["problem"]) for r in batch]
            b_gens, b_lens = generate_batch(model, tok, p_strs, k, max_new_tokens, temp)
            for r, gens, lens in zip(batch, b_gens, b_lens):
                gold = str(r["answer"])
                oks = [int(is_math_correct(g, gold) > 0.5) for g in gens]
                c = sum(oks)
                p1s.append(c / k)
                p8s.append(pass_at_k(k, c, min(8, k)))
                if k >= 16:
                    p16s.append(pass_at_k(k, c, 16))
                preds = [extract_answer(g) for g in gens if extract_answer(g)]
                maj_ok = int(is_math_correct(f"\\boxed{{{Counter(preds).most_common(1)[0][0]}}}", gold) > 0.5) if preds else 0
                majs.append(maj_ok)

                trs = [int(L >= max_new_tokens - 6) for L in lens]
                all_lens.extend(lens)
                all_tr.extend(trs)
                all_ok.extend(oks)

                pos_gens = [g for g, ok in zip(gens, oks) if ok]
                if len(pos_gens) >= 2:
                    skels = [extract_strategy_skeleton(g) or "empty" for g in pos_gens]
                    with torch.inference_mode():
                        eb = bge_enc.encode(skels, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
                    bge_mdivs.append(mean_cos_dist(eb))
                    if mpnet_enc is not None:
                        with torch.inference_mode():
                            em = mpnet_enc.encode(skels, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
                        mp_mdivs.append(mean_cos_dist(em))

                records.append({
                    "id": r.get("id", ""),
                    "answer": gold,
                    "corrects": oks,
                    "tok_lens": lens,
                    "truncated": trs,
                    "maj_ok": maj_ok,
                    "gens": gens,
                })

        with open(rec_path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        nt_ok = [ok for tr, ok in zip(all_tr, all_ok) if not tr]
        b_res = {
            "n": len(rows),
            "k": k,
            "pass@1": float(np.mean(p1s)),
            "pass@8": float(np.mean(p8s)),
            "pass@16": float(np.mean(p16s)) if p16s else None,
            "maj@k": float(np.mean(majs)),
            "mean_tok": float(np.mean(all_lens)),
            "trunc_rate": float(np.mean(all_tr)),
            "nontr_acc": float(np.mean(nt_ok)) if nt_ok else 0.0,
            "mdiv_bge": float(np.mean(bge_mdivs)) if bge_mdivs else 0.0,
            "mdiv_mpnet": float(np.mean(mp_mdivs)) if mp_mdivs else 0.0,
            "n_ge2_correct": len(bge_mdivs),
            "elapsed_sec": round(time.time() - tb, 1),
        }
        arm_summary["benchmarks"][bname] = b_res
        p16_str = f" p@16={b_res['pass@16']*100:4.1f}%" if b_res["pass@16"] is not None else ""
        print(
            f"[budget{max_new_tokens}:{bname:10s}] {run_name:28s} | "
            f"Tok={b_res['mean_tok']:6.1f} Tr={b_res['trunc_rate']*100:4.1f}% | "
            f"p@1={b_res['pass@1']*100:4.1f}% p@8={b_res['pass@8']*100:4.1f}%{p16_str} | "
            f"MDiv(BGE)={b_res['mdiv_bge']:.4f} MDiv(MP)={b_res['mdiv_mpnet']:.4f} ({b_res['elapsed_sec']}s)",
            flush=True,
        )

    arm_summary["total_sec"] = round(time.time() - t0, 1)
    sum_file.write_text(json.dumps(arm_summary, indent=2))
    del model
    torch.cuda.empty_cache()
    return arm_summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_new_tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--families", type=str, default="qwen4b,phi4,qwen9b")
    ap.add_argument("--runs", type=str, default="")
    ap.add_argument("--master_suffix", type=str, default="")
    args = ap.parse_args()

    if args.runs.strip():
        run_order = [x.strip() for x in args.runs.split(",") if x.strip()]
        arm_map = {a[1]: a for a in ARMS}
        target_arms = [arm_map[r] for r in run_order if r in arm_map]
    else:
        fam_set = {x.strip() for x in args.families.split(",") if x.strip()}
        target_arms = [a for a in ARMS if a[0] in fam_set]

    root = Path("results/runs")
    data_dir = Path("data")
    out_dir = root / f"budget{args.max_new_tokens}_control"
    out_dir.mkdir(parents=True, exist_ok=True)

    benches = load_benchmarks(data_dir)
    print(f"[budget{args.max_new_tokens}] Target arms ({len(target_arms)}): {[a[1] for a in target_arms]} | Benchmarks: {[(b, len(r), k) for b, r, k in benches]}", flush=True)

    bge_enc = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
    try:
        mpnet_enc = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cpu")
    except Exception as e:
        print(f"[budget{args.max_new_tokens}] WARN MPNet load failed ({e}), will compute BGE only (raw gens saved).", flush=True)
        mpnet_enc = None

    suf = f"_{args.master_suffix}" if args.master_suffix else ""
    master_path = out_dir / f"master_budget{args.max_new_tokens}{suf}.json"
    master = json.loads(master_path.read_text()) if master_path.exists() else {}

    for fam, run_name, has_adapter in target_arms:
        res = eval_arm(fam, run_name, has_adapter, root, out_dir, benches, bge_enc, mpnet_enc, args.max_new_tokens, args.temperature, args.seed)
        if res is not None:
            master[run_name] = res
            master_path.write_text(json.dumps(master, indent=2))

    print(f"\n[budget{args.max_new_tokens}] ALL {len(target_arms)} ARMS COMPLETED.", flush=True)


if __name__ == "__main__":
    main()
