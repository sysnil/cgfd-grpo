import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from math_utils import extract_answer, extract_strategy_skeleton, is_math_correct

MATH_SYS = (
    'You are a helpful mathematics assistant. Solve the problem step by step '
    'and put your final answer inside \\boxed{}.'
)

BENCH_CFG = {
    'amc23': ('amc23_test.jsonl', 16),
    'aime24': ('aime24_test.jsonl', 16),
    'aime25': ('aime25_test.jsonl', 16),
    'minerva': ('minerva_test.jsonl', 8),
    'olympiad': ('olympiad_test.jsonl', 8),
}


def pass_at_k(n: int, c: int, k: int) -> float:
    if n < k:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def mean_pairwise_cos_dist(embs: np.ndarray) -> float:
    n = len(embs)
    if n <= 1:
        return 0.0
    sim = np.clip(embs @ embs.T, -1.0, 1.0)
    dist = np.clip(1.0 - sim, 0.0, 2.0)
    return float(dist[np.triu_indices(n, k=1)].mean())


def format_prompt(tokenizer, problem: str) -> str:
    msgs = [{'role': 'system', 'content': MATH_SYS}, {'role': 'user', 'content': problem}]
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def generate_batch(model, tokenizer, prompt_strs: list[str], k: int, max_new_tokens: int, temperature: float) -> list[list[str]]:
    expanded = []
    for p in prompt_strs:
        expanded.extend([p] * k)
    enc = tokenizer(expanded, return_tensors='pt', padding=True, truncation=True, max_length=2048).to(model.device)
    plen = enc['input_ids'].shape[1]
    with torch.inference_mode():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.95,
            pad_token_id=tokenizer.pad_token_id,
        )
    grouped = []
    for i in range(len(prompt_strs)):
        base = i * k
        grouped.append([tokenizer.decode(out[base + j][plen:], skip_special_tokens=True).strip() for j in range(k)])
    return grouped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_path', type=str, required=True)
    ap.add_argument('--adapter_path', type=str, default='')
    ap.add_argument('--output_dir', type=str, required=True)
    ap.add_argument('--data_dir', type=str, default='data')
    ap.add_argument('--benchmarks', type=str, default='amc23,aime24,aime25,minerva,olympiad', help='comma-separated: amc23,aime24,aime25,minerva,olympiad')
    ap.add_argument('--max_new_tokens', type=int, default=1024)
    ap.add_argument('--seq_batch_size', type=int, default=32)
    ap.add_argument('--temperature', type=float, default=0.7)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    benches = [b.strip() for b in args.benchmarks.split(',') if b.strip()]
    pending = [b for b in benches if not (out_dir / f'extra_math_{b}.json').exists()]
    if not pending:
        print(f'[extra_math] All requested benchmarks already done for {out_dir.name}: {benches}', flush=True)
        return

    print(f'[extra_math] Loading {args.model_path} adapter={args.adapter_path or "NONE"} for {pending}', flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = 'left'

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, local_files_only=False, dtype=torch.bfloat16, attn_implementation='sdpa', device_map='cuda:0'
    )
    if args.adapter_path:
        model = PeftModel.from_pretrained(model, args.adapter_path)
        model = model.merge_and_unload()
    model.eval()

    encoder = SentenceTransformer('BAAI/bge-small-en-v1.5', device='cuda:0')
    encoder.eval()

    for b in pending:
        fname, n_samples = BENCH_CFG[b]
        rows = [json.loads(l) for l in open(data_dir / fname, encoding='utf-8')]
        pbs = max(1, args.seq_batch_size // n_samples)
        t0 = time.time()
        print(f'[extra_math:{b}] {out_dir.name} | {len(rows)} probs x n={n_samples} (pbs={pbs}, max_tok={args.max_new_tokens})', flush=True)

        p1_list, p8_list, p16_list, maj_list, mdiv_list, raw_div_list = [], [], [], [], [], []
        gen_records = []

        for s in range(0, len(rows), pbs):
            batch = rows[s : s + pbs]
            p_strs = [format_prompt(tok, r['problem']) for r in batch]
            batch_gens = generate_batch(model, tok, p_strs, n_samples, args.max_new_tokens, args.temperature)

            for r, gens in zip(batch, batch_gens):
                corrects = [int(is_math_correct(g, r['answer']) > 0.5) for g in gens]
                c = sum(corrects)
                p1_list.append(pass_at_k(n_samples, c, 1))
                p8_list.append(pass_at_k(n_samples, c, 8))
                if n_samples >= 16:
                    p16_list.append(pass_at_k(n_samples, c, 16))

                non_empty = [a for a in (extract_answer(g) for g in gens) if a]
                if non_empty:
                    maj_ans = Counter(non_empty).most_common(1)[0][0]
                    maj_ok = int(is_math_correct(f'\\boxed{{{maj_ans}}}', r['answer']) > 0.5)
                else:
                    maj_ok = 0
                maj_list.append(maj_ok)

                with torch.inference_mode():
                    raw_embs = encoder.encode([g[:1200] if g else 'empty' for g in gens], normalize_embeddings=True, show_progress_bar=False)
                    raw_div_list.append(mean_pairwise_cos_dist(raw_embs))
                    pos_skels = [extract_strategy_skeleton(g) for g, ok in zip(gens, corrects) if ok]
                    if len(pos_skels) >= 2:
                        pos_embs = encoder.encode(pos_skels, normalize_embeddings=True, show_progress_bar=False)
                        mdiv_list.append(mean_pairwise_cos_dist(pos_embs))

                gen_records.append({'id': r['id'], 'answer': r['answer'], 'corrects': corrects, 'maj_ok': maj_ok})

            done_n = len(gen_records)
            if done_n % 20 < pbs or done_n == len(rows):
                extra_s = f' p@16={np.mean(p16_list):.3f}' if p16_list else ''
                print(
                    f'  [{b} {done_n}/{len(rows)}] p@1={np.mean(p1_list):.3f} p@8={np.mean(p8_list):.3f}{extra_s} '
                    f'MDiv={np.mean(mdiv_list) if mdiv_list else 0:.3f} ({time.time()-t0:.0f}s)',
                    flush=True,
                )

        summary = {
            'benchmark': b,
            'run': out_dir.name,
            'n_problems': len(rows),
            'n_samples': n_samples,
            'pass@1': float(np.mean(p1_list)),
            'pass@8': float(np.mean(p8_list)),
            'pass@16': float(np.mean(p16_list)) if p16_list else None,
            'maj@n': float(np.mean(maj_list)),
            'MDiv': float(np.mean(mdiv_list)) if mdiv_list else 0.0,
            'n_probs_with_ge2_correct': len(mdiv_list),
            'all_raw_cos_dist': float(np.mean(raw_div_list)),
            'elapsed_sec': round(time.time() - t0, 1),
        }
        with open(out_dir / f'extra_math_{b}.json', 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2)
        with open(out_dir / f'extra_math_{b}_records.jsonl', 'w', encoding='utf-8') as f:
            for rec in gen_records:
                f.write(json.dumps(rec) + '\n')
        print(f'[extra_math:{b}] DONE {out_dir.name}: {json.dumps(summary)}', flush=True)


if __name__ == '__main__':
    main()
