import argparse
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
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


def format_prompt(tokenizer, user_text: str, system_text: str | None = None, disable_thinking: bool = True) -> str:
    msgs = []
    if system_text:
        msgs.append({'role': 'system', 'content': system_text})
    msgs.append({'role': 'user', 'content': user_text})
    try:
        if disable_thinking:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def generate_batch_k_samples(model, tokenizer, prompt_strs, k, max_new_tokens, temperature, top_p=0.95):
    expanded = []
    for p in prompt_strs:
        expanded.extend([p] * k)
    enc = tokenizer(expanded, return_tensors='pt', padding=True).to(model.device)
    padded_prompt_len = enc['input_ids'].shape[1]
    with torch.inference_mode():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=tokenizer.pad_token_id,
        )
    grouped = []
    for p_idx in range(len(prompt_strs)):
        base = p_idx * k
        gens = [
            tokenizer.decode(out[base + j][padded_prompt_len:], skip_special_tokens=True).strip()
            for j in range(k)
        ]
        grouped.append(gens)
    return grouped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_path', type=str, required=True)
    ap.add_argument('--adapter_path', type=str, default='')
    ap.add_argument('--math_data', type=str, default='data/math500_test.jsonl')
    ap.add_argument('--output_dir', type=str, required=True)
    ap.add_argument('--math_k', type=int, default=8)
    ap.add_argument('--math_max_tokens', type=int, default=768)
    ap.add_argument('--prompt_batch_size', type=int, default=8)
    ap.add_argument('--math_temp', type=float, default=0.7)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--force_rescore', action='store_true', help='Recompute correctness, maj@8, and MDiv from saved generations even if summary exists')
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    summary_path = out_dir / 'math500_full_summary.json'
    full_gen_path = out_dir / 'math500_full_generations.jsonl'
    if summary_path.exists() and not args.force_rescore:
        print(f'[math500-full] Already complete: {out_dir.name}, skipping (pass --force_rescore to recompute).', flush=True)
        return

    torch.manual_seed(args.seed + 500)
    np.random.seed(args.seed + 500)
    t0 = time.time()

    math_rows = [json.loads(l) for l in open(args.math_data, encoding='utf-8')]
    total_n = len(math_rows)
    assert total_n == 500, f'Expected 500 problems, got {total_n}'

    existing_rows = []
    if full_gen_path.exists():
        existing_rows = [json.loads(l) for l in open(full_gen_path, encoding='utf-8') if l.strip()]
    elif (out_dir / 'math_generations.jsonl').exists():
        existing_rows = [json.loads(l) for l in open(out_dir / 'math_generations.jsonl', encoding='utf-8') if l.strip()]

    for i, er in enumerate(existing_rows):
        if i >= total_n or er.get('id') != math_rows[i].get('id'):
            raise RuntimeError(f'ID mismatch at idx {i}: {er.get("id")} != {math_rows[i].get("id")}')

    start_idx = len(existing_rows)
    print(
        f'[math500-full] {out_dir.name} | reusing {start_idx}/500, generating remaining {total_n - start_idx} '
        f'(pbs={args.prompt_batch_size}, seq_bs={args.prompt_batch_size * args.math_k}, T={args.math_temp})',
        flush=True,
    )

    all_results = list(existing_rows)

    if args.force_rescore and all_results:
        print(f'[math500-full] --force_rescore active: recomputing correctness and maj@8 on {len(all_results)} cached problems...', flush=True)
        for rec in all_results:
            gens = rec['gens']
            gold = rec['answer']
            rec['corrects'] = [int(is_math_correct(g, gold) > 0.5) for g in gens]
            extracted = [extract_answer(g) for g in gens]
            non_empty = [a for a in extracted if a]
            if non_empty:
                maj_ans = Counter(non_empty).most_common(1)[0][0]
                rec['maj_ok'] = int(is_math_correct(f'\\boxed{{{maj_ans}}}', gold) > 0.5)
            else:
                rec['maj_ok'] = 0
        if len(all_results) == total_n:
            with open(full_gen_path, 'w', encoding='utf-8') as f:
                for rec in all_results:
                    f.write(json.dumps(rec, ensure_ascii=False) + '\n')

    if start_idx < total_n:
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=False)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = 'left'

        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            local_files_only=False,
            dtype=torch.bfloat16,
            attn_implementation='sdpa',
            device_map='cuda:0',
        )
        if args.adapter_path:
            model = PeftModel.from_pretrained(model, args.adapter_path)
            model = model.merge_and_unload()
        model.eval()

        with open(full_gen_path, 'w', encoding='utf-8') as f:
            for r in all_results:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')

        pbs = args.prompt_batch_size
        for b_start in range(start_idx, total_n, pbs):
            batch = math_rows[b_start : b_start + pbs]
            p_strs = [format_prompt(tokenizer, r['problem'], MATH_SYS, disable_thinking=True) for r in batch]
            batch_gens = generate_batch_k_samples(
                model, tokenizer, p_strs, args.math_k, args.math_max_tokens, temperature=args.math_temp
            )
            new_batch_rows = []
            for row, gens in zip(batch, batch_gens):
                corrects = [int(is_math_correct(g, row['answer']) > 0.5) for g in gens]
                extracted = [extract_answer(g) for g in gens]
                non_empty = [a for a in extracted if a]
                if non_empty:
                    maj_ans = Counter(non_empty).most_common(1)[0][0]
                    maj_ok = int(is_math_correct(f'\\boxed{{{maj_ans}}}', row['answer']) > 0.5)
                else:
                    maj_ok = 0
                rec = {
                    'id': row['id'],
                    'level': row.get('level', ''),
                    'answer': row['answer'],
                    'corrects': corrects,
                    'maj_ok': maj_ok,
                    'gens': gens,
                }
                all_results.append(rec)
                new_batch_rows.append(rec)

            with open(full_gen_path, 'a', encoding='utf-8') as f:
                for rec in new_batch_rows:
                    f.write(json.dumps(rec, ensure_ascii=False) + '\n')

            done_n = len(all_results)
            if (done_n - start_idx) % 40 < pbs or done_n == total_n:
                cur_p1 = np.mean([pass_at_k(args.math_k, sum(r['corrects']), 1) for r in all_results])
                cur_p8 = np.mean([pass_at_k(args.math_k, sum(r['corrects']), 8) for r in all_results])
                cur_maj = np.mean([r['maj_ok'] for r in all_results])
                print(
                    f'  [MATH500 {done_n}/500] p@1={cur_p1:.4f} p@8={cur_p8:.4f} maj@8={cur_maj:.4f} '
                    f'elapsed={time.time()-t0:.0f}s',
                    flush=True,
                )

        del model
        torch.cuda.empty_cache()

    encoder = SentenceTransformer('BAAI/bge-small-en-v1.5', device='cuda:0')
    encoder.eval()

    p1_list, p4_list, p8_list, maj_list = [], [], [], []
    all_raw_div_list, pos_skel_div_list, len_list = [], [], []
    level_buckets = defaultdict(lambda: {'p1': [], 'p8': [], 'maj': [], 'mdiv': []})

    for rec in all_results:
        gens = rec['gens']
        corrects = rec['corrects']
        k = len(gens)
        c = sum(corrects)
        p1 = pass_at_k(k, c, 1)
        p4 = pass_at_k(k, c, 4)
        p8 = pass_at_k(k, c, 8)
        maj = int(rec['maj_ok'])
        p1_list.append(p1)
        p4_list.append(p4)
        p8_list.append(p8)
        maj_list.append(maj)
        len_list.extend(len(g) for g in gens)

        lvl = str(rec.get('level', 'unknown'))
        level_buckets[lvl]['p1'].append(p1)
        level_buckets[lvl]['p8'].append(p8)
        level_buckets[lvl]['maj'].append(maj)

        with torch.inference_mode():
            raw_embs = encoder.encode([g[:1200] if g else 'empty' for g in gens], normalize_embeddings=True, show_progress_bar=False)
            all_raw_div_list.append(mean_cos_dist(raw_embs))
            pos_gens = [extract_strategy_skeleton(g) for g, ok in zip(gens, corrects) if ok]
            if len(pos_gens) >= 2:
                pos_embs = encoder.encode(pos_gens, normalize_embeddings=True, show_progress_bar=False)
                md = mean_cos_dist(pos_embs)
                pos_skel_div_list.append(md)
                level_buckets[lvl]['mdiv'].append(md)

    by_level = {}
    for lvl in sorted(level_buckets.keys()):
        b = level_buckets[lvl]
        by_level[lvl] = {
            'n': len(b['p1']),
            'pass@1': float(np.mean(b['p1'])),
            'pass@8': float(np.mean(b['p8'])),
            'maj@8': float(np.mean(b['maj'])),
            'correct_skel_cos_dist': float(np.mean(b['mdiv'])) if b['mdiv'] else 0.0,
        }

    summary = {
        'run': out_dir.name,
        'model_path': args.model_path,
        'adapter_path': args.adapter_path,
        'math_temp': args.math_temp,
        'reused_prefix': start_idx,
        'elapsed_sec': round(time.time() - t0, 1),
        'n': len(all_results),
        'k': args.math_k,
        'pass@1': float(np.mean(p1_list)),
        'pass@4': float(np.mean(p4_list)),
        'pass@8': float(np.mean(p8_list)),
        'maj@8': float(np.mean(maj_list)),
        'all_raw_cos_dist': float(np.mean(all_raw_div_list)),
        'correct_skel_cos_dist': float(np.mean(pos_skel_div_list)) if pos_skel_div_list else 0.0,
        'n_probs_with_ge2_correct': len(pos_skel_div_list),
        'mean_char_len': float(np.mean(len_list)),
        'by_level': by_level,
    }
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print(
        f'[math500-full] DONE {out_dir.name}: p@1={summary["pass@1"]:.4f} p@4={summary["pass@4"]:.4f} '
        f'p@8={summary["pass@8"]:.4f} maj@8={summary["maj@8"]:.4f} MDiv={summary["correct_skel_cos_dist"]:.4f} '
        f'({summary["elapsed_sec"]}s)',
        flush=True,
    )


if __name__ == '__main__':
    main()
