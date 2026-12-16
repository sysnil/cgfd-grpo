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
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from peft import PeftModel
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering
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


def distinct_n(texts: list[str], n: int) -> float:
    ngrams = []
    for t in texts:
        toks = t.lower().split()
        if len(toks) >= n:
            ngrams.extend(tuple(toks[i : i + n]) for i in range(len(toks) - n + 1))
    if not ngrams:
        return 0.0
    return len(set(ngrams)) / len(ngrams)


def self_bleu4(texts: list[str]) -> float:
    if len(texts) < 2:
        return 0.0
    smooth = SmoothingFunction().method1
    toks_list = [t.lower().split() for t in texts]
    scores = []
    for i, hyp in enumerate(toks_list):
        if not hyp:
            continue
        refs = [toks_list[j] for j in range(len(toks_list)) if j != i and toks_list[j]]
        if not refs:
            continue
        scores.append(sentence_bleu(refs, hyp, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth))
    return float(np.mean(scores)) if scores else 0.0


def semantic_diversity_metrics(embs: np.ndarray, thresholds=(0.20, 0.25)) -> dict:
    n = len(embs)
    if n <= 1:
        out = {'mean_cos_dist': 0.0}
        for th in thresholds:
            out[f'clusters_t{int(th*100)}'] = 1.0
            out[f'cluster_entropy_t{int(th*100)}'] = 0.0
        return out
    sim = np.clip(embs @ embs.T, -1.0, 1.0)
    dist = np.clip(1.0 - sim, 0.0, 2.0)
    triu = dist[np.triu_indices(n, k=1)]
    out = {'mean_cos_dist': float(triu.mean())}
    for th in thresholds:
        clustering = AgglomerativeClustering(
            n_clusters=None,
            metric='precomputed',
            linkage='average',
            distance_threshold=th,
        )
        labels = clustering.fit_predict(dist)
        counts = np.bincount(labels)
        probs = counts / counts.sum()
        ent = float(-(probs * np.log(probs + 1e-12)).sum())
        out[f'clusters_t{int(th*100)}'] = float(len(counts))
        out[f'cluster_entropy_t{int(th*100)}'] = ent
    return out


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


def generate_batch_k_samples(
    model,
    tokenizer,
    prompt_strs: list[str],
    k: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float = 0.95,
) -> list[list[str]]:
    """Generate k samples for multiple prompts in a single batched GPU call (len(prompt_strs)*k sequences)."""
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
        gens = []
        base = p_idx * k
        for j in range(k):
            text = tokenizer.decode(out[base + j][padded_prompt_len:], skip_special_tokens=True)
            gens.append(text.strip())
        grouped.append(gens)
    return grouped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--adapter_path', type=str, default='')
    parser.add_argument('--math_data', type=str, required=True)
    parser.add_argument('--cross_data', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--math_n', type=int, default=200)
    parser.add_argument('--math_k', type=int, default=8)
    parser.add_argument('--math_max_tokens', type=int, default=768)
    parser.add_argument('--cross_n', type=int, default=100)
    parser.add_argument('--cross_k', type=int, default=8)
    parser.add_argument('--cross_max_tokens', type=int, default=384)
    parser.add_argument('--prompt_batch_size', type=int, default=4)  # 4 prompts x 8 = 32 seqs in parallel!
    parser.add_argument('--math_temp', type=float, default=0.7)
    parser.add_argument('--cross_temp', type=float, default=0.8)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(
        f'[eval] Loading model={args.model_path} adapter={args.adapter_path or "NONE"} '
        f'prompt_batch_size={args.prompt_batch_size} (seq_bs={args.prompt_batch_size * args.math_k})',
        flush=True,
    )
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

    encoder = SentenceTransformer('BAAI/bge-small-en-v1.5', device='cuda:0')
    encoder.eval()

    # ---------------- Dimension A: MATH-500 (batched) ----------------
    math_rows = [json.loads(l) for l in open(args.math_data, encoding='utf-8')][: args.math_n]
    math_results = []
    p1_list, p4_list, p8_list, maj_list = [], [], [], []
    pos_skel_div_list, all_raw_div_list, len_list = [], [], []

    print(f'[eval] Running MATH-500 ({len(math_rows)} problems x k={args.math_k}, batch={args.prompt_batch_size})...', flush=True)
    pbs = args.prompt_batch_size
    for b_start in range(0, len(math_rows), pbs):
        batch = math_rows[b_start : b_start + pbs]
        p_strs = [format_prompt(tokenizer, r['problem'], MATH_SYS, disable_thinking=True) for r in batch]
        batch_gens = generate_batch_k_samples(model, tokenizer, p_strs, args.math_k, args.math_max_tokens, temperature=args.math_temp)

        for row, gens in zip(batch, batch_gens):
            corrects = [int(is_math_correct(g, row['answer']) > 0.5) for g in gens]
            c = sum(corrects)
            p1_list.append(pass_at_k(args.math_k, c, 1))
            if args.math_k >= 4:
                p4_list.append(pass_at_k(args.math_k, c, 4))
            if args.math_k >= 8:
                p8_list.append(pass_at_k(args.math_k, c, 8))

            extracted = [extract_answer(g) for g in gens]
            non_empty = [a for a in extracted if a]
            if non_empty:
                maj_ans = Counter(non_empty).most_common(1)[0][0]
                maj_ok = int(is_math_correct(f'\\boxed{{{maj_ans}}}', row['answer']) > 0.5)
            else:
                maj_ok = 0
            maj_list.append(maj_ok)
            len_list.extend(len(g) for g in gens)

            with torch.inference_mode():
                raw_embs = encoder.encode([g[:1200] if g else 'empty' for g in gens], normalize_embeddings=True, show_progress_bar=False)
                all_raw_div_list.append(semantic_diversity_metrics(raw_embs)['mean_cos_dist'])
                pos_gens = [extract_strategy_skeleton(g) for g, ok in zip(gens, corrects) if ok]
                if len(pos_gens) >= 2:
                    pos_embs = encoder.encode(pos_gens, normalize_embeddings=True, show_progress_bar=False)
                    pos_skel_div_list.append(semantic_diversity_metrics(pos_embs)['mean_cos_dist'])

            math_results.append({
                'id': row['id'],
                'level': row.get('level', ''),
                'answer': row['answer'],
                'corrects': corrects,
                'maj_ok': maj_ok,
                'gens': gens,
            })

        done_n = len(math_results)
        if done_n % 20 < pbs or done_n == len(math_rows):
            print(
                f'  [MATH {done_n}/{len(math_rows)}] pass@1={np.mean(p1_list):.4f} '
                f'pass@8={np.mean(p8_list) if p8_list else 0:.4f} maj@8={np.mean(maj_list):.4f} '
                f'elapsed={time.time()-t0:.0f}s',
                flush=True,
            )

    with open(out_dir / 'math_generations.jsonl', 'w', encoding='utf-8') as f:
        for r in math_results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    # ---------------- Dimension B: Cross-Domain NoveltyBench (batched) ----------------
    cross_rows = [json.loads(l) for l in open(args.cross_data, encoding='utf-8')][: args.cross_n]
    cross_results = []
    d1_list, d2_list, d3_list, sbleu_list = [], [], [], []
    sem_dist_list, cl20_list, cl25_list, ent20_list, ent25_list = [], [], [], [], []
    prompt_centroids = []

    print(f'[eval] Running Cross-Domain NoveltyBench ({len(cross_rows)} prompts x k={args.cross_k}, batch={pbs})...', flush=True)
    for b_start in range(0, len(cross_rows), pbs):
        batch = cross_rows[b_start : b_start + pbs]
        p_strs = [format_prompt(tokenizer, r['prompt'], system_text=None, disable_thinking=True) for r in batch]
        batch_gens = generate_batch_k_samples(model, tokenizer, p_strs, args.cross_k, args.cross_max_tokens, temperature=args.cross_temp)

        for row, gens in zip(batch, batch_gens):
            d1_list.append(distinct_n(gens, 1))
            d2_list.append(distinct_n(gens, 2))
            d3_list.append(distinct_n(gens, 3))
            sbleu_list.append(self_bleu4(gens))

            with torch.inference_mode():
                embs = encoder.encode([g[:1200] if g else 'empty' for g in gens], normalize_embeddings=True, show_progress_bar=False)
            sm = semantic_diversity_metrics(embs, thresholds=(0.20, 0.25))
            sem_dist_list.append(sm['mean_cos_dist'])
            cl20_list.append(sm['clusters_t20'])
            cl25_list.append(sm['clusters_t25'])
            ent20_list.append(sm['cluster_entropy_t20'])
            ent25_list.append(sm['cluster_entropy_t25'])

            centroid = embs.mean(axis=0)
            norm = np.linalg.norm(centroid)
            if norm > 0:
                prompt_centroids.append(centroid / norm)

            cross_results.append({
                'id': row['id'],
                'prompt': row['prompt'],
                'gens': gens,
                'distinct_2': d2_list[-1],
                'self_bleu4': sbleu_list[-1],
                'sem_cos_dist': sm['mean_cos_dist'],
                'clusters_t20': sm['clusters_t20'],
            })

        done_n = len(cross_results)
        if done_n % 20 < pbs or done_n == len(cross_rows):
            print(
                f'  [CROSS {done_n}/{len(cross_rows)}] D2={np.mean(d2_list):.4f} '
                f'SelfBLEU={np.mean(sbleu_list):.4f} SemDist={np.mean(sem_dist_list):.4f} '
                f'Clusters@0.20={np.mean(cl20_list):.2f} elapsed={time.time()-t0:.0f}s',
                flush=True,
            )

    with open(out_dir / 'cross_generations.jsonl', 'w', encoding='utf-8') as f:
        for r in cross_results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    if len(prompt_centroids) >= 2:
        C = np.stack(prompt_centroids, axis=0)
        csim = C @ C.T
        cross_prompt_sim = float(csim[np.triu_indices(len(C), k=1)].mean())
    else:
        cross_prompt_sim = 0.0

    summary = {
        'model_path': args.model_path,
        'adapter_path': args.adapter_path,
        'elapsed_sec': round(time.time() - t0, 1),
        'math': {
            'n': len(math_rows),
            'k': args.math_k,
            'pass@1': float(np.mean(p1_list)),
            'pass@4': float(np.mean(p4_list)) if p4_list else 0.0,
            'pass@8': float(np.mean(p8_list)) if p8_list else 0.0,
            'maj@8': float(np.mean(maj_list)),
            'all_raw_cos_dist': float(np.mean(all_raw_div_list)),
            'correct_skel_cos_dist': float(np.mean(pos_skel_div_list)) if pos_skel_div_list else 0.0,
            'mean_char_len': float(np.mean(len_list)),
        },
        'cross_domain': {
            'n': len(cross_rows),
            'k': args.cross_k,
            'distinct_1': float(np.mean(d1_list)),
            'distinct_2': float(np.mean(d2_list)),
            'distinct_3': float(np.mean(d3_list)),
            'self_bleu4': float(np.mean(sbleu_list)),
            'sem_cos_dist': float(np.mean(sem_dist_list)),
            'clusters_t20': float(np.mean(cl20_list)),
            'clusters_t25': float(np.mean(cl25_list)),
            'cluster_entropy_t20': float(np.mean(ent20_list)),
            'cluster_entropy_t25': float(np.mean(ent25_list)),
            'cross_prompt_cos_sim': cross_prompt_sim,
        },
    }
    with open(out_dir / 'eval_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print('[eval] DONE! Summary:', json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
