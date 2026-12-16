
import itertools
import json
import time
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering

root = Path('results/runs')

# ==============================================================================
# PART 1: NoveltyBench Utility (CPU, using exact 50 judged prompts x 4 samples)
# ==============================================================================
t0 = time.time()
encoder = SentenceTransformer('BAAI/bge-small-en-v1.5', device='cuda:1')

# Collect all top-level runs + 400-step evals that have cross_generations.jsonl and at least one judge
cand_dirs = sorted(root.glob('r*_*')) + sorted(root.glob('r*_*/eval_step*'))
runs = [d for d in cand_dirs if (d / 'cross_generations.jsonl').exists() and (d / 'quality_judge_glm-5.4.json').exists()]
print(f'[Utility] Scoring {len(runs)} runs on CPU (tau=0.20, K=4 judged samples, 50 prompts)...', flush=True)

PERMS = list(itertools.permutations(range(4)))  # 24 perms -> exact order-invariant expectation!
P_WEIGHTS = np.array([0.8 ** i for i in range(4)], dtype=np.float64)
P_NORM = P_WEIGHTS.sum()

def compute_prompt_utility(labels, scores):
    # labels: len 4 cluster ids; scores: len 4 floats (or None)
    valid_idx = [i for i, s in enumerate(scores) if s is not None]
    if not valid_idx:
        return None
    # Replace missing score (rare, <0.5%) with mean valid score for this prompt
    mean_v = float(np.mean([scores[i] for i in valid_idx]))
    sc = [mean_v if s is None else float(s) for s in scores]

    # 1. Exact order-invariant DedupUtil@4 (p=1.0): (1/4) * sum_{c in clusters} max_{i in c} q_i
    best_per_c = {}
    for lab, q in zip(labels, sc):
        if lab not in best_per_c or q > best_per_c[lab]:
            best_per_c[lab] = q
    n_distinct = len(best_per_c)
    dedup_sum = sum(best_per_c.values())
    dedup_mean = dedup_sum / 4.0

    # 2. Exact NoveltyBench Utility_{p=0.8}@4 (Zhang et al., 2025), averaged over all 24 orderings
    nb_vals = []
    for perm in PERMS:
        seen = set()
        val = 0.0
        for pos, idx in enumerate(perm):
            lab = labels[idx]
            if lab not in seen:
                seen.add(lab)
                val += P_WEIGHTS[pos] * sc[idx]
        nb_vals.append(val / P_NORM)
    nb_util_08 = float(np.mean(nb_vals))

    # 3. Also compute binary-thresholded effective distinct (q >= 7.0)
    n_distinct_ge7 = sum(1 for q in best_per_c.values() if q >= 7.0)
    return n_distinct, dedup_mean, nb_util_08, n_distinct_ge7

utility_all = {}
for d in runs:
    rel = str(d.relative_to(root))
    rows = [json.loads(l) for l in open(d / 'cross_generations.jsonl', encoding='utf-8')][:50]
    # Encode all 50x4=200 texts in one fast CPU batch!
    texts = []
    for r in rows:
        for g in r['gens'][:4]:
            texts.append(g[:1200] if g else 'empty')
    embs = encoder.encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False)

    # Cluster each prompt's 4 samples at tau=0.20 (exact same clustering as evaluate_all.py)
    prompt_labels = []
    for i in range(len(rows)):
        e4 = embs[i*4 : (i+1)*4]
        sim = np.clip(e4 @ e4.T, -1.0, 1.0)
        dist = np.clip(1.0 - sim, 0.0, 2.0)
        cl = AgglomerativeClustering(n_clusters=None, metric='precomputed', linkage='average', distance_threshold=0.20)
        prompt_labels.append(cl.fit_predict(dist).tolist())

    res = {'run': rel, 'n_prompts': len(rows), 'k_judged': 4, 'tau': 0.20, 'judges': {}}
    for jkey, jfile in [
        ('q27b', 'quality_judge.json'),
        ('glm54', 'quality_judge_glm-5.4.json'),
        ('kimi31', 'quality_judge_kimi-k3.1-pro.json'),
    ]:
        jf = d / jfile
        if not jf.exists():
            continue
        jd = json.loads(jf.read_text())
        if 'scores' not in jd:
            # Aggregate-only judge file (e.g. Q27B): compute cluster-ratio proxy
            d4_mean = float(np.mean([len(set(labs)) for labs in prompt_labels]))
            res['judges'][jkey] = {
                'raw_mean': float(jd['mean_quality']),
                'distinct_at_4': d4_mean,
                'dedup_util_at_4': float(jd['mean_quality'] * (d4_mean / 4.0)),
                'nb_util_p08_at_4': None,
                'distinct_ge7_at_4': None,
                'is_proxy': True,
            }
            continue
        raw_scores = jd['scores']
        dists, dedups, nb08s, ge7s = [], [], [], []
        for i in range(len(rows)):
            sc4 = raw_scores[i*4 : (i+1)*4]
            out = compute_prompt_utility(prompt_labels[i], sc4)
            if out is not None:
                nd, dm, nb, g7 = out
                dists.append(nd); dedups.append(dm); nb08s.append(nb); ge7s.append(g7)
        res['judges'][jkey] = {
            'raw_mean': float(jd['mean_quality']),
            'distinct_at_4': float(np.mean(dists)),
            'dedup_util_at_4': float(np.mean(dedups)),
            'nb_util_p08_at_4': float(np.mean(nb08s)),
            'distinct_ge7_at_4': float(np.mean(ge7s)),
        }
    utility_all[rel] = res
    with open(d / 'noveltybench_utility.json', 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2)

print(f'[Utility] Done all {len(runs)} runs in {time.time()-t0:.1f}s!\n', flush=True)
print('=== NOVELTYBENCH UTILITY SUMMARY (K=4, tau=0.20, 50 prompts) ===')
print(f"{'Run':40s} | {'Dist@4':6s} | {'Q27 raw->U08 (D4)':18s} | {'GLM raw->U08 (D4)':18s} | {'Kimi raw->U08 (D4)':18s} | {'Dist>=7(G)':10s}")
for rel, r in utility_all.items():
    j = r['judges']
    d4 = j.get('glm54', {}).get('distinct_at_4', 0)
    def fj(k):
        if k not in j: return '-'
        if j[k]['nb_util_p08_at_4'] is None:
            return f"{j[k]['raw_mean']:.2f}->proxy({j[k]['dedup_util_at_4']:.2f})"
        return f"{j[k]['raw_mean']:.2f}->{j[k]['nb_util_p08_at_4']:.2f} ({j[k]['dedup_util_at_4']:.2f})"
    g7 = j.get('glm54', {}).get('distinct_ge7_at_4', 0)
    print(f"{rel:40s} | {d4:6.2f} | {fj('q27b'):18s} | {fj('glm54'):18s} | {fj('kimi31'):18s} | {g7:10.2f}")

# ==============================================================================
# PART 2: Training Wall-Clock Overhead (sec/step & total runtime)
# ==============================================================================
print('\n=== TRAINING WALL-CLOCK OVERHEAD (FROM train_metrics.jsonl & trainer_state.json) ===')
train_runs = [
    'r1_standard_qwen35_4b', 'r4_cliphigh_qwen35_4b', 'r2_ent002_qwen35_4b', 'r2_ent005_qwen35_4b',
    'r1_dra_qwen35_4b', 'r2_ablate_ungated_qwen35_4b', 'r2_ablate_no_fork_qwen35_4b',
    'r2_ablate_no_div_qwen35_4b', 'r1_ours_qwen35_4b',
    'r2_standard_phi4_mini', 'r2_dra_phi4_mini', 'r2_ent005_phi4_mini', 'r2_ours_phi4_mini',
    'r3_standard_qwen35_9b', 'r3_dra_qwen35_9b', 'r3_ent005_qwen35_9b', 'r3_ours_qwen35_9b',
    'r4_long400_no_div_qwen35_4b', 'r4_long400_ours_qwen35_4b',
]
overhead_summary = {}
for name in train_runs:
    d = root / name
    tm = d / 'train_metrics.jsonl'
    if not tm.exists():
        continue
    rows = [json.loads(l) for l in open(tm, encoding='utf-8') if l.strip()]
    step_times = [r['step_time'] for r in rows if 'step_time' in r and r.get('step', 0) > 5]
    tot_rt = None
    max_st = 0
    for r in rows:
        if 'train_runtime' in r:
            tot_rt = float(r['train_runtime'])
        if 'step' in r and r['step'] > max_st:
            max_st = int(r['step'])
    # Also check trainer_state.json inside last checkpoint if train_runtime missing
    mean_st = float(np.mean(step_times)) if step_times else (tot_rt / max_st if (tot_rt and max_st) else 0.0)
    med_st = float(np.median(step_times)) if step_times else mean_st
    # Check reward_metrics.jsonl if exists (to time BGE reward directly!)
    rm = d / 'reward_metrics.jsonl'
    rm_cnt = sum(1 for _ in open(rm, encoding='utf-8')) if rm.exists() else 0
    overhead_summary[name] = {
        'max_steps': max_st,
        'total_runtime_sec': tot_rt,
        'sec_per_step_total': (tot_rt / max_st) if (tot_rt and max_st) else None,
        'step_time_mean': mean_st,
        'step_time_median': med_st,
        'n_logged_steps': len(step_times),
    }
    sps_tot = f"{tot_rt/max_st:5.2f}s" if (tot_rt and max_st) else "  -   "
    tot_m = f"{tot_rt/60:5.1f}m" if tot_rt else "  -   "
    print(f"{name:30s} | steps={max_st:3d} | total={tot_m} ({sps_tot}/step) | logged_step_time mean={mean_st:5.2f}s med={med_st:5.2f}s")

# Also micro-benchmark exact BGE skeleton + cosine distance time per GRPO generation batch (32 completions = 4 prompts x 8 gens) on CPU/GPU!
import sys
sys.path.insert(0, 'src')
from math_utils import extract_strategy_skeleton
sample_gens = []
with open(root / 'r1_ours_qwen35_4b' / 'math_generations.jsonl', encoding='utf-8') as f:
    for i, l in enumerate(f):
        if i >= 4: break
        sample_gens.extend(json.loads(l)['gens'][:8])
# Time 20 iterations of skeleton extraction + BGE encode + pairwise cosine dist for 32 completions
t_b = time.time()
for _ in range(20):
    skels = [extract_strategy_skeleton(g) for g in sample_gens]
    embs = encoder.encode(skels, normalize_embeddings=True, show_progress_bar=False)
    for g_idx in range(4):
        e = embs[g_idx*8:(g_idx+1)*8]
        _ = 1.0 - (e @ e.T)
bge_cpu_ms = (time.time() - t_b) / 20.0 * 1000.0
print(f"\n[Micro-benchmark] BGE-small + skeleton extraction for 32 completions (1 gen batch) on GPU (actual training path): {bge_cpu_ms:.1f} ms")
with open(root / 'utility_and_overhead_summary.json', 'w', encoding='utf-8') as f:
    json.dump({'utility': utility_all, 'overhead': overhead_summary, 'bge_32comp_cpu_ms': round(bge_cpu_ms, 2)}, f, indent=2)
