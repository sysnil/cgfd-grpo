import argparse
import json
import os
import random
from pathlib import Path
from datasets import load_dataset, concatenate_datasets

ap = argparse.ArgumentParser(description='Prepare MATH train/test, GSM8K, and NoveltyBench curated datasets.')
ap.add_argument('--out_dir', type=str, default='data', help='Output directory for prepared JSONL files')
ap.add_argument('--allow_dolly_fallback', action='store_true', help='Allow Dolly-15K fallback if NoveltyBench fails to load (disabled by default for strict paper reproduction)')
args = ap.parse_args()

out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)

def save_jsonl(rows, path):
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'Saved {len(rows)} rows -> {path}')

# 1. MATH-500 (In-domain eval)
print('Loading MATH-500...')
m500 = load_dataset('HuggingFaceH4/MATH-500', split='test')
m500_rows = []
for i, ex in enumerate(m500):
    m500_rows.append({
        'id': f'math500_{i}',
        'problem': ex['problem'],
        'answer': ex['answer'],
        'subject': ex.get('subject', ''),
        'level': ex.get('level', ''),
    })
save_jsonl(m500_rows, out_dir / 'math500_test.jsonl')
m500_problems = set(r['problem'].strip() for r in m500_rows)

# 2. MATH train (try DigitalLearningGmbH/MATH-lighteval or EleutherAI/hendrycks_math)
print('Loading MATH train...')
math_train_rows = []
loaded_math = False
for repo in ['DigitalLearningGmbH/MATH-lighteval', 'hendrycks/competition_math']:
    try:
        ds = load_dataset(repo, split='train')
        for i, ex in enumerate(ds):
            prob = ex['problem'].strip()
            if prob in m500_problems:
                continue
            math_train_rows.append({
                'id': f'math_train_{i}',
                'problem': prob,
                'solution': ex.get('solution', ''),
                'type': ex.get('type', ''),
                'level': ex.get('level', ''),
            })
        loaded_math = True
        print(f'Loaded MATH train from {repo}: {len(math_train_rows)} examples')
        break
    except Exception as e:
        print(f'Failed {repo}: {e}')

if not loaded_math:
    subsets = ['algebra', 'counting_and_probability', 'geometry', 'intermediate_algebra', 'number_theory', 'prealgebra', 'precalculus']
    parts = [load_dataset('EleutherAI/hendrycks_math', s, split='train') for s in subsets]
    ds = concatenate_datasets(parts)
    for i, ex in enumerate(ds):
        prob = ex['problem'].strip()
        if prob in m500_problems:
            continue
        math_train_rows.append({
            'id': f'math_train_{i}',
            'problem': prob,
            'solution': ex.get('solution', ''),
            'type': ex.get('type', ''),
            'level': ex.get('level', ''),
        })
    print(f'Loaded MATH train from EleutherAI/hendrycks_math: {len(math_train_rows)} examples')

# Extract boxed answer for MATH train
def extract_boxed(text):
    idx = text.rfind('\\boxed{')
    if idx == -1:
        return ''
    depth = 0
    start = idx + len('\\boxed{')
    for j in range(start, len(text)):
        if text[j] == '{':
            depth += 1
        elif text[j] == '}':
            if depth == 0:
                return text[start:j].strip()
            depth -= 1
    return ''

clean_math = []
for r in math_train_rows:
    ans = extract_boxed(r['solution'])
    if ans:
        r['answer'] = ans
        clean_math.append(r)

random.Random(42).shuffle(clean_math)
save_jsonl(clean_math, out_dir / 'math_train.jsonl')

# 3. GSM8K test (secondary in-domain eval)
print('Loading GSM8K...')
gsm_test = load_dataset('openai/gsm8k', 'main', split='test')
gsm_rows = []
for i, ex in enumerate(gsm_test):
    ans = ex['answer'].split('####')[-1].strip()
    gsm_rows.append({'id': f'gsm8k_test_{i}', 'problem': ex['question'], 'answer': ans})
save_jsonl(gsm_rows, out_dir / 'gsm8k_test.jsonl')

# 4. Cross-Domain Homogenization Eval (try yimingzhang/novelty-bench, fallback/augment with databricks-dolly-15k creative/brainstorming/open_qa)
print('Loading Cross-Domain Open-Ended Eval...')
cross_rows = []
try:
    nb = load_dataset('yimingzhang/novelty-bench', split='curated')
    for i, ex in enumerate(nb):
        cross_rows.append({
            'id': f'noveltybench_{i}',
            'prompt': ex['prompt'],
            'category': ex.get('category', 'noveltybench'),
            'source': 'novelty-bench',
        })
    print(f'Loaded NoveltyBench curated: {len(cross_rows)}')
except Exception as e:
    print(f'NoveltyBench not loaded ({e}), trying dolly-15k...')

if len(cross_rows) != 100:
    if not args.allow_dolly_fallback:
        raise RuntimeError(
            f'Expected 100 curated NoveltyBench prompts for strict paper reproduction, got {len(cross_rows)}. '
            'Check Hugging Face access to yimingzhang/novelty-bench or pass --allow_dolly_fallback.'
        )
    dolly = load_dataset('databricks/databricks-dolly-15k', split='train')
    rng = random.Random(42)
    for cat in ['creative_writing', 'brainstorming', 'open_qa']:
        cands = [ex for ex in dolly if ex['category'] == cat and not ex.get('context', '').strip() and 20 <= len(ex['instruction']) <= 220]
        rng.shuffle(cands)
        for j, ex in enumerate(cands[:35]):
            cross_rows.append({
                'id': f'dolly_{cat}_{j}',
                'prompt': ex['instruction'].strip(),
                'category': cat,
                'source': 'dolly-15k',
            })
save_jsonl(cross_rows, out_dir / 'cross_domain_eval.jsonl')
print('ALL DATASETS READY!')
