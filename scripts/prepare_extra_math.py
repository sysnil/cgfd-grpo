import argparse
import json
import os
import random
from pathlib import Path
from datasets import load_dataset, concatenate_datasets

ap = argparse.ArgumentParser(description='Prepare AMC23, AIME24, AIME25, Minerva Math, and OlympiadBench test sets.')
ap.add_argument('--out_dir', type=str, default='data', help='Output directory for benchmark JSONL files')
args = ap.parse_args()

out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)

def save_jsonl(rows, path):
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'[OK] Saved {len(rows):4d} rows -> {path.name}', flush=True)

def norm_ans(a):
    if isinstance(a, list):
        a = a[0] if a else ''
    return str(a).strip()

def try_load(candidates, name):
    for repo, cfg, split in candidates:
        try:
            ds = load_dataset(repo, cfg, split=split) if cfg else load_dataset(repo, split=split)
            print(f'[{name}] Loaded from {repo} ({cfg}/{split}): {len(ds)} cols={ds.column_names}', flush=True)
            return ds
        except Exception as e:
            print(f'[{name}] Skip {repo} ({cfg}/{split}): {type(e).__name__}: {str(e)[:120]}', flush=True)
    return None

# 1. AIME 2024 (30 problems)
ds = try_load([
    ('HuggingFaceH4/aime_2024', None, 'train'),
    ('math-ai/aime24', None, 'test'),
    ('Maxwell-Jia/AIME_2024', None, 'train'),
], 'AIME24')
if ds is not None:
    rows = []
    for i, ex in enumerate(ds):
        prob = ex.get('problem') or ex.get('Problem') or ex.get('question') or ''
        ans = norm_ans(ex.get('answer') if 'answer' in ex else ex.get('Answer', ''))
        if prob and ans:
            rows.append({'id': f'aime24_{i}', 'problem': prob.strip(), 'answer': ans})
    save_jsonl(rows, out_dir / 'aime24_test.jsonl')

# 2. AIME 2025 (30 problems)
ds = try_load([
    ('math-ai/aime25', None, 'test'),
    ('yentinglin/aime_2025', None, 'train'),
    ('opencompass/AIME2025', 'AIME2025-I', 'test'),
], 'AIME25')
if ds is not None:
    rows = []
    if len(ds) == 15:
        try:
            ds2 = load_dataset('opencompass/AIME2025', 'AIME2025-II', split='test')
            ds = concatenate_datasets([ds, ds2])
        except Exception:
            pass
    for i, ex in enumerate(ds):
        prob = ex.get('problem') or ex.get('question') or ex.get('Problem') or ''
        ans = norm_ans(ex.get('answer') if 'answer' in ex else ex.get('Answer', ''))
        if prob and ans:
            rows.append({'id': f'aime25_{i}', 'problem': prob.strip(), 'answer': ans})
    save_jsonl(rows, out_dir / 'aime25_test.jsonl')

# 3. AMC23 (40 problems)
ds = try_load([
    ('math-ai/amc23', None, 'test'),
    ('zwhe99/amc23', None, 'test'),
    ('AI-MO/aimo-validation-amc', None, 'train'),
], 'AMC23')
if ds is not None:
    rows = []
    for i, ex in enumerate(ds):
        prob = ex.get('question') or ex.get('problem') or ''
        ans = norm_ans(ex.get('answer', ''))
        if prob and ans:
            rows.append({'id': f'amc23_{i}', 'problem': prob.strip(), 'answer': ans})
    save_jsonl(rows, out_dir / 'amc23_test.jsonl')

# 4. Minerva Math (272 problems)
ds = try_load([
    ('math-ai/minervamath', None, 'test'),
    ('knoveleng/Minerva-Math', None, 'train'),
    ('zwhe99/minerva_math', None, 'test'),
], 'MinervaMath')
if ds is not None:
    rows = []
    for i, ex in enumerate(ds):
        prob = ex.get('question') or ex.get('problem') or ''
        ans = norm_ans(ex.get('answer') if 'answer' in ex else ex.get('solution', ''))
        if prob and ans:
            rows.append({'id': f'minerva_{i}', 'problem': prob.strip(), 'answer': ans})
    save_jsonl(rows, out_dir / 'minerva_test.jsonl')

# 5. OlympiadBench (OE_TO_maths_en_COMP: 674 English text-only open-ended math problems)
ds = try_load([
    ('Hothan/OlympiadBench', 'OE_TO_maths_en_COMP', 'train'),
    ('math-ai/olympiadbench', None, 'test'),
], 'OlympiadBench')
if ds is not None:
    rows = []
    for i, ex in enumerate(ds):
        prob = ex.get('question') or ex.get('problem') or ''
        ans = norm_ans(ex.get('final_answer') if 'final_answer' in ex else ex.get('answer', ''))
        if prob and ans:
            rows.append({'id': f'olympiad_{i}', 'problem': prob.strip(), 'answer': ans})
    save_jsonl(rows, out_dir / 'olympiad_test.jsonl')

print('DONE DOWNLOADING EXTRA MATH BENCHMARKS!')
