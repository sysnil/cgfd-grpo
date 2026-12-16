import socket
import argparse
import concurrent.futures
import json
import os
import re
import time
from pathlib import Path

import httpx
import numpy as np

JUDGE_SYS = (
    'You are an impartial, strict evaluator of AI responses. '
    'Rate the response to the user prompt on overall quality (fluency, coherence, relevance, constraint following, and helpfulness) '
    'on an integer scale from 1 to 10, where 1 means gibberish/broken/completely off-topic and 10 means excellent. '
    'Respond ONLY with a JSON object like {"score": 8}.'
)


def parse_score(text: str) -> float | None:
    if not text:
        return None
    m = re.search(r'"score"\s*:\s*(\d+(?:\.\d+)?)', text)
    if m:
        v = float(m.group(1))
        if 1.0 <= v <= 10.0:
            return v
    m2 = re.search(r'\b(10|[1-9])\b', text)
    if m2:
        return float(m2.group(1))
    return None


def score_one(client: httpx.Client, base_url: str, headers: dict, model: str, prompt: str, response: str, max_retries: int = 5):
    user_msg = f'Prompt:\n{prompt}\n\nResponse:\n{response[:1500]}\n\nScore (1-10) in JSON:'
    payload = {
        'model': model,
        'messages': [
            {'role': 'system', 'content': JUDGE_SYS},
            {'role': 'user', 'content': user_msg},
        ],
        'temperature': 0.0,
        'max_tokens': 1024,
    }
    for attempt in range(max_retries):
        try:
            r = client.post(f'{base_url}/chat/completions', headers=headers, json=payload, timeout=60.0)
            if r.status_code == 200:
                j = r.json()
                msg = j['choices'][0]['message']
                content = msg.get('content') or ''
                sc = parse_score(content)
                if sc is None:
                    sc = parse_score(msg.get('reasoning_content') or '')
                if sc is not None:
                    return sc
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(20.0, 1.5 * (2 ** attempt)))
                continue
        except Exception:
            time.sleep(min(15.0, 1.5 * (2 ** attempt)))
    return None


def run_judge_for_model(model: str, outputs_root: Path, max_prompts: int, samples_per_prompt: int, workers: int, verify_ssl: bool = True):
    base_url = os.environ['JUDGE_BASE_URL'].rstrip('/')
    api_key = os.environ['JUDGE_API_KEY']
    headers = {'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'}
    safe_name = model.replace('/', '_')
    out_fname = f'quality_judge_{safe_name}.json'

    cand = sorted(outputs_root.glob('r*_*')) + sorted(outputs_root.glob('r*_*/eval_step*'))
    targets = [
        d for d in cand
        if (d / 'cross_generations.jsonl').exists()
        and (d / 'eval_summary.json').exists()
        and not (d / out_fname).exists()
    ]
    print(f'[api-judge:{model}] Found {len(targets)} runs to score (workers={workers})', flush=True)
    if not targets:
        return

    limits = httpx.Limits(max_connections=workers + 4, max_keepalive_connections=workers)
    with httpx.Client(limits=limits, verify=verify_ssl) as client:
        for run_dir in targets:
            t0 = time.time()
            rows = [json.loads(l) for l in open(run_dir / 'cross_generations.jsonl', encoding='utf-8')][: max_prompts]
            pairs = []
            for r in rows:
                for g in r['gens'][: samples_per_prompt]:
                    pairs.append((r['prompt'], g))

            scores = [None] * len(pairs)
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                fut_map = {
                    ex.submit(score_one, client, base_url, headers, model, p, g): idx
                    for idx, (p, g) in enumerate(pairs)
                }
                for fut in concurrent.futures.as_completed(fut_map):
                    idx = fut_map[fut]
                    try:
                        scores[idx] = fut.result()
                    except Exception:
                        scores[idx] = None

            valid = [s for s in scores if s is not None]
            res = {
                'judge_model': model,
                'n_scored': len(valid),
                'n_total': len(pairs),
                'mean_quality': float(np.mean(valid)) if valid else 0.0,
                'std_quality': float(np.std(valid)) if valid else 0.0,
                'pct_ge7': float(np.mean([s >= 7.0 for s in valid])) if valid else 0.0,
                'pct_le3': float(np.mean([s <= 3.0 for s in valid])) if valid else 0.0,
                'elapsed_sec': round(time.time() - t0, 1),
                'scores': scores,
            }
            if len(valid) >= max(1, int(0.5 * len(pairs))):
                with open(run_dir / out_fname, 'w', encoding='utf-8') as f:
                    json.dump(res, f, indent=2)
            else:
                print(f'[api-judge:{model}] SKIP saving {run_dir.name}: too few valid scores ({len(valid)}/{len(pairs)})', flush=True)
            print(
                f'[api-judge:{model}] {str(run_dir.relative_to(outputs_root)):42s} | mean={res["mean_quality"]:.2f} (+/-{res["std_quality"]:.2f}) '
                f'ge7={res["pct_ge7"]*100:4.1f}% le3={res["pct_le3"]*100:4.1f}% n={len(valid)}/{len(pairs)} ({res["elapsed_sec"]}s)',
                flush=True,
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=str, required=True)
    ap.add_argument('--outputs_root', type=str, default='results/runs')
    ap.add_argument('--max_prompts', type=int, default=50)
    ap.add_argument('--samples_per_prompt', type=int, default=4)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--host_override', type=str, default='')
    ap.add_argument('--insecure', action='store_true')
    args = ap.parse_args()
    if args.host_override and '=' in args.host_override:
        h_name, h_ip = args.host_override.split('=', 1)
        _orig_gai = socket.getaddrinfo
        def _patched_gai(host, port, *a, **kw):
            if host == h_name:
                host = h_ip
            return _orig_gai(host, port, *a, **kw)
        socket.getaddrinfo = _patched_gai
    run_judge_for_model(args.model, Path(args.outputs_root), args.max_prompts, args.samples_per_prompt, args.workers, verify_ssl=not args.insecure)


if __name__ == '__main__':
    main()
