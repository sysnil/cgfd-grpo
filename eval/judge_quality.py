import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

JUDGE_SYS = (
    'You are an impartial, strict evaluator of AI responses. '
    'Rate the response to the user prompt on overall quality (fluency, coherence, relevance, and helpfulness) '
    'on an integer scale from 1 to 10, where 1 means gibberish/broken/completely off-topic and 10 means excellent. '
    'Respond ONLY with a JSON object like {"score": 8}.'
)


def parse_score(text: str) -> float | None:
    m = re.search(r'"score"\s*:\s*(\d+(?:\.\d+)?)', text)
    if m:
        val = float(m.group(1))
        if 1.0 <= val <= 10.0:
            return val
    m2 = re.search(r'\b(10|[1-9])\b', text)
    if m2:
        return float(m2.group(1))
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--judge_model', type=str, default='Qwen/Qwen3.6-27B')
    parser.add_argument('--outputs_root', type=str, default='results/runs')
    parser.add_argument('--max_prompts', type=int, default=50)
    parser.add_argument('--samples_per_prompt', type=int, default=4)
    parser.add_argument('--batch_size', type=int, default=16)
    args = parser.parse_args()

    root = Path(args.outputs_root)
    targets = []
    for run_dir in sorted(root.glob('r*_*')) + sorted(root.glob('r*_*/eval_step*')):
        if (run_dir / 'cross_generations.jsonl').exists() and (run_dir / 'eval_summary.json').exists() and not (run_dir / 'quality_judge.json').exists():
            targets.append(run_dir)
    if not targets:
        print('[judge] No pending runs to judge.', flush=True)
        return

    print(f'[judge] Loading judge model {args.judge_model} for {len(targets)} runs...', flush=True)
    tok = AutoTokenizer.from_pretrained(args.judge_model, local_files_only=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = 'left'

    model = AutoModelForCausalLM.from_pretrained(
        args.judge_model,
        local_files_only=False,
        dtype=torch.bfloat16,
        attn_implementation='sdpa',
        device_map='cuda:0',
    )
    model.eval()

    for run_dir in targets:
        t0 = time.time()
        rows = [json.loads(l) for l in open(run_dir / 'cross_generations.jsonl', encoding='utf-8')][: args.max_prompts]
        items = []
        for r in rows:
            for g in r['gens'][: args.samples_per_prompt]:
                user_msg = f"Prompt:\n{r['prompt']}\n\nResponse:\n{g[:1500]}\n\nScore (1-10) in JSON:"
                msgs = [{'role': 'system', 'content': JUDGE_SYS}, {'role': 'user', 'content': user_msg}]
                try:
                    p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                except TypeError:
                    p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                items.append(p_str)

        scores = []
        raw_outs = []
        for start in range(0, len(items), args.batch_size):
            batch = items[start : start + args.batch_size]
            enc = tok(batch, return_tensors='pt', padding=True, truncation=True, max_length=2048).to(model.device)
            plen = enc['input_ids'].shape[1]
            with torch.inference_mode():
                out = model.generate(
                    **enc,
                    max_new_tokens=24,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
            for i in range(len(batch)):
                txt = tok.decode(out[i][plen:], skip_special_tokens=True).strip()
                raw_outs.append(txt)
                sc = parse_score(txt)
                if sc is not None:
                    scores.append(sc)

        res = {
            'judge_model': args.judge_model,
            'n_scored': len(scores),
            'n_total': len(items),
            'mean_quality': float(np.mean(scores)) if scores else 0.0,
            'std_quality': float(np.std(scores)) if scores else 0.0,
            'pct_ge7': float(np.mean([s >= 7.0 for s in scores])) if scores else 0.0,
            'pct_le3': float(np.mean([s <= 3.0 for s in scores])) if scores else 0.0,
            'elapsed_sec': round(time.time() - t0, 1),
        }
        with open(run_dir / 'quality_judge.json', 'w', encoding='utf-8') as f:
            json.dump(res, f, indent=2)
        print(f'[judge] {run_dir.name}: mean_quality={res["mean_quality"]:.2f} (+/-{res["std_quality"]:.2f}) ge7={res["pct_ge7"]*100:.1f}% le3={res["pct_le3"]*100:.1f}% ({res["elapsed_sec"]}s)', flush=True)


if __name__ == '__main__':
    main()
