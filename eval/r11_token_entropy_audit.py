import argparse
import concurrent.futures
import json
import os
import random
import re
import socket
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import httpx
import numpy as np
import torch
from peft import PeftModel
from scipy.stats import chi2_contingency
from transformers import AutoModelForCausalLM, AutoTokenizer

MATH_SYS = (
    "You are a helpful mathematics assistant. Solve the problem step by step "
    "and put your final answer inside \\boxed{}."
)

CATEGORIES = ["STRATEGY_FORK", "DISCOURSE_STEP", "ARITH_EXEC", "SYNTAX_FORMAT"]

CLASSIFY_SYS = (
    "You are an expert NLP and mathematics-reasoning annotator. "
    "You will be given a short excerpt from a mathematical solution with ONE specific token marked inside >>>[TOKEN]<<<. "
    "Classify the functional role of that marked token in context into EXACTLY ONE of the following 4 categories:\n"
    "1. STRATEGY_FORK: A high-level mathematical decision or branching point — choosing a proof method, theorem, substitution, "
    "casework split, auxiliary variable/construction, or deciding which mathematical approach/concept to apply next.\n"
    "2. DISCOURSE_STEP: A reasoning/discourse connector or structural transition word framing the logical flow "
    "(e.g., 'Therefore', 'However', 'Notice', 'Next', 'Since', 'Alternatively', 'First', 'Step', 'Let', 'Suppose', 'Consider' when initiating a new reasoning move).\n"
    "3. ARITH_EXEC: Deterministic algebraic manipulation, arithmetic computation, numeric digit/value, variable echo, "
    "or mathematical operator forced by the immediately preceding equation (e.g., '=', '+', '-', numbers, routine symbol continuation).\n"
    "4. SYNTAX_FORMAT: Fixed grammatical continuation, subword suffix/piece, LaTeX formatting delimiter ($, \\, {, }), "
    "punctuation, article/preposition, or template filler.\n"
    'Respond ONLY with valid JSON of the form {"category": "STRATEGY_FORK"}.'
)


def patch_dns(host_override: str):
    if host_override and "=" in host_override:
        h_name, h_ip = host_override.split("=", 1)
        _orig = socket.getaddrinfo

        def _patched(host, port, *a, **kw):
            if host == h_name:
                host = h_ip
            return _orig(host, port, *a, **kw)

        socket.getaddrinfo = _patched


def load_env_file(path: str) -> dict:
    env = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k.replace("export ", "").strip()] = v.strip().strip("\"'")
    return env


def format_prompt(tok, problem: str) -> str:
    msgs = [{"role": "system", "content": MATH_SYS}, {"role": "user", "content": problem}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def extract_token_entropies(model_path: str, adapter_path: str, gen_jsonl: str, math_data: str, n_solutions: int, temperature: float, device: str):
    use_trc = "Phi-4" not in model_path
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=use_trc)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=use_trc,
        attn_implementation="sdpa",
        device_map=device,
    )
    if adapter_path and Path(adapter_path).exists():
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()
    model.eval()

    prob_map = {}
    for line in open(math_data, encoding="utf-8"):
        r = json.loads(line)
        prob_map[r["id"]] = r

    # Collect verified-correct L4/L5 (or any available) solutions
    selected = []
    for line in open(gen_jsonl, encoding="utf-8"):
        r = json.loads(line)
        pid = r.get("id", "")
        meta = prob_map.get(pid, {})
        lvl = int(r.get("level", meta.get("level", 5)))
        if lvl < 4:
            continue
        for g, ok in zip(r["gens"], r["corrects"]):
            if ok and g and len(g) >= 120:
                selected.append((pid, lvl, meta.get("problem", ""), g))
                break
        if len(selected) >= n_solutions:
            break

    print(f"[tok-audit] Computing exact teacher-forcing entropies on {len(selected)} correct L4/L5 solutions...", flush=True)
    all_tokens = []
    example_traces = []

    with torch.inference_mode():
        for s_idx, (pid, lvl, prob, sol) in enumerate(selected):
            p_str = format_prompt(tok, prob)
            p_ids = tok.encode(p_str, add_special_tokens=False)
            c_ids = tok.encode(sol, add_special_tokens=False)[:768]
            if len(c_ids) < 20:
                continue
            full_ids = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
            logits = model(input_ids=full_ids, use_cache=False).logits[0]
            # Predict completion token c_ids[t] from position len(p_ids) - 1 + t
            comp_logits = logits[len(p_ids) - 1 : len(p_ids) - 1 + len(c_ids), :].float() / temperature
            probs = torch.softmax(comp_logits, dim=-1)
            log_probs = torch.log_softmax(comp_logits, dim=-1)
            ents = -(probs * log_probs).sum(dim=-1).cpu().numpy()

            tok_strs = [tok.decode([tid], skip_special_tokens=False) for tid in c_ids]
            if s_idx < 5:
                example_traces.append({
                    "id": pid,
                    "level": lvl,
                    "problem": prob[:400],
                    "tokens": tok_strs[:250],
                    "entropies": [round(float(e), 4) for e in ents[:250]],
                })

            for t_pos, (t_str, ent_val) in enumerate(zip(tok_strs, ents)):
                left_ctx = "".join(tok_strs[max(0, t_pos - 14) : t_pos])
                right_ctx = "".join(tok_strs[t_pos + 1 : min(len(tok_strs), t_pos + 15)])
                all_tokens.append({
                    "sol_idx": s_idx,
                    "pid": pid,
                    "pos": t_pos,
                    "token": t_str,
                    "entropy": float(ent_val),
                    "left": left_ctx,
                    "right": right_ctx,
                })

    del model
    torch.cuda.empty_cache()
    print(f"[tok-audit] Extracted {len(all_tokens)} total completion tokens across {len(selected)} solutions.", flush=True)
    return all_tokens, example_traces


def surface_bucket_stats(bucket: list[dict]) -> dict:
    n = max(1, len(bucket))
    ents = [x["entropy"] for x in bucket]
    is_num_op = sum(1 for x in bucket if re.fullmatch(r"[\s0-9=+\-*/^(){}\[\]\\.,:;<>|]+", x["token"] or ""))
    is_word_start = sum(1 for x in bucket if re.match(r"^\s+[A-Za-z]{2,}", x["token"] or ""))
    is_subword = sum(1 for x in bucket if re.match(r"^[a-z]+$", x["token"] or ""))
    return {
        "n": len(bucket),
        "mean_entropy": float(np.mean(ents)),
        "median_entropy": float(np.median(ents)),
        "pct_num_op_latex": is_num_op / n * 100.0,
        "pct_word_start": is_word_start / n * 100.0,
        "pct_lowercase_subword": is_subword / n * 100.0,
    }


def parse_cat(text: str) -> str | None:
    if not text:
        return None
    for c in CATEGORIES:
        if re.search(rf'"category"\s*:\s*"{c}"', text):
            return c
    for c in CATEGORIES:
        if c in text:
            return c
    return None


def classify_one(client: httpx.Client, base_url: str, headers: dict, model: str, item: dict, max_retries: int = 5):
    user_msg = (
        f"Context with marked token:\n"
        f"{item['left']}>>>[{item['token']}]<<<{item['right']}\n\n"
        f'Classify ONLY the marked token >>>[{item["token"]}]<<< into one of '
        f"{CATEGORIES}. Return ONLY JSON {{\"category\": \"...\"}}:"
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": CLASSIFY_SYS},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.0,
        "max_tokens": 512,
    }
    for attempt in range(max_retries):
        try:
            r = client.post(f"{base_url}/chat/completions", headers=headers, json=payload, timeout=60.0)
            if r.status_code == 200:
                msg = r.json()["choices"][0]["message"]
                for field in ("content", "reasoning_content"):
                    c = parse_cat(msg.get(field) or "")
                    if c is not None:
                        return c
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(20.0, 1.5 * (2 ** attempt)))
                continue
        except Exception:
            time.sleep(min(15.0, 1.5 * (2 ** attempt)))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--model_path", type=str, required=True)
    ap.add_argument("--adapter_path", type=str, default="")
    ap.add_argument("--gen_jsonl", type=str, required=True)
    ap.add_argument("--math_data", type=str, default="data/math500_test.jsonl")
    ap.add_argument("--out_dir", type=str, default="results/runs/token_entropy_audit")
    ap.add_argument("--n_solutions", type=int, default=50)
    ap.add_argument("--samples_per_bucket", type=int, default=150)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--env_file", type=str, default=".env")
    ap.add_argument("--host_override", type=str, default="")
    ap.add_argument("--judge_model", type=str, default="glm-5.4")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    all_tokens, example_traces = extract_token_entropies(
        args.model_path, args.adapter_path, args.gen_jsonl, args.math_data,
        args.n_solutions, args.temperature, args.device
    )

    n = len(all_tokens)
    k20 = max(1, int(round(0.20 * n)))
    order = np.argsort([x["entropy"] for x in all_tokens])
    bot20 = [all_tokens[i] for i in order[:k20]]
    top20 = [all_tokens[i] for i in order[-k20:]]
    rand_idx = rng.sample(range(n), k20)
    rand20 = [all_tokens[i] for i in rand_idx]

    surf = {
        "top20": surface_bucket_stats(top20),
        "rand20": surface_bucket_stats(rand20),
        "bot20": surface_bucket_stats(bot20),
        "q20_threshold": float(all_tokens[order[k20 - 1]]["entropy"]),
        "q80_threshold": float(all_tokens[order[-k20]]["entropy"]),
    }
    print(f"[tok-audit:{args.tag}] Surface stats: {json.dumps(surf, indent=2)}", flush=True)

    # Build blinded shuffled sample across the 3 buckets
    m = args.samples_per_bucket
    blinded = []
    for bname, pool in [("top20", top20), ("rand20", rand20), ("bot20", bot20)]:
        chosen = rng.sample(pool, min(m, len(pool)))
        for item in chosen:
            rec = dict(item)
            rec["bucket"] = bname
            blinded.append(rec)
    rng.shuffle(blinded)

    patch_dns(args.host_override)
    env = load_env_file(args.env_file)
    base_url = env["JUDGE_BASE_URL"].rstrip("/")
    headers = {"Authorization": f"Bearer {env['JUDGE_API_KEY']}", "Content-Type": "application/json"}

    print(f"[tok-audit:{args.tag}] Sending {len(blinded)} blinded token-in-context snippets to {args.judge_model}...", flush=True)
    t0 = time.time()
    limits = httpx.Limits(max_connections=args.workers + 4, max_keepalive_connections=args.workers)
    with httpx.Client(verify=False, limits=limits) as client:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            cats = list(ex.map(lambda it: classify_one(client, base_url, headers, args.judge_model, it), blinded))

    for it, c in zip(blinded, cats):
        it["category"] = c

    # Contingency table: rows = [top20, rand20, bot20], cols = CATEGORIES
    table_counts = {}
    table_pcts = {}
    matrix = []
    for bname in ["top20", "rand20", "bot20"]:
        sub = [it for it in blinded if it["bucket"] == bname and it["category"] is not None]
        cnt = Counter(it["category"] for it in sub)
        tot = max(1, len(sub))
        table_counts[bname] = {c: cnt[c] for c in CATEGORIES}
        table_counts[bname]["n_valid"] = len(sub)
        table_pcts[bname] = {c: round(cnt[c] / tot * 100.0, 2) for c in CATEGORIES}
        table_pcts[bname]["reasoning_fork_plus_discourse"] = round((cnt["STRATEGY_FORK"] + cnt["DISCOURSE_STEP"]) / tot * 100.0, 2)
        table_pcts[bname]["deterministic_arith_plus_syntax"] = round((cnt["ARITH_EXEC"] + cnt["SYNTAX_FORMAT"]) / tot * 100.0, 2)
        matrix.append([cnt[c] for c in CATEGORIES])

    chi2, p_val, dof, _ = chi2_contingency(np.array(matrix))
    # Also Top-20% vs Bottom-20% pairwise chi2
    chi2_tb, p_tb, _, _ = chi2_contingency(np.array([matrix[0], matrix[2]]))

    result = {
        "tag": args.tag,
        "model_path": args.model_path,
        "adapter_path": args.adapter_path,
        "judge_model": args.judge_model,
        "elapsed_sec": round(time.time() - t0, 1),
        "surface_stats": surf,
        "counts": table_counts,
        "percentages": table_pcts,
        "chi2_3x4": {"chi2": float(chi2), "p_value": float(p_val), "dof": int(dof)},
        "chi2_top_vs_bot": {"chi2": float(chi2_tb), "p_value": float(p_tb)},
    }
    (out_dir / f"token_audit_{args.tag}_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out_dir / f"token_audit_{args.tag}_samples.json").write_text(json.dumps(blinded, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / f"token_audit_{args.tag}_traces.json").write_text(json.dumps(example_traces, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== BLINDED TOKEN ROLE AUDIT SUMMARY ({args.tag}) ===", flush=True)
    print(f"chi2 (3x4) = {chi2:.2f}, p = {p_val:.2e} | chi2 (Top vs Bot) = {chi2_tb:.2f}, p = {p_tb:.2e}", flush=True)
    for bname in ["top20", "rand20", "bot20"]:
        p = table_pcts[bname]
        print(
            f"  {bname:6s} (n={table_counts[bname]['n_valid']:3d}) | "
            f"STRAT={p['STRATEGY_FORK']:5.1f}% DISC={p['DISCOURSE_STEP']:5.1f}% (Fork+Disc={p['reasoning_fork_plus_discourse']:5.1f}%) | "
            f"ARITH={p['ARITH_EXEC']:5.1f}% SYNT={p['SYNTAX_FORMAT']:5.1f}% (Det={p['deterministic_arith_plus_syntax']:5.1f}%)",
            flush=True,
        )


if __name__ == "__main__":
    main()
