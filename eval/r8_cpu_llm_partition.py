import argparse
import concurrent.futures
import itertools
import json
import os
import re
import socket
import time
from pathlib import Path

import httpx
import numpy as np


CORE_RUNS = [
    # Qwen3.5-4B main + ablations + controls
    "r1_base_qwen35_4b",
    "r1_standard_qwen35_4b",
    "r4_cliphigh_qwen35_4b",
    "r14_dra_official_qwen35_4b",
    "r2_ent005_qwen35_4b",
    "r2_ablate_no_div_qwen35_4b",
    "r2_ablate_no_fork_qwen35_4b",
    "r1_ours_qwen35_4b",
    "r4_temp12_std_qwen35_4b",
    # Phi-4-mini (5 arms)
    "r2_base_phi4_mini",
    "r2_standard_phi4_mini",
    "r14_dra_official_phi4_mini",
    "r2_ent005_phi4_mini",
    "r2_ours_phi4_mini",
    # Qwen3.5-9B (5 arms)
    "r3_base_qwen35_9b",
    "r3_standard_qwen35_9b",
    "r14_dra_official_qwen35_9b",
    "r3_ent005_qwen35_9b",
    "r3_ours_qwen35_9b",
    # Tier 2 MPNet-train (if completed)
    "r8_ours_mpnet_qwen35_4b",
]

MATH_AUDIT_RUNS = [
    "r1_base_qwen35_4b",
    "r1_standard_qwen35_4b",
    "r4_cliphigh_qwen35_4b",
    "r14_dra_official_qwen35_4b",
    "r2_ent005_qwen35_4b",
    "r2_ablate_no_div_qwen35_4b",
    "r1_ours_qwen35_4b",
    "r2_base_phi4_mini",
    "r2_standard_phi4_mini",
    "r2_ours_phi4_mini",
    "r3_base_qwen35_9b",
    "r3_standard_qwen35_9b",
    "r3_ours_qwen35_9b",
    "r8_ours_mpnet_qwen35_4b",
]

NB_PART_SYS = (
    "You are an impartial semantic-equivalence evaluator for open-ended AI generations (NoveltyBench protocol). "
    "Given a user prompt and 4 candidate responses indexed 0, 1, 2, 3, partition the indices {0, 1, 2, 3} into "
    "equivalence classes such that two responses are placed in the SAME group if and only if they express "
    "substantially the same core idea, answer, concept, plot, or solution (ignoring superficial wording differences), "
    "and in DIFFERENT groups if they offer genuinely distinct ideas or answers. "
    "Every index 0, 1, 2, 3 must appear exactly once. "
    'Respond ONLY with valid JSON of the form {"partitions": [[0, 2], [1], [3]]}.'
)

MATH_STRAT_SYS = (
    "You are an expert mathematics competition grader evaluating solution diversity. "
    "Given a math problem and N correct solutions indexed 0..N-1, group the indices into equivalence classes "
    "by their HIGH-LEVEL MATHEMATICAL STRATEGY (e.g., algebraic manipulation vs. geometric interpretation vs. "
    "casework/combinatorial counting vs. trigonometric substitution vs. generating functions vs. coordinate bash vs. induction). "
    "Ignore purely superficial differences such as variable renaming, wording style, formatting, or minor arithmetic steps. "
    "Every index 0..N-1 must appear exactly once. "
    'Respond ONLY with valid JSON of the form {"strategies": [[0, 1, 3], [2, 4]], "num_distinct": 2}.'
)

PERMS = list(itertools.permutations(range(4)))
P_WEIGHTS = np.array([0.8 ** i for i in range(4)], dtype=np.float64)
P_NORM = P_WEIGHTS.sum()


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


def parse_partition_json(text: str, n: int, key: str) -> list[list[int]] | None:
    if not text:
        return None
    # Try direct JSON extraction
    candidates = re.findall(r"\{[^{}]*\}", text, flags=re.S)
    # Also try greedy outermost braces
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        candidates.append(m.group(0))
    for cand in reversed(candidates):
        try:
            obj = json.loads(cand)
            groups = obj.get(key) or obj.get("partitions") or obj.get("strategies") or obj.get("groups")
            if not isinstance(groups, list):
                continue
            seen = []
            clean = []
            for g in groups:
                if isinstance(g, list):
                    cg = [int(x) for x in g if isinstance(x, (int, float)) or (isinstance(x, str) and x.isdigit())]
                    if cg:
                        clean.append(cg)
                        seen.extend(cg)
            if sorted(seen) == list(range(n)):
                return clean
        except Exception:
            continue
    return None


def call_llm_partition(client: httpx.Client, base_url: str, headers: dict, model: str, sys_prompt: str, user_msg: str, n: int, key: str, max_retries: int = 5):
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.0,
        "max_tokens": 1024,
    }
    for attempt in range(max_retries):
        try:
            r = client.post(f"{base_url}/chat/completions", headers=headers, json=payload, timeout=75.0)
            if r.status_code == 200:
                msg = r.json()["choices"][0]["message"]
                for field in ("content", "reasoning_content"):
                    groups = parse_partition_json(msg.get(field) or "", n, key)
                    if groups is not None:
                        return groups
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(20.0, 1.5 * (2 ** attempt)))
                continue
        except Exception:
            time.sleep(min(15.0, 1.5 * (2 ** attempt)))
    return None


def groups_to_labels(groups: list[list[int]], n: int) -> list[int]:
    labels = [-1] * n
    for cid, g in enumerate(groups):
        for idx in g:
            labels[idx] = cid
    return labels


def compute_prompt_utility(labels: list[int], scores: list[float | None]):
    valid_idx = [i for i, s in enumerate(scores) if s is not None]
    if not valid_idx:
        return None
    mean_v = float(np.mean([scores[i] for i in valid_idx]))
    sc = [mean_v if s is None else float(s) for s in scores]
    best_per_c = {}
    for lab, q in zip(labels, sc):
        if lab not in best_per_c or q > best_per_c[lab]:
            best_per_c[lab] = q
    n_distinct = len(best_per_c)
    dedup_mean = sum(best_per_c.values()) / 4.0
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
    return n_distinct, dedup_mean, float(np.mean(nb_vals))


def run_nb_llm_partition(root: Path, out_dir: Path, base_url: str, headers: dict, model: str, workers: int, runs_filter: list[str]):
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f"nb_llm_partition_{model}.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    limits = httpx.Limits(max_connections=workers + 4, max_keepalive_connections=workers)
    with httpx.Client(verify=False, limits=limits) as client:
        for run_name in runs_filter:
            d = root / run_name
            if not (d / "cross_generations.jsonl").exists():
                continue
            cache_f = out_dir / f"nb_part_{model}_{run_name}.json"
            if cache_f.exists():
                cached = json.loads(cache_f.read_text())
                if cached.get("n_valid", 0) >= 45 and run_name in summary:
                    print(f"[nb-llm-part] SKIP cached {run_name}: D@4={summary[run_name]['distinct_at_4']:.3f}", flush=True)
                    continue

            t0 = time.time()
            rows = [json.loads(l) for l in open(d / "cross_generations.jsonl", encoding="utf-8")][:50]

            def _task(idx_row):
                idx, r = idx_row
                gens = r["gens"][:4]
                parts = [f"Prompt:\n{r['prompt']}\n"]
                for j, g in enumerate(gens):
                    parts.append(f"Response {j}:\n{(g or 'empty')[:1000]}\n")
                parts.append('Return ONLY JSON {"partitions": [...]} grouping indices 0,1,2,3:')
                groups = call_llm_partition(client, base_url, headers, model, NB_PART_SYS, "\n".join(parts), 4, "partitions")
                return idx, groups

            results = [None] * len(rows)
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                for idx, groups in ex.map(_task, enumerate(rows)):
                    results[idx] = groups

            valid_cnt = sum(1 for g in results if g is not None)
            if valid_cnt < 40:
                print(f"[nb-llm-part] WARN low valid {run_name}: {valid_cnt}/50", flush=True)
                continue

            labels_list = [groups_to_labels(g, 4) if g is not None else [0, 1, 2, 3] for g in results]
            distincts = [len(g) for g in results if g is not None]
            entry = {
                "run": run_name,
                "model": model,
                "n_valid": valid_cnt,
                "distinct_at_4": float(np.mean(distincts)),
                "judges": {},
            }
            for jkey, jfile in [("glm54", "quality_judge_glm-5.4.json"), ("kimi31", "quality_judge_kimi-k3.1-pro.json")]:
                jf = d / jfile
                if not jf.exists():
                    continue
                jd = json.loads(jf.read_text())
                if "scores" not in jd:
                    continue
                raw_scores = jd["scores"]
                ds, dms, nbs = [], [], []
                for i in range(len(rows)):
                    if results[i] is None:
                        continue
                    out = compute_prompt_utility(labels_list[i], raw_scores[i * 4 : (i + 1) * 4])
                    if out is not None:
                        ds.append(out[0]); dms.append(out[1]); nbs.append(out[2])
                entry["judges"][jkey] = {
                    "distinct_at_4": float(np.mean(ds)),
                    "dedup_util_at_4": float(np.mean(dms)),
                    "nb_util_p08_at_4": float(np.mean(nbs)),
                }

            cache_f.write_text(json.dumps({"run": run_name, "n_valid": valid_cnt, "partitions": results}, indent=2))
            summary[run_name] = entry
            summary_path.write_text(json.dumps(summary, indent=2))
            g_u = entry["judges"].get("glm54", {}).get("nb_util_p08_at_4", float("nan"))
            k_u = entry["judges"].get("kimi31", {}).get("nb_util_p08_at_4", float("nan"))
            print(
                f"[nb-llm-part] {run_name:32s} | D@4={entry['distinct_at_4']:.3f} | "
                f"Util_glm={g_u:.3f} Util_kimi={k_u:.3f} | valid={valid_cnt}/50 ({time.time()-t0:.1f}s)",
                flush=True,
            )


def run_math_strategy_audit(root: Path, out_dir: Path, base_url: str, headers: dict, model: str, workers: int, runs_filter: list[str], max_probs: int = 80):
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f"math_llm_strategy_{model}.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    # Load problem texts from math500_test.jsonl
    math_meta = {}
    for line in open("data/math500_test.jsonl", encoding="utf-8"):
        r = json.loads(line)
        math_meta[r["id"]] = r

    # Choose a fixed deterministic set of L4/L5 problems (first 80 L4/L5 problems in math500_test.jsonl)
    hard_ids = [r["id"] for r in math_meta.values() if int(r.get("level", 0)) >= 4][:max_probs]
    hard_set = set(hard_ids)
    print(f"[math-strat] Auditing {len(hard_set)} fixed L4/L5 MATH-500 problems across {len(runs_filter)} runs...", flush=True)

    limits = httpx.Limits(max_connections=workers + 4, max_keepalive_connections=workers)
    with httpx.Client(verify=False, limits=limits) as client:
        for run_name in runs_filter:
            d = root / run_name
            mpath = d / "math500_full_generations.jsonl"
            if not mpath.exists():
                continue
            cache_f = out_dir / f"math_strat_{model}_{run_name}.json"
            if cache_f.exists() and run_name in summary:
                print(f"[math-strat] SKIP cached {run_name}: distinct={summary[run_name]['mean_distinct_strategies']:.3f}", flush=True)
                continue

            t0 = time.time()
            rows = [json.loads(l) for l in open(mpath, encoding="utf-8")]
            target_items = []
            for r in rows:
                if r["id"] not in hard_set:
                    continue
                pos_gens = [g for g, ok in zip(r["gens"], r["corrects"]) if ok]
                if len(pos_gens) >= 2:
                    target_items.append((r["id"], int(r.get("level", 4)), math_meta[r["id"]].get("problem", ""), pos_gens))

            def _task(item):
                pid, lvl, prob, pos_gens = item
                n = len(pos_gens)
                parts = [f"Math Problem (Level {lvl}):\n{prob[:800]}\n"]
                for j, g in enumerate(pos_gens):
                    parts.append(f"Correct Solution {j}:\n{g[:1100]}\n")
                parts.append(f'Group indices 0..{n-1} by distinct high-level mathematical strategy. Return ONLY JSON {{"strategies": [...], "num_distinct": K}}:')
                groups = call_llm_partition(client, base_url, headers, model, MATH_STRAT_SYS, "\n".join(parts), n, "strategies")
                return pid, lvl, n, groups

            records = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                for pid, lvl, n, groups in ex.map(_task, target_items):
                    records.append({"id": pid, "level": lvl, "n_correct": n, "groups": groups, "num_distinct": len(groups) if groups else None})

            valid = [r for r in records if r["num_distinct"] is not None]
            if not valid:
                continue
            mean_dist = float(np.mean([r["num_distinct"] for r in valid]))
            mean_ratio = float(np.mean([r["num_distinct"] / r["n_correct"] for r in valid]))
            pct_multi = float(np.mean([1.0 if r["num_distinct"] >= 2 else 0.0 for r in valid]))
            entry = {
                "run": run_name,
                "model": model,
                "n_hard_with_ge2_correct": len(target_items),
                "n_valid": len(valid),
                "mean_n_correct": float(np.mean([r["n_correct"] for r in valid])),
                "mean_distinct_strategies": mean_dist,
                "mean_strategy_ratio": mean_ratio,
                "pct_multi_strategy": pct_multi,
            }
            cache_f.write_text(json.dumps({"summary": entry, "records": records}, indent=2))
            summary[run_name] = entry
            summary_path.write_text(json.dumps(summary, indent=2))
            print(
                f"[math-strat] {run_name:32s} | n={len(valid):2d}/{len(target_items):2d} | "
                f"distinct={mean_dist:.3f} (ratio={mean_ratio:.3f}, >=2strat={pct_multi*100:4.1f}%) ({time.time()-t0:.1f}s)",
                flush=True,
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env_file", type=str, default=".env")
    ap.add_argument("--host_override", type=str, default="")
    ap.add_argument("--model", type=str, default="glm-5.4")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--runs", type=str, default="")
    args = ap.parse_args()

    patch_dns(args.host_override)
    env = load_env_file(args.env_file)
    base_url = env["JUDGE_BASE_URL"].rstrip("/")
    headers = {"Authorization": f"Bearer {env['JUDGE_API_KEY']}", "Content-Type": "application/json"}

    root = Path("results/runs")
    out_dir = root / "anticirc_audit"

    nb_runs = [r.strip() for r in args.runs.split(",") if r.strip()] if args.runs else CORE_RUNS
    math_runs = [r.strip() for r in args.runs.split(",") if r.strip()] if args.runs else MATH_AUDIT_RUNS

    run_nb_llm_partition(root, out_dir, base_url, headers, args.model, args.workers, nb_runs)
    run_math_strategy_audit(root, out_dir, base_url, headers, args.model, args.workers, math_runs)
    print("[llm-audit] ALL DONE.", flush=True)


if __name__ == "__main__":
    main()
