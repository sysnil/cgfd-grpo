import argparse
import concurrent.futures
import json
import re
import socket
import time
from pathlib import Path

import httpx
import numpy as np
from scipy.stats import binomtest, fisher_exact

MATH_STRAT_SYS = (
    "You are an expert mathematics competition grader evaluating solution diversity. "
    "Given a math problem and N correct solutions indexed 0..N-1, group the indices into equivalence classes "
    "by their HIGH-LEVEL MATHEMATICAL STRATEGY (e.g., algebraic manipulation vs. geometric interpretation vs. "
    "casework/combinatorial counting vs. trigonometric substitution vs. generating functions vs. coordinate bash vs. induction). "
    "Ignore purely superficial differences such as variable renaming, wording style, formatting, or minor arithmetic steps. "
    "Every index 0..N-1 must appear exactly once. "
    'Respond ONLY with valid JSON of the form {"strategies": [[0, 1, 3], [2, 4]], "num_distinct": 2}.'
)

FAMILIES = {
    "Qwen3.5-4B": [
        "r1_base_qwen35_4b",
        "r1_standard_qwen35_4b",
        "r4_cliphigh_qwen35_4b",
        "r14_dra_official_qwen35_4b",
        "r2_ent005_qwen35_4b",
        "r1_ours_qwen35_4b",
    ],
    "Phi-4-mini": [
        "r2_base_phi4_mini",
        "r2_standard_phi4_mini",
        "r2_ours_phi4_mini",
    ],
    "Qwen3.5-9B": [
        "r3_base_qwen35_9b",
        "r3_standard_qwen35_9b",
        "r3_ours_qwen35_9b",
    ],
}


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


def parse_partition_json(text: str, n: int) -> list[list[int]] | None:
    if not text:
        return None
    candidates = re.findall(r"\{[^{}]*\}", text, flags=re.S)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        candidates.append(m.group(0))
    for cand in reversed(candidates):
        try:
            obj = json.loads(cand)
            groups = obj.get("strategies") or obj.get("partitions") or obj.get("groups")
            if not isinstance(groups, list):
                continue
            seen, clean = [], []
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


def call_llm(client: httpx.Client, base_url: str, headers: dict, model: str, pid: str, lvl: int, prob: str, pos_gens: list[str], max_retries: int = 5):
    n = len(pos_gens)
    parts = [f"Math Problem (Level {lvl}):\n{prob[:800]}\n"]
    for j, g in enumerate(pos_gens):
        parts.append(f"Correct Solution {j}:\n{g[:1100]}\n")
    parts.append(f'Group indices 0..{n-1} by distinct high-level mathematical strategy. Return ONLY JSON {{"strategies": [...], "num_distinct": K}}:')
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": MATH_STRAT_SYS},
            {"role": "user", "content": "\n".join(parts)},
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
                    groups = parse_partition_json(msg.get(field) or "", n)
                    if groups is not None:
                        return groups
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(20.0, 1.5 * (2 ** attempt)))
                continue
        except Exception:
            time.sleep(min(15.0, 1.5 * (2 ** attempt)))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env_file", type=str, default=".env")
    ap.add_argument("--host_override", type=str, default="")
    ap.add_argument("--model", type=str, default="glm-5.4")
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()

    patch_dns(args.host_override)
    env = load_env_file(args.env_file)
    base_url = env["JUDGE_BASE_URL"].rstrip("/")
    headers = {"Authorization": f"Bearer {env['JUDGE_API_KEY']}", "Content-Type": "application/json"}

    root = Path("results/runs")
    au = root / "anticirc_audit"
    au.mkdir(parents=True, exist_ok=True)

    # Load all 262 L4/L5 problems from MATH-500
    math_meta = {}
    hard_ids = []
    for line in open("data/math500_test.jsonl", encoding="utf-8"):
        r = json.loads(line)
        math_meta[r["id"]] = r
        if int(r.get("level", 0)) >= 4:
            hard_ids.append(r["id"])
    hard_set = set(hard_ids)
    print(f"[matched262] Total L4/L5 problems in MATH-500: {len(hard_set)}", flush=True)

    # Load positive solutions per arm across all 262 L4/L5 problems
    arm_pos = {}
    for fam, arms in FAMILIES.items():
        for a in arms:
            if a in arm_pos:
                continue
            rows = [json.loads(l) for l in open(root / a / "math500_full_generations.jsonl", encoding="utf-8")]
            pos_map = {}
            for r in rows:
                if r["id"] not in hard_set:
                    continue
                pos = [g for g, ok in zip(r["gens"], r["corrects"]) if ok]
                if len(pos) >= 2:
                    pos_map[r["id"]] = (int(r.get("level", 4)), pos)
            arm_pos[a] = pos_map

    # Determine exact target problem sets per arm:
    # Union of (ALL-arms intersection in family) AND (Std & Ours intersection in family)
    arm_targets = {}
    fam_sets = {}
    for fam, arms in FAMILIES.items():
        std_a, ours_a = arms[1], arms[-1]
        inter_all = sorted(set.intersection(*[set(arm_pos[a].keys()) for a in arms]))
        inter_so = sorted(set(arm_pos[std_a].keys()) & set(arm_pos[ours_a].keys()))
        fam_sets[fam] = {"inter_all": inter_all, "inter_so": inter_so}
        print(f"[matched262] {fam:12s} | ALL-arms matched n={len(inter_all):3d} | Std&Ours matched n={len(inter_so):3d}", flush=True)
        for a in arms:
            need = set(inter_all)
            if a in (std_a, ours_a):
                need |= set(inter_so)
            arm_targets[a] = sorted(need)

    # Load existing caches (reuse every already-evaluated problem!)
    arm_cache = {}
    for a in arm_targets:
        c = {}
        for fname in (f"math_strat_{args.model}_{a}.json", f"math_strat262_{args.model}_{a}.json"):
            fp = au / fname
            if fp.exists():
                obj = json.loads(fp.read_text())
                for rec in obj.get("records", []):
                    if rec.get("num_distinct") is not None:
                        c[rec["id"]] = rec
        arm_cache[a] = c

    # Execute only missing API calls
    limits = httpx.Limits(max_connections=args.workers + 4, max_keepalive_connections=args.workers)
    with httpx.Client(verify=False, limits=limits) as client:
        for fam, arms in FAMILIES.items():
            for a in arms:
                t0 = time.time()
                need_ids = [pid for pid in arm_targets[a] if pid not in arm_cache[a]]
                print(f"[matched262] {a:28s} | total_need={len(arm_targets[a]):3d}, cached={len(arm_targets[a])-len(need_ids):3d}, calling={len(need_ids):3d}...", flush=True)
                if need_ids:
                    def _task(pid):
                        lvl, pos = arm_pos[a][pid]
                        groups = call_llm(client, base_url, headers, args.model, pid, lvl, math_meta[pid]["problem"], pos)
                        return {"id": pid, "level": lvl, "n_correct": len(pos), "groups": groups, "num_distinct": len(groups) if groups else None}

                    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                        for rec in ex.map(_task, need_ids):
                            if rec["num_distinct"] is not None:
                                arm_cache[a][rec["id"]] = rec

                # Persist full 262-scope cache for this arm
                out_f = au / f"math_strat262_{args.model}_{a}.json"
                recs_list = [arm_cache[a][pid] for pid in sorted(arm_cache[a])]
                out_f.write_text(json.dumps({"run": a, "n_valid": len(recs_list), "records": recs_list}, indent=2))
                print(f"  -> saved {len(recs_list)} valid records ({time.time()-t0:.1f}s)", flush=True)

    # Compute exact matched-intersection reports + paired McNemar & Fisher tests
    report = {}
    for fam, arms in FAMILIES.items():
        std_a, ours_a = arms[1], arms[-1]
        print(f"\n==================== {fam} (FULL 262 L4/L5 MATCHED AUDIT) ====================", flush=True)
        fam_rep = {}
        for mode_key, target_arms in [("all_arms", arms), ("std_vs_ours", [std_a, ours_a])]:
            valid_common = sorted(set.intersection(*[set(arm_cache[a].keys()) for a in target_arms]))
            print(f"\n--- {mode_key} exact matched intersection (n={len(valid_common)}) ---", flush=True)
            rows_out = {}
            for a in target_arms:
                xs = [arm_cache[a][pid] for pid in valid_common]
                mc = sum(1 for x in xs if x["num_distinct"] >= 2)
                md = float(np.mean([x["num_distinct"] for x in xs]))
                mn = float(np.mean([x["n_correct"] for x in xs]))
                pct = mc / len(xs) * 100.0 if xs else 0.0
                rows_out[a] = {"n": len(xs), "mean_n_correct": mn, "mean_distinct": md, "multi_cnt": mc, "multi_pct": pct}
                print(f"  {a:28s} | n={len(xs):3d} | mean|S+|={mn:.2f} | dist={md:.3f} | >=2={mc:3d}/{len(xs):3d} ({pct:5.1f}%)", flush=True)

            # Paired McNemar (Ours vs Std) on valid_common
            b_o1_s0 = sum(1 for pid in valid_common if arm_cache[ours_a][pid]["num_distinct"] >= 2 and arm_cache[std_a][pid]["num_distinct"] < 2)
            b_o0_s1 = sum(1 for pid in valid_common if arm_cache[ours_a][pid]["num_distinct"] < 2 and arm_cache[std_a][pid]["num_distinct"] >= 2)
            mcnemar_p = float(binomtest(b_o1_s0, b_o1_s0 + b_o0_s1, 0.5).pvalue) if (b_o1_s0 + b_o0_s1) > 0 else 1.0
            mc_o = rows_out[ours_a]["multi_cnt"]
            mc_s = rows_out[std_a]["multi_cnt"]
            _, fisher_p = fisher_exact([[mc_o, len(valid_common) - mc_o], [mc_s, len(valid_common) - mc_s]])
            print(f"  Paired Ours vs Std: (+1/-0)={b_o1_s0}, (-0/+1)={b_o0_s1} | McNemar p={mcnemar_p:.4f} | Fisher p={fisher_p:.4f}", flush=True)
            fam_rep[mode_key] = {
                "n_matched": len(valid_common),
                "arms": rows_out,
                "ours_vs_std_paired": {"ours_only": b_o1_s0, "std_only": b_o0_s1, "mcnemar_p": mcnemar_p, "fisher_p": float(fisher_p)},
            }
        report[fam] = fam_rep

    (au / f"math_strat262_matched_report_{args.model}.json").write_text(json.dumps(report, indent=2))
    print("\n[matched262] ALL DONE.", flush=True)


if __name__ == "__main__":
    main()
