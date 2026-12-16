import argparse
import itertools
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, "src")
from math_utils import extract_strategy_skeleton

PERMS = list(itertools.permutations(range(4)))
P_WEIGHTS = np.array([0.8 ** i for i in range(4)], dtype=np.float64)
P_NORM = P_WEIGHTS.sum()
SMOOTH = SmoothingFunction().method1

EMBED_MODELS = {
    "bge_small": ("BAAI/bge-small-en-v1.5", ""),
    "mpnet_base": ("sentence-transformers/all-mpnet-base-v2", ""),
    "e5_large": ("intfloat/e5-large-v2", "passage: "),
    "qwen3_emb": ("Qwen/Qwen3-Embedding-0.6B", ""),
}

TAUS = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40]


def discover_runs(root: Path, runs_arg: str) -> list[Path]:
    if runs_arg:
        out = []
        for r in runs_arg.split(","):
            r = r.strip()
            if r and (root / r).exists():
                out.append(root / r)
        return out
    cands = sorted(root.glob("r*_*")) + sorted(root.glob("r*_*/eval_step*"))
    return [d for d in cands if (d / "cross_generations.jsonl").exists() or (d / "math500_full_generations.jsonl").exists()]


def mean_cos_dist(embs: np.ndarray) -> float:
    n = len(embs)
    if n <= 1:
        return 0.0
    sim = np.clip(embs @ embs.T, -1.0, 1.0)
    dist = np.clip(1.0 - sim, 0.0, 2.0)
    return float(dist[np.triu_indices(n, k=1)].mean())


def cluster_labels_from_embs(embs: np.ndarray, tau: float) -> list[int]:
    n = len(embs)
    if n <= 1:
        return [0] * n
    sim = np.clip(embs @ embs.T, -1.0, 1.0)
    dist = np.clip(1.0 - sim, 0.0, 2.0)
    cl = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="average", distance_threshold=tau)
    return cl.fit_predict(dist).tolist()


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


def evaluate_utility_for_labels(run_dir: Path, prompt_labels_50: list[list[int]]) -> dict:
    out = {}
    for jkey, jfile in [("glm54", "quality_judge_glm-5.4.json"), ("kimi31", "quality_judge_kimi-k3.1-pro.json")]:
        jf = run_dir / jfile
        if not jf.exists():
            continue
        jd = json.loads(jf.read_text())
        if "scores" not in jd:
            continue
        raw_scores = jd["scores"]
        n_p = min(len(prompt_labels_50), len(raw_scores) // 4)
        ds, dms, nbs = [], [], []
        for i in range(n_p):
            res = compute_prompt_utility(prompt_labels_50[i], raw_scores[i * 4 : (i + 1) * 4])
            if res is not None:
                ds.append(res[0]); dms.append(res[1]); nbs.append(res[2])
        if ds:
            out[jkey] = {
                "distinct_at_4": float(np.mean(ds)),
                "dedup_util_at_4": float(np.mean(dms)),
                "nb_util_p08_at_4": float(np.mean(nbs)),
            }
    return out


# ==============================================================================
# PART A: 100% EMBEDDING-FREE LEXICAL / SURFACE DIVERSITY (MATH S+ & NOVELTYBENCH)
# ==============================================================================
def tokenize_words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9_]+", (text or "").lower())


def lexical_group_metrics(texts: list[str]) -> dict:
    n = len(texts)
    if n <= 1:
        return {"distinct_2": 0.0, "distinct_3": 0.0, "one_minus_self_bleu4": 0.0, "jaccard_dist": 0.0, "tfidf_cos_dist": 0.0}
    toks = [tokenize_words(t[:1500]) for t in texts]
    # Distinct-2 and Distinct-3 pooled across responses for the prompt
    ng2, ng3 = [], []
    for tk in toks:
        if len(tk) >= 2:
            ng2.extend(zip(tk, tk[1:]))
        if len(tk) >= 3:
            ng3.extend(zip(tk, tk[1:], tk[2:]))
    d2 = len(set(ng2)) / max(1, len(ng2))
    d3 = len(set(ng3)) / max(1, len(ng3))

    # 1 - Self-BLEU-4 (cap tokens at 250 for speed & consistency)
    sbleus = []
    short_toks = [tk[:250] for tk in toks]
    for i in range(n):
        hyp = short_toks[i]
        refs = [short_toks[j] for j in range(n) if j != i and short_toks[j]]
        if hyp and refs:
            sbleus.append(sentence_bleu(refs, hyp, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=SMOOTH))
        else:
            sbleus.append(0.0)
    one_minus_sb = 1.0 - float(np.mean(sbleus))

    # Pairwise Token-Jaccard Distance
    sets = [set(tk) for tk in toks]
    jaccs = []
    for i in range(n):
        for j in range(i + 1, n):
            u = len(sets[i] | sets[j])
            jaccs.append(1.0 - (len(sets[i] & sets[j]) / u) if u > 0 else 0.0)
    jacc_d = float(np.mean(jaccs))

    # Pairwise TF-IDF Cosine Distance (word 1-2 grams)
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=4000)
        X = vec.fit_transform([t[:1500] if t and t.strip() else "empty" for t in texts])
        sim = (X @ X.T).toarray()
        dist = np.clip(1.0 - sim, 0.0, 2.0)
        tfidf_d = float(dist[np.triu_indices(n, k=1)].mean())
    except Exception:
        tfidf_d = 0.0

    return {
        "distinct_2": float(d2),
        "distinct_3": float(d3),
        "one_minus_self_bleu4": float(one_minus_sb),
        "jaccard_dist": float(jacc_d),
        "tfidf_cos_dist": float(tfidf_d),
    }


def run_lexical_audit(root: Path, out_dir: Path, runs: list[Path]):
    out_path = out_dir / "lexical_metrics.json"
    data = json.loads(out_path.read_text()) if out_path.exists() else {}
    print(f"\n[A: Lexical] Auditing {len(runs)} runs (zero neural encoder)...", flush=True)
    for d in runs:
        rel = str(d.relative_to(root))
        if rel in data and "cross" in data[rel] and ("math_splus" in data[rel] or not (d / "math500_full_generations.jsonl").exists()):
            continue
        t0 = time.time()
        entry = data.get(rel, {})
        if (d / "cross_generations.jsonl").exists():
            rows = [json.loads(l) for l in open(d / "cross_generations.jsonl", encoding="utf-8")]
            ms = [lexical_group_metrics(r["gens"]) for r in rows]
            entry["cross"] = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
        if (d / "math500_full_generations.jsonl").exists():
            rows = [json.loads(l) for l in open(d / "math500_full_generations.jsonl", encoding="utf-8")]
            ms_raw, ms_skel = [], []
            for r in rows:
                pos = [g for g, ok in zip(r["gens"], r["corrects"]) if ok]
                if len(pos) >= 2:
                    ms_raw.append(lexical_group_metrics(pos))
                    ms_skel.append(lexical_group_metrics([extract_strategy_skeleton(g) for g in pos]))
            if ms_raw:
                entry["math_splus"] = {k: float(np.mean([m[k] for m in ms_raw])) for k in ms_raw[0]}
                entry["math_splus_n"] = len(ms_raw)
                entry["math_skel_splus"] = {k: float(np.mean([m[k] for m in ms_skel])) for k in ms_skel[0]}
        data[rel] = entry
        out_path.write_text(json.dumps(data, indent=2))
        c_sb = entry.get("cross", {}).get("one_minus_self_bleu4", 0.0)
        c_tf = entry.get("cross", {}).get("tfidf_cos_dist", 0.0)
        m_tf = entry.get("math_splus", {}).get("tfidf_cos_dist", 0.0)
        print(f"  [Lex] {rel:40s} | NB 1-SB4={c_sb:.4f} TFIDF={c_tf:.4f} | MATH_S+ TFIDF={m_tf:.4f} ({time.time()-t0:.1f}s)", flush=True)


# ==============================================================================
# PART B: DISJOINT CROSS-ARCHITECTURE EMBEDDING ENCODERS
# ==============================================================================
def load_st_with_retry(model_name: str, device: str, max_retries: int = 6):
    for attempt in range(max_retries):
        try:
            kwargs = {}
            if "Qwen3-Embedding" in model_name:
                kwargs["model_kwargs"] = {"torch_dtype": torch.bfloat16}
            enc = SentenceTransformer(model_name, device=device, **kwargs)
            enc.eval()
            return enc
        except Exception as e:
            wait = min(90, 15 * (attempt + 1))
            print(f"  [retry {attempt+1}/{max_retries}] Failed loading {model_name}: {e} -> sleeping {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Could not load {model_name}")


def run_embedding_encoder_audit(root: Path, out_dir: Path, runs: list[Path], enc_key: str, model_name: str, prefix: str, device: str):
    out_path = out_dir / f"encoder_{enc_key}.json"
    data = json.loads(out_path.read_text()) if out_path.exists() else {}
    todo = [
        d for d in runs
        if str(d.relative_to(root)) not in data
        or (not data[str(d.relative_to(root))].get("math") and (d / "math500_full_generations.jsonl").exists())
    ]
    if not todo:
        print(f"\n[B: {enc_key}] All {len(runs)} runs already cached, skipping.", flush=True)
        return

    print(f"\n[B: {enc_key}] Loading {model_name} on {device} for {len(todo)} runs...", flush=True)
    enc = load_st_with_retry(model_name, device)
    bs = 32 if "Qwen3-Embedding" in model_name or "large" in model_name else 128

    for d in todo:
        rel = str(d.relative_to(root))
        t0 = time.time()
        entry = {"model": model_name, "run": rel}

        # 1. NoveltyBench (100 prompts x 8)
        if (d / "cross_generations.jsonl").exists():
            rows = [json.loads(l) for l in open(d / "cross_generations.jsonl", encoding="utf-8")]
            k_per = [len(r["gens"]) for r in rows]
            flat = [prefix + (g[:1200] if g and g.strip() else "empty") for r in rows for g in r["gens"]]
            with torch.inference_mode():
                embs = enc.encode(flat, batch_size=bs, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
            semds = []
            cl_by_tau = {t: [] for t in TAUS}
            labels50_by_tau = {t: [] for t in TAUS}
            ptr = 0
            for idx, k in enumerate(k_per):
                e = embs[ptr : ptr + k]
                ptr += k
                semds.append(mean_cos_dist(e))
                for tau in TAUS:
                    labs_all = cluster_labels_from_embs(e, tau)
                    cl_by_tau[tau].append(len(set(labs_all)))
                    if idx < 50:
                        labels50_by_tau[tau].append(cluster_labels_from_embs(e[:4], tau))

            util_by_tau = {}
            for tau in TAUS:
                util_by_tau[f"{tau:.2f}"] = evaluate_utility_for_labels(d, labels50_by_tau[tau])

            entry["cross"] = {
                "sem_cos_dist": float(np.mean(semds)),
                "cl_by_tau": {f"{tau:.2f}": float(np.mean(cl_by_tau[tau])) for tau in TAUS},
                "utility_by_tau": util_by_tau,
            }

        # 2. Full MATH-500 (500 problems, S+ skeleton MDiv & raw S+ RawDiv)
        if (d / "math500_full_generations.jsonl").exists():
            rows = [json.loads(l) for l in open(d / "math500_full_generations.jsonl", encoding="utf-8")]
            skel_texts, raw_texts, slices = [], [], []
            for r in rows:
                pos = [g for g, ok in zip(r["gens"], r["corrects"]) if ok]
                if len(pos) >= 2:
                    s0 = len(skel_texts)
                    for g in pos:
                        sk = extract_strategy_skeleton(g)
                        skel_texts.append(prefix + (sk if sk.strip() else "empty"))
                        raw_texts.append(prefix + (g[:1200] if g and g.strip() else "empty"))
                    slices.append((s0, len(skel_texts), int(r.get("level", 0))))
            if skel_texts:
                with torch.inference_mode():
                    s_embs = enc.encode(skel_texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
                    r_embs = enc.encode(raw_texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
                mdivs, mdivs_l45, rdivs = [], [], []
                for s0, s1, lvl in slices:
                    md = mean_cos_dist(s_embs[s0:s1])
                    rd = mean_cos_dist(r_embs[s0:s1])
                    mdivs.append(md)
                    rdivs.append(rd)
                    if lvl >= 4:
                        mdivs_l45.append(md)
                entry["math"] = {
                    "mdiv": float(np.mean(mdivs)),
                    "mdiv_l45": float(np.mean(mdivs_l45)) if mdivs_l45 else 0.0,
                    "raw_div_splus": float(np.mean(rdivs)),
                    "n_ge2_correct": len(slices),
                }

        data[rel] = entry
        out_path.write_text(json.dumps(data, indent=2))
        md = entry.get("math", {}).get("mdiv", 0.0)
        sd = entry.get("cross", {}).get("sem_cos_dist", 0.0)
        c20 = entry.get("cross", {}).get("cl_by_tau", {}).get("0.20", 0.0)
        print(f"  [{enc_key:10s}] {rel:40s} | MDiv={md:.4f} | SemD={sd:.4f} Cl20={c20:.2f} ({time.time()-t0:.1f}s)", flush=True)

    del enc
    torch.cuda.empty_cache()


# ==============================================================================
# PART C: OFFICIAL NOVELTYBENCH v1.0 DEBERTA-V3-LARGE EQUIVALENCE PARTITIONER
# ==============================================================================
def load_deberta_with_retry(device: str, max_retries: int = 8):
    for attempt in range(max_retries):
        try:
            tok = AutoTokenizer.from_pretrained("microsoft/deberta-v3-large")
            mdl = AutoModelForSequenceClassification.from_pretrained(
                "yimingzhang/deberta-v3-large-generation-similarity"
            ).to(device).eval()
            return tok, mdl
        except Exception as e:
            wait = min(90, 20 * (attempt + 1))
            print(f"  [deberta retry {attempt+1}/{max_retries}] {e} -> sleeping {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError("Could not load DeBERTa NoveltyBench classifier")


def deberta_pairwise_probs(tok, mdl, device: str, pairs: list[tuple[str, str]], batch_size: int = 128) -> list[float]:
    if not pairs:
        return []
    # Exact NoveltyBench src/partition.py tokenization: [CLS] s1[:128] [SEP] s2[:128] [SEP]
    cls_id = tok.cls_token_id
    sep_id = tok.sep_token_id
    pad_id = tok.pad_token_id or 0
    # Cache single-string encodings for huge speedup
    uniq = {}
    for a, b in pairs:
        if a not in uniq:
            uniq[a] = tok.encode(a or "empty", truncation=True, max_length=128, add_special_tokens=False)
        if b not in uniq:
            uniq[b] = tok.encode(b or "empty", truncation=True, max_length=128, add_special_tokens=False)

    probs_out = []
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]
        seqs, tids = [], []
        max_len = 0
        for a, b in chunk:
            t1 = uniq[a]
            t2 = uniq[b]
            inp = [cls_id] + t1 + [sep_id] + t2 + [sep_id]
            tt = [0] * (len(t1) + 2) + [1] * (len(t2) + 1)
            seqs.append(inp)
            tids.append(tt)
            if len(inp) > max_len:
                max_len = len(inp)
        input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
        token_type_ids = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        attention_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        for i, (s, tt) in enumerate(zip(seqs, tids)):
            L = len(s)
            input_ids[i, :L] = torch.tensor(s, dtype=torch.long, device=device)
            token_type_ids[i, :L] = torch.tensor(tt, dtype=torch.long, device=device)
            attention_mask[i, :L] = 1
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = mdl(input_ids=input_ids, token_type_ids=token_type_ids, attention_mask=attention_mask).logits
            p1 = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist()
        probs_out.extend(p1)
    return probs_out


def partition_from_prob_matrix(gens: list[str], prob_mat: np.ndarray, thresh: float = 0.102) -> list[int]:
    # Exact NoveltyBench v1.0 sequential class-head partition
    heads = []
    labels = []
    for i, g in enumerate(gens):
        assigned = -1
        for cid, h_idx in enumerate(heads):
            if g == gens[h_idx] or prob_mat[h_idx, i] > thresh:
                assigned = cid
                break
        if assigned == -1:
            assigned = len(heads)
            heads.append(i)
        labels.append(assigned)
    return labels


def run_deberta_audit(root: Path, out_dir: Path, runs: list[Path], device: str):
    out_path = out_dir / "deberta_noveltybench.json"
    data = json.loads(out_path.read_text()) if out_path.exists() else {}
    todo = [d for d in runs if (d / "cross_generations.jsonl").exists() and str(d.relative_to(root)) not in data]
    if not todo:
        print(f"\n[C: DeBERTa-NB] All {len(runs)} runs already cached, skipping.", flush=True)
        return

    print(f"\n[C: DeBERTa-NB] Loading official NoveltyBench DeBERTa-v3-large on {device} for {len(todo)} runs...", flush=True)
    tok, mdl = load_deberta_with_retry(device)

    # Sanity calibration log
    cal_pairs = [
        ("A red leather handbag with gold clasps.", "A red leather handbag with gold clasps."),
        ("My random number is 7.", "I pick the number 7."),
        ("A red leather handbag with gold clasps.", "A waterproof nylon hiking backpack with solar panels."),
    ]
    cal_p = deberta_pairwise_probs(tok, mdl, device, cal_pairs, batch_size=8)
    print(f"  [DeBERTa calibration] identical={cal_p[0]:.3f} paraphrase={cal_p[1]:.3f} different={cal_p[2]:.3f} (official thresh=0.102)", flush=True)

    for d in todo:
        rel = str(d.relative_to(root))
        t0 = time.time()
        rows = [json.loads(l) for l in open(d / "cross_generations.jsonl", encoding="utf-8")]
        # Collect all upper-triangular pairs (i < j) across all 100 prompts
        pairs = []
        meta = []
        for p_idx, r in enumerate(rows):
            gens = r["gens"]
            k = len(gens)
            for i in range(k):
                for j in range(i + 1, k):
                    if gens[i] != gens[j]:
                        pairs.append((gens[i], gens[j]))
                        meta.append((p_idx, i, j))
        probs = deberta_pairwise_probs(tok, mdl, device, pairs, batch_size=128)

        # Build per-prompt probability matrices
        mats = [np.zeros((len(r["gens"]), len(r["gens"])), dtype=np.float32) for r in rows]
        for (p_idx, i, j), p in zip(meta, probs):
            mats[p_idx][i, j] = p
            mats[p_idx][j, i] = p

        # Compute official threshold=0.102 AND sensitivity thresholds (0.25, 0.50)
        res_by_th = {}
        for th in (0.102, 0.25, 0.50):
            d8_list = []
            labels50_k4 = []
            for p_idx, r in enumerate(rows):
                labs8 = partition_from_prob_matrix(r["gens"], mats[p_idx], thresh=th)
                d8_list.append(len(set(labs8)))
                if p_idx < 50:
                    labs4 = partition_from_prob_matrix(r["gens"][:4], mats[p_idx][:4, :4], thresh=th)
                    labels50_k4.append(labs4)
            res_by_th[f"{th:.3f}"] = {
                "distinct_at_8": float(np.mean(d8_list)),
                "distinct_at_4": float(np.mean([len(set(l)) for l in labels50_k4])),
                "utility": evaluate_utility_for_labels(d, labels50_k4),
            }

        # Mean pairwise dissimilarity (1 - p_equiv) over all K=8 pairs
        mean_dissim = float(np.mean([1.0 - mats[p][np.triu_indices(len(rows[p]["gens"]), k=1)].mean() for p in range(len(rows))]))
        data[rel] = {
            "run": rel,
            "mean_deberta_dissim": mean_dissim,
            "by_threshold": res_by_th,
        }
        out_path.write_text(json.dumps(data, indent=2))
        o = res_by_th["0.102"]
        ug = o["utility"].get("glm54", {}).get("nb_util_p08_at_4", float("nan"))
        uk = o["utility"].get("kimi31", {}).get("nb_util_p08_at_4", float("nan"))
        print(
            f"  [DeBERTa-NB] {rel:40s} | D@8={o['distinct_at_8']:.2f} D@4={o['distinct_at_4']:.2f} | "
            f"Util_glm={ug:.3f} Util_kimi={uk:.3f} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    del mdl
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=str, default="")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--skip_lexical", action="store_true")
    ap.add_argument("--skip_encoders", action="store_true")
    ap.add_argument("--skip_deberta", action="store_true")
    args = ap.parse_args()

    root = Path("results/runs")
    out_dir = root / "anticirc_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = discover_runs(root, args.runs)
    print(f"[anticirc] Found {len(runs)} target runs on device={args.device}", flush=True)

    if not args.skip_lexical:
        run_lexical_audit(root, out_dir, runs)

    if not args.skip_encoders:
        for enc_key, (model_name, prefix) in EMBED_MODELS.items():
            try:
                run_embedding_encoder_audit(root, out_dir, runs, enc_key, model_name, prefix, args.device)
            except Exception as e:
                print(f"[ERROR] Encoder {enc_key} ({model_name}) failed: {e}", flush=True)

    if not args.skip_deberta:
        try:
            run_deberta_audit(root, out_dir, runs, args.device)
        except Exception as e:
            print(f"[ERROR] DeBERTa-NB failed: {e}", flush=True)

    print("\n[anticirc] ALL REQUESTED AUDITS COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
