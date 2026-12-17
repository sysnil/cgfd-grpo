import json
import os
from pathlib import Path
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from math_utils import is_math_correct, extract_strategy_skeleton


class DiversityRewardManager:
    def __init__(
        self,
        arm: str,
        num_generations: int,
        div_lambda: float = 0.4,
        div_norm_scale: float = 0.25,
        embed_model_name: str = 'BAAI/bge-small-en-v1.5',
        log_path: str | None = None,
        device: str = 'cuda',
    ):
        self.arm = arm
        self.__name__ = f'diversity_reward_{arm}'
        self.num_generations = num_generations
        self.div_lambda = div_lambda
        self.div_norm_scale = div_norm_scale
        self.log_path = Path(log_path) if log_path else None
        self.step = 0

        self.encoder = SentenceTransformer(embed_model_name, device=device)
        self.encoder.eval()

    @staticmethod
    def _to_text(comp) -> str:
        if isinstance(comp, str):
            return comp
        if isinstance(comp, list) and comp and isinstance(comp[0], dict):
            return comp[0].get('content', '')
        return str(comp)

    def _encode(self, texts: list[str]) -> np.ndarray:
        safe = [t if t.strip() else 'empty' for t in texts]
        with torch.inference_mode():
            embs = self.encoder.encode(
                safe,
                batch_size=64,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        return embs

    @staticmethod
    def _group_novelty(embs: np.ndarray) -> tuple[np.ndarray, float]:
        """Compute bounded per-item semantic novelty in [0, 1].

        Pairwise cosine similarities are clipped to [0, 1] so negative similarities
        do not inflate distances beyond 1.0; novelty is 1 - mean_sim over j != i.
        """
        n = len(embs)
        if n <= 1:
            return np.zeros(n, dtype=np.float32), 0.0
        sim = np.clip(embs @ embs.T, 0.0, 1.0)
        np.fill_diagonal(sim, 0.0)
        mean_sim = sim.sum(axis=1) / (n - 1)
        nov = np.clip(1.0 - mean_sim, 0.0, 1.0)
        return nov.astype(np.float32), float(nov.mean())

    def __call__(self, prompts, completions, answer, **kwargs):
        texts = [self._to_text(c) for c in completions]
        n_total = len(texts)
        g = self.num_generations

        acc = np.array([is_math_correct(t, a) for t, a in zip(texts, answer)], dtype=np.float32)

        raw_embs = self._encode([t[:1200] for t in texts])
        skel_embs = self._encode([extract_strategy_skeleton(t) for t in texts])

        rewards = acc.copy()
        all_div_list = []
        correct_div_list = []
        skel_correct_div_list = []

        for start in range(0, n_total, g):
            end = min(start + g, n_total)
            grp_acc = acc[start:end]
            grp_raw = raw_embs[start:end]
            grp_skel = skel_embs[start:end]

            raw_nov, raw_div = self._group_novelty(grp_raw)
            raw_nov_scaled = np.clip(raw_nov / self.div_norm_scale, 0.0, 1.0)
            all_div_list.append(raw_div)

            pos_idx = np.where(grp_acc > 0.5)[0]
            if len(pos_idx) >= 2:
                _, pos_raw_div = self._group_novelty(grp_raw[pos_idx])
                pos_skel_nov, pos_skel_div = self._group_novelty(grp_skel[pos_idx])
                pos_skel_nov_scaled = np.clip(pos_skel_nov / self.div_norm_scale, 0.0, 1.0)
                correct_div_list.append(pos_raw_div)
                skel_correct_div_list.append(pos_skel_div)
            else:
                pos_skel_nov_scaled = np.zeros(len(pos_idx), dtype=np.float32)

            if self.arm in ('standard', 'entropy', 'ours_no_div'):
                rewards[start:end] = grp_acc
            elif self.arm == 'dra':
                # Archived DRA-GRPO baseline variant: correctness-gated multiplicative
                # modulation by group-level raw-text novelty (retained for archived reproduction).
                rewards[start:end] = grp_acc * (1.0 + self.div_lambda * raw_nov_scaled)
            elif self.arm == 'dra_density':
                # Original inverse-similarity-density weighting on S+ (Chen et al., ACL 2026 Eq. 5):
                # w_i = 1 / sum_{j in S+} max(0, e_i^T e_j), scaled to mean 1 within S+.
                grp_r = grp_acc.copy()
                if len(pos_idx) >= 2:
                    pos_sim = np.clip(grp_raw[pos_idx] @ grp_raw[pos_idx].T, 0.0, 1.0)
                    density = np.maximum(pos_sim.sum(axis=1), 1e-6)
                    inv_w = 1.0 / density
                    inv_w = inv_w / np.maximum(inv_w.mean(), 1e-6)
                    grp_r[pos_idx] = inv_w.astype(np.float32)
                rewards[start:end] = grp_r
            elif self.arm == 'ungated':
                # Ablation: ungated diversity bonus (no correctness gate)
                rewards[start:end] = grp_acc + self.div_lambda * raw_nov_scaled
            elif self.arm in ('ours', 'ours_no_fork', 'ours_rand20', 'ours_bot20'):
                # Correctness-Gated Strategy-Level Diversity within S+ only
                grp_r = grp_acc.copy()
                if len(pos_idx) >= 2:
                    grp_r[pos_idx] = 1.0 + self.div_lambda * pos_skel_nov_scaled
                rewards[start:end] = grp_r
            else:
                raise ValueError(f'Unknown arm: {self.arm}')

        self.step += 1
        if self.log_path is not None:
            rec = {
                'call': self.step,
                'arm': self.arm,
                'correct_rate': float(acc.mean()),
                'mean_reward': float(rewards.mean()),
                'group_all_raw_div': float(np.mean(all_div_list)) if all_div_list else 0.0,
                'group_pos_raw_div': float(np.mean(correct_div_list)) if correct_div_list else 0.0,
                'group_pos_skel_div': float(np.mean(skel_correct_div_list)) if skel_correct_div_list else 0.0,
                'mean_char_len': float(np.mean([len(t) for t in texts])),
            }
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(rec) + '\n')

        return rewards.tolist()
