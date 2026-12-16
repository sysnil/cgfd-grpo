import json
from pathlib import Path
import torch
from transformers import TrainerCallback
from trl import GRPOTrainer
from trl.trainer.utils import entropy_from_logits, selective_log_softmax


def _nanmin(tensor: torch.Tensor) -> torch.Tensor:
    if torch.isnan(tensor).all():
        return torch.tensor(float('nan'), dtype=tensor.dtype, device=tensor.device)
    return torch.min(tensor[~torch.isnan(tensor)])


def _nanmax(tensor: torch.Tensor) -> torch.Tensor:
    if torch.isnan(tensor).all():
        return torch.tensor(float('nan'), dtype=tensor.dtype, device=tensor.device)
    return torch.max(tensor[~torch.isnan(tensor)])


class JSONLLoggerCallback(TrainerCallback):
    def __init__(self, log_path: str):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        rec = {'step': state.global_step, 'epoch': state.epoch}
        for k, v in logs.items():
            if isinstance(v, (int, float, str, bool)):
                rec[k] = v
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec) + '\n')


class DiversityGRPOTrainer(GRPOTrainer):
    """GRPOTrainer with differentiable Global Entropy Bonus or Forking-Token Entropy Protection."""

    def __init__(
        self,
        *args,
        entropy_mode: str = 'none',       # 'none' | 'global' | 'forking'
        entropy_coef: float = 0.01,       # for 'global'
        fork_entropy_coef: float = 0.02,  # for 'forking'
        fork_quantile: float = 0.20,      # top 20% highest-entropy tokens as forking tokens
        entropy_chunk_size: int = 2,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.entropy_mode = entropy_mode
        self.entropy_coef = entropy_coef
        self.fork_entropy_coef = fork_entropy_coef
        self.fork_quantile = fork_quantile
        self.entropy_chunk_size = entropy_chunk_size

    def _get_per_token_logps_and_entropies_grad(
        self,
        model,
        input_ids,
        attention_mask,
        logits_to_keep,
        need_entropy_grad: bool = False,
    ):
        chunk_size = self.entropy_chunk_size if need_entropy_grad else input_ids.size(0)
        all_logps = []
        all_entropies = []
        for start in range(0, input_ids.size(0), chunk_size):
            input_ids_batch = input_ids[start : start + chunk_size]
            attention_mask_batch = attention_mask[start : start + chunk_size]

            model_inputs = {
                'input_ids': input_ids_batch,
                'attention_mask': attention_mask_batch,
                'use_cache': False,
            }
            if 'logits_to_keep' in self.model_kwarg_keys:
                model_inputs['logits_to_keep'] = logits_to_keep + 1

            logits = model(**model_inputs).logits
            logits = logits[:, :-1, :]
            logits = logits[:, -logits_to_keep:, :]
            logits = logits / self.temperature

            completion_ids = input_ids_batch[:, -logits_to_keep:]
            logps = selective_log_softmax(logits, completion_ids)
            all_logps.append(logps)

            if need_entropy_grad:
                entropies = entropy_from_logits(logits)
            else:
                with torch.no_grad():
                    entropies = entropy_from_logits(logits)
            all_entropies.append(entropies)

        return torch.cat(all_logps, dim=0), torch.cat(all_entropies, dim=0)

    def _compute_loss(self, model, inputs):
        prompt_ids, prompt_mask = inputs['prompt_ids'], inputs['prompt_mask']
        completion_ids, completion_mask = inputs['completion_ids'], inputs['completion_mask']
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)
        mask = completion_mask if 'tool_mask' not in inputs else completion_mask * inputs['tool_mask']

        need_grad = self.entropy_mode in ('global', 'forking', 'random', 'bottom') and model.training
        per_token_logps, entropies = self._get_per_token_logps_and_entropies_grad(
            model,
            input_ids,
            attention_mask,
            logits_to_keep,
            need_entropy_grad=need_grad,
        )

        # Forking-token mask (top fork_quantile highest-entropy tokens)
        fork_mask = self.get_high_entropy_mask(
            entropies.detach(), mask, 1.0 - self.fork_quantile
        ).to(per_token_logps.dtype)

        if self.top_entropy_quantile < 1.0:
            entropy_mask = self.get_high_entropy_mask(entropies.detach(), mask, 1 - self.top_entropy_quantile)
        else:
            entropy_mask = None

        advantages = inputs['advantages']
        if advantages.dim() == 1:
            advantages = advantages.unsqueeze(1)

        old_per_token_logps = inputs.get('old_per_token_logps')
        old_per_token_logps = per_token_logps.detach() if old_per_token_logps is None else old_per_token_logps

        log_ratio = per_token_logps - old_per_token_logps
        if self.importance_sampling_level == 'token':
            log_importance_weights = log_ratio
        elif self.importance_sampling_level == 'sequence':
            log_importance_weights = (log_ratio * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)
            log_importance_weights = log_importance_weights.unsqueeze(-1)
        else:
            raise ValueError(f'Unknown importance_sampling_level: {self.importance_sampling_level}')

        coef_1 = torch.exp(log_importance_weights)

        if self.beta != 0.0:
            ref_per_token_logps = inputs['ref_per_token_logps']
            per_token_kl = (
                torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1
            )
            if self.args.use_bias_correction_kl:
                per_token_kl = per_token_kl * coef_1

        coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)
        if self.args.delta is not None:
            coef_1 = torch.clamp(coef_1, max=self.args.delta)
        per_token_loss1 = coef_1 * advantages
        per_token_loss2 = coef_2 * advantages
        per_token_loss = -torch.min(per_token_loss1, per_token_loss2)

        if entropy_mask is not None:
            per_token_loss = per_token_loss * entropy_mask

        if self.beta != 0.0:
            per_token_loss = per_token_loss + self.beta * per_token_kl

        # Apply targeted, random, bottom, or global entropy regularization
        if self.entropy_mode == 'global' and self.entropy_coef > 0.0:
            per_token_loss = per_token_loss - self.entropy_coef * entropies
        elif self.entropy_mode == 'forking' and self.fork_entropy_coef > 0.0:
            per_token_loss = per_token_loss - self.fork_entropy_coef * entropies * fork_mask
        elif self.entropy_mode == 'random' and self.fork_entropy_coef > 0.0:
            valid_idx = torch.nonzero(mask.bool(), as_tuple=False)
            sel_mask = torch.zeros_like(per_token_logps)
            if valid_idx.size(0) > 0:
                k_sel = max(1, int(round(self.fork_quantile * valid_idx.size(0))))
                perm = torch.randperm(valid_idx.size(0), device=valid_idx.device)[:k_sel]
                si = valid_idx[perm]
                sel_mask[si[:, 0], si[:, 1]] = 1.0
            per_token_loss = per_token_loss - self.fork_entropy_coef * entropies * sel_mask
        elif self.entropy_mode == 'bottom' and self.fork_entropy_coef > 0.0:
            valid_idx = torch.nonzero(mask.bool(), as_tuple=False)
            sel_mask = torch.zeros_like(per_token_logps)
            if valid_idx.size(0) > 0:
                k_sel = max(1, int(round(self.fork_quantile * valid_idx.size(0))))
                valid_ent = entropies.detach()[mask.bool()].float()
                _, low_pos = torch.topk(valid_ent, k=k_sel, largest=False, sorted=False)
                si = valid_idx[low_pos]
                sel_mask[si[:, 0], si[:, 1]] = 1.0
            per_token_loss = per_token_loss - self.fork_entropy_coef * entropies * sel_mask

        mode = 'train' if self.model.training else 'eval'
        if self.loss_type in ['grpo', 'sapo']:
            loss = ((per_token_loss * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)).mean()
            normalizer = self.current_gradient_accumulation_steps if mode == 'train' else 1.0
            loss = loss / normalizer
        elif self.loss_type == 'bnpo':
            loss = (per_token_loss * mask).sum() / mask.sum().clamp(min=1.0)
            normalizer = self.current_gradient_accumulation_steps if mode == 'train' else 1.0
            loss = loss / normalizer
        elif self.loss_type == 'dr_grpo':
            loss = (per_token_loss * mask).sum() / (per_token_loss.size(0) * self.max_completion_length)
            normalizer = self.current_gradient_accumulation_steps if mode == 'train' else 1.0
            loss = loss / normalizer
        else:
            loss = ((per_token_loss * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)).mean()
            normalizer = self.current_gradient_accumulation_steps if mode == 'train' else 1.0
            loss = loss / normalizer

        completion_token_count = mask.sum().clamp(min=1.0)

        def masked_batch_mean(x):
            return (x * mask).sum() / completion_token_count

        if self.beta != 0.0:
            mean_kl = masked_batch_mean(per_token_kl.detach())
            self._metrics[mode]['kl'].append(self.accelerator.gather(mean_kl).nanmean().item())

        ent_det = entropies.detach()
        mean_entropy = masked_batch_mean(ent_det)
        self._metrics[mode]['entropy'].append(self.accelerator.gather(mean_entropy).nanmean().item())

        # Log fork vs non-fork token entropy separately across all arms
        f_mask = fork_mask * mask
        nf_mask = (1.0 - fork_mask) * mask
        fork_ent = (ent_det * f_mask).sum() / f_mask.sum().clamp(min=1.0)
        non_fork_ent = (ent_det * nf_mask).sum() / nf_mask.sum().clamp(min=1.0)
        self._metrics[mode]['fork_entropy'].append(self.accelerator.gather(fork_ent).nanmean().item())
        self._metrics[mode]['non_fork_entropy'].append(self.accelerator.gather(non_fork_ent).nanmean().item())

        is_low_clipped = (coef_1 < 1 - self.epsilon_low) & (advantages < 0)
        is_high_clipped = (coef_1 > 1 + self.epsilon_high) & (advantages > 0)
        is_region_clipped = is_low_clipped | is_high_clipped
        self._metrics[mode]['clip_ratio/region_mean'].append(
            self.accelerator.gather(masked_batch_mean(is_region_clipped.float())).nanmean().item()
        )

        return loss
