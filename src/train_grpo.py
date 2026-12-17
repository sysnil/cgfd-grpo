import argparse
import json
import os
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig

from diversity_rewards import DiversityRewardManager
from trainer import DiversityGRPOTrainer, JSONLLoggerCallback


SYSTEM_PROMPT = (
    'You are a helpful mathematics assistant. Solve the problem step by step '
    'and put your final answer inside \\boxed{}.'
)


def load_math_dataset(path: str, tokenizer, max_samples: int = 0, disable_thinking: bool = True) -> Dataset:
    rows = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            rows.append(json.loads(line))
    if max_samples > 0:
        rows = rows[:max_samples]

    formatted = []
    for r in rows:
        msgs = [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': r['problem']},
        ]
        try:
            if disable_thinking:
                prompt_str = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            else:
                prompt_str = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                )
        except TypeError:
            prompt_str = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        formatted.append({
            'prompt': prompt_str,
            'answer': r['answer'],
            'problem_id': r.get('id', ''),
        })
    return Dataset.from_list(formatted)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--train_data', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--arm', type=str, required=True, choices=['standard', 'entropy', 'dra', 'dra_density', 'ours', 'ours_no_fork', 'ours_no_div', 'ungated', 'ours_rand20', 'ours_bot20'])
    parser.add_argument('--max_samples', type=int, default=2000)
    parser.add_argument('--max_steps', type=int, default=150)
    parser.add_argument('--num_generations', type=int, default=8)
    parser.add_argument('--per_device_train_batch_size', type=int, default=8)
    parser.add_argument('--generation_batch_size', type=int, default=32)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=2)
    parser.add_argument('--max_completion_length', type=int, default=768)
    parser.add_argument('--learning_rate', type=float, default=5e-5)
    parser.add_argument('--beta', type=float, default=0.01)
    parser.add_argument('--temperature', type=float, default=0.9)
    parser.add_argument('--div_lambda', type=float, default=0.4, help='Diversity reward weight (0.4 in all paper CGFD/DRA main runs)')
    parser.add_argument('--div_norm_scale', type=float, default=0.25)
    parser.add_argument('--entropy_coef', type=float, default=0.005)
    parser.add_argument('--fork_entropy_coef', type=float, default=0.025, help='0.025 for Qwen3.5-4B/9B; 0.015 for Phi-4-mini')
    parser.add_argument('--fork_quantile', type=float, default=0.20)
    parser.add_argument('--lora_r', type=int, default=16)
    parser.add_argument('--lora_alpha', type=int, default=32)
    parser.add_argument('--lora_target_modules', type=str, default='q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj')
    parser.add_argument('--save_steps', type=int, default=150)
    parser.add_argument('--save_total_limit', type=int, default=2)
    parser.add_argument('--epsilon_high', type=float, default=0.2)
    parser.add_argument('--embed_model', type=str, default='BAAI/bge-small-en-v1.5')
    parser.add_argument('--report_to', type=str, default='none', help='Logging backend: none or tensorboard')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--enable_thinking', action='store_true')
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(vars(args))
    try:
        import subprocess, transformers, trl, peft
        git_rev = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], stderr=subprocess.DEVNULL).decode().strip()
        meta['_repro'] = {
            'git_commit': git_rev,
            'torch': torch.__version__,
            'transformers': transformers.__version__,
            'trl': trl.__version__,
            'peft': peft.__version__,
        }
    except Exception:
        pass
    with open(out_dir / 'run_config.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)

    print(f'[train_grpo] Starting arm={args.arm} model={args.model_path} out={args.output_dir}', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'

    dataset = load_math_dataset(
        args.train_data, tokenizer, max_samples=args.max_samples, disable_thinking=not args.enable_thinking
    )
    print(f'[train_grpo] Loaded {len(dataset)} prompts. Sample prompt tail: {repr(dataset[0]["prompt"][-80:])}', flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        local_files_only=False,
        dtype=torch.bfloat16,
        attn_implementation='sdpa',
        low_cpu_mem_usage=True,
        device_map={'': 0} if int(os.environ.get('WORLD_SIZE', '1')) == 1 else None,
    )

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias='none',
        task_type='CAUSAL_LM',
        target_modules=[m.strip() for m in args.lora_target_modules.split(',') if m.strip()],
    )

    entropy_mode = 'none'
    if args.arm == 'entropy':
        entropy_mode = 'global'
    elif args.arm in ('ours', 'ours_no_div'):
        entropy_mode = 'forking'
    elif args.arm == 'ours_rand20':
        entropy_mode = 'random'
    elif args.arm == 'ours_bot20':
        entropy_mode = 'bottom'

    reward_manager = DiversityRewardManager(
        arm=args.arm,
        num_generations=args.num_generations,
        div_lambda=args.div_lambda,
        div_norm_scale=args.div_norm_scale,
        embed_model_name=args.embed_model,
        log_path=str(out_dir / 'reward_metrics.jsonl'),
        device='cuda',
    )

    training_args = GRPOConfig(
        output_dir=str(out_dir),
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_generations=args.num_generations,
        generation_batch_size=args.generation_batch_size,
        max_completion_length=args.max_completion_length,
        learning_rate=args.learning_rate,
        lr_scheduler_type='cosine',
        warmup_steps=max(1, int(args.max_steps * 0.05)),
        beta=args.beta,
        temperature=args.temperature,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        logging_steps=5,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        epsilon_high=args.epsilon_high,
        report_to=args.report_to,
        seed=args.seed,
        remove_unused_columns=False,
        log_completions=False,
    )

    trainer = DiversityGRPOTrainer(
        model=model,
        reward_funcs=[reward_manager],
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=[JSONLLoggerCallback(str(out_dir / 'train_metrics.jsonl'))],
        entropy_mode=entropy_mode,
        entropy_coef=args.entropy_coef,
        fork_entropy_coef=args.fork_entropy_coef,
        fork_quantile=args.fork_quantile,
        entropy_chunk_size=2,
    )

    trainer.train()
    final_dir = out_dir / 'final_adapter'
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    with open(out_dir / 'DONE', 'w') as f:
        f.write('ok\n')
    print(f'[train_grpo] Finished arm={args.arm}! Saved to {final_dir}', flush=True)


if __name__ == '__main__':
    main()
