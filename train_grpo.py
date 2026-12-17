"""
Teach a small language model maths with reinforcement learning (GRPO) on GSM8K.
$ python data/gsm8k/prepare.py
$ python train_grpo.py --max_steps=20     # quick check
$ python train_grpo.py
$ python eval_grpo.py --model_name=out-grpo
Each step, the model writes several attempts at a few questions. Attempts that score better
than the others at the same question are made more likely, worse ones less likely.
Any setting below can be overridden, e.g. python train_grpo.py --loss_type=dr_grpo
"""

import json
import os
import time

os.environ.setdefault('USE_HUB_KERNELS', 'NO') # do not download optional GPU code
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

from grpo_rewards import has_format, is_correct, last_number_correct, make_prompt

# -----------------------------------------------------------------------------
out_dir = 'out-grpo'
model_name = 'Qwen/Qwen2.5-0.5B-Instruct'
loss_type = 'grpo' # 'dr_grpo' removes the loss's own preference for long answers
max_steps = 200
questions_per_step = 4
num_generations = 4 # attempts at each question
max_completion_length = 256 # tokens
learning_rate = 5e-5
lora_rank = 16
save_steps = 50
gpu_memory_fraction = 0.88 # stay below the GPU's limit: going over it spills into slow normal memory
resume = False # continue from the last checkpoint in out_dir
precision = 'auto' # 'bf16' or 'fp16'
seed = 1337
exec(open('configurator.py').read()) # overrides from command line or config file
# -----------------------------------------------------------------------------

assert torch.cuda.is_available(), "this script needs an NVIDIA GPU"
# bf16 if the GPU has it built in, otherwise fp16 (for example on the T4 in Google Colab)
if precision == 'auto':
    precision = 'bf16' if torch.cuda.is_bf16_supported(including_emulation=False) else 'fp16'
print(f"GPU: {torch.cuda.get_device_name()}, precision: {precision}")
torch.cuda.set_per_process_memory_fraction(gpu_memory_fraction)
os.makedirs(out_dir, exist_ok=True)

with open(os.path.join('data', 'gsm8k', 'gsm8k.json'), encoding='utf-8') as f:
    rows = json.load(f)['train']
dataset = Dataset.from_list([{'prompt': make_prompt(r['question']), 'answer': r['answer']} for r in rows])

# the two rewards are added up, using the weights given in GRPOConfig below
def correct(completions, answer, log_metric, **kwargs):
    texts = [c[0]['content'] for c in completions]
    # only logged, not rewarded: tells better maths apart from better use of the tags
    log_metric('last_number_correct', sum(map(last_number_correct, texts, answer)) / len(texts))
    return [float(is_correct(t, a)) for t, a in zip(texts, answer)]

def formatted(completions, **kwargs):
    return [float(has_format(c[0]['content'])) for c in completions]

class Log(TrainerCallback):
    """ write the numbers of every step to log.jsonl, with the time and the GPU memory used """
    def on_step_begin(self, args, state, control, **kwargs):
        self.t0 = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        self.seconds = time.time() - self.t0

    def on_log(self, args, state, control, logs=None, **kwargs):
        if 'reward' not in logs:
            return
        row = {'step': state.global_step, 'seconds': self.seconds,
               'gpu_allocated_gb': torch.cuda.max_memory_allocated() / 2**30,
               'gpu_reserved_gb': torch.cuda.max_memory_reserved() / 2**30,
               **{k: float(v) for k, v in logs.items()}}
        with open(os.path.join(out_dir, 'log.jsonl'), 'a') as f:
            f.write(json.dumps(row) + '\n')
        print(f"step {row['step']}: correct {row['rewards/correct/mean']:.2f}, "
              f"last number {row['last_number_correct']:.2f}, format {row['rewards/formatted/mean']:.2f}, "
              f"length {row['completions/mean_length']:.0f}, cut off {row['completions/clipped_ratio']:.2f}, "
              f"{row['seconds']:.0f}s, {row['gpu_reserved_gb']:.2f} GB", flush=True)

if not resume and os.path.exists(os.path.join(out_dir, 'log.jsonl')):
    os.remove(os.path.join(out_dir, 'log.jsonl'))

args = GRPOConfig(
    output_dir=out_dir,
    loss_type=loss_type,
    reward_weights=[1.0, 0.1],
    num_generations=num_generations,
    # learn from one question at a time to save memory, but update the weights only after all of them
    per_device_train_batch_size=num_generations,
    gradient_accumulation_steps=questions_per_step,
    max_completion_length=max_completion_length,
    learning_rate=learning_rate,
    lr_scheduler_type='constant',
    max_steps=max_steps,
    bf16=precision == 'bf16',
    fp16=precision == 'fp16',
    activation_checkpointing=True, # slower, but needs much less memory
    model_init_kwargs={'dtype': torch.bfloat16 if precision == 'bf16' else torch.float16},
    logging_steps=1,
    save_steps=save_steps,
    save_total_limit=2,
    report_to='none',
    disable_tqdm=True,
    seed=seed,
)
trainer = GRPOTrainer(
    model=model_name,
    reward_funcs=[correct, formatted],
    args=args,
    train_dataset=dataset,
    processing_class=AutoTokenizer.from_pretrained(model_name, padding_side='left'),
    peft_config=LoraConfig(r=lora_rank, lora_alpha=2 * lora_rank, target_modules='all-linear', task_type='CAUSAL_LM'),
    callbacks=[Log()],
)
trainer.model.print_trainable_parameters()

trainer.train(resume_from_checkpoint=resume)
trainer.save_model(out_dir)
# LoRA starts with every B matrix at zero, so this shows that training changed the model
change = sum(p.detach().float().norm()**2 for n, p in trainer.model.named_parameters() if 'lora_B' in n)**0.5
print(f"size of the weight change (lora_B, 0 before training): {change:.4f}")
print(f"saved to {out_dir}")
