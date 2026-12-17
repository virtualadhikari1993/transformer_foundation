"""
Measure how well the model solves GSM8K questions, and how long its answers are.
$ python eval_grpo.py
$ python eval_grpo.py --num_samples=4 --num_questions=50
With one sample per question the model always picks its most likely token. With more, it
samples as in RL training, and we also count the questions whose attempts got different
rewards: only those can teach the model anything.
"""

import json
import os
import time

os.environ.setdefault('USE_HUB_KERNELS', 'NO') # do not download optional GPU code
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from grpo_rewards import has_format, is_correct, last_number_correct, make_prompt, reward

# -----------------------------------------------------------------------------
model_name = 'Qwen/Qwen2.5-0.5B-Instruct'
split = 'val' # keep 'test' for the very end
num_questions = 200
num_samples = 1
example = True # show one solved example in the prompt
batch_size = 20 # answers written at the same time
max_new_tokens = 256
temperature = 1.0 # only used with more than one sample
save = '' # write every answer to this file, e.g. --save=out-grpo/answers.json
precision = 'auto' # 'bf16' or 'fp16'
seed = 1337
device = 'cuda' if torch.cuda.is_available() else 'cpu'
exec(open('configurator.py').read()) # overrides from command line or config file
# -----------------------------------------------------------------------------

# bf16 if the GPU has it built in, otherwise fp16 (for example on the T4 in Google Colab)
if precision == 'auto':
    precision = 'bf16' if device == 'cpu' or torch.cuda.is_bf16_supported(including_emulation=False) else 'fp16'
torch.manual_seed(seed)
with open(os.path.join('data', 'gsm8k', 'gsm8k.json'), encoding='utf-8') as f:
    rows = json.load(f)[split][:num_questions]

tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side='left')
model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16 if precision == 'bf16' else torch.float16).to(device).eval()
sampling = dict(do_sample=False) if num_samples == 1 else dict(
    do_sample=True, temperature=temperature, top_p=1.0, top_k=0, num_return_sequences=num_samples)

results, rewards, answers, t0 = [], [], [], time.time()
step = max(1, batch_size // num_samples)
for i in range(0, len(rows), step):
    chunk = rows[i:i + step]
    texts = [tokenizer.apply_chat_template(make_prompt(r['question'], example), tokenize=False,
                                           add_generation_prompt=True) for r in chunk]
    inputs = tokenizer(texts, return_tensors='pt', padding=True).to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, repetition_penalty=1.0, **sampling)
    out = out[:, inputs['input_ids'].size(1):]
    for j, ids in enumerate(out.tolist()):
        answer = chunk[j // num_samples]['answer']
        finished = tokenizer.eos_token_id in ids
        length = ids.index(tokenizer.eos_token_id) if finished else len(ids)
        text = tokenizer.decode(ids[:length], skip_special_tokens=True)
        results.append((is_correct(text, answer), last_number_correct(text, answer), has_format(text), not finished, length))
        rewards.append(reward(text, answer))
        answers.append({'index': i + j // num_samples, 'question': chunk[j // num_samples]['question'], 'correct_answer': answer,
                        'model_answer': text, 'last_number_correct': results[-1][1], 'tagged_correct': results[-1][0],
                        'cut_off': not finished, 'tokens': length})

tagged, last, fmt, cut, length = (sum(x) / len(results) for x in zip(*results))
print(f"{len(rows)} {split} questions, {num_samples} attempt(s) each, {time.time() - t0:.0f}s")
print(f"correct inside <answer>:   {tagged:.1%}")
print(f"last number correct:       {last:.1%}")
print(f"right format:              {fmt:.1%}")
print(f"cut off at {max_new_tokens} tokens:     {cut:.1%}")
print(f"average length:            {length:.0f} tokens")
if num_samples > 1:
    groups = [rewards[i:i + num_samples] for i in range(0, len(rewards), num_samples)]
    print(f"attempts differ in reward: {sum(max(g) > min(g) for g in groups) / len(groups):.1%} of questions")
    # 0.5 separates a correct answer (1.0 or more) from format alone (0.1)
    print(f"some right, some wrong:    {sum(max(g) > 0.5 > min(g) for g in groups) / len(groups):.1%} of questions")
if save:
    os.makedirs(os.path.dirname(save) or '.', exist_ok=True)
    with open(save, 'w', encoding='utf-8') as f:
        json.dump(answers, f, indent=1, ensure_ascii=False)
    print(f"saved to {save}")
