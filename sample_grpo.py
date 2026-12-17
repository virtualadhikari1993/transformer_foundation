"""
Let the model try the same maths question several times, and score each attempt.
$ python data/gsm8k/prepare.py
$ python sample_grpo.py
Any setting below can be overridden, e.g. python sample_grpo.py --index=3
"""

import json
import os

os.environ.setdefault('USE_HUB_KERNELS', 'NO') # do not download optional GPU code
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from grpo_rewards import last_number_correct, make_prompt, reward

# -----------------------------------------------------------------------------
model_name = 'Qwen/Qwen2.5-0.5B-Instruct'
index = 0 # which validation question
num_samples = 4
max_new_tokens = 256
temperature = 1.0
seed = 1337
device = 'cuda' if torch.cuda.is_available() else 'cpu'
exec(open('configurator.py').read()) # overrides from command line or config file
# -----------------------------------------------------------------------------

torch.manual_seed(seed)
with open(os.path.join('data', 'gsm8k', 'gsm8k.json'), encoding='utf-8') as f:
    row = json.load(f)['val'][index]

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).to(device).eval()

text = tokenizer.apply_chat_template(make_prompt(row['question']), tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors='pt').to(device)
with torch.no_grad():
    out = model.generate(**inputs, do_sample=True, temperature=temperature, top_p=1.0, top_k=0,
                         repetition_penalty=1.0, num_return_sequences=num_samples, max_new_tokens=max_new_tokens)
attempts = tokenizer.batch_decode(out[:, inputs['input_ids'].size(1):], skip_special_tokens=True)
rewards = [reward(a, row['answer']) for a in attempts]
mean = sum(rewards) / len(rewards)

print(f"\nQUESTION: {row['question']}\nCORRECT ANSWER: {row['answer']}")
for i, (a, r) in enumerate(zip(attempts, rewards), 1):
    print(f"\n--- attempt {i}: reward {r:.1f}, advantage {r - mean:+.2f}, "
          f"last number {'right' if last_number_correct(a, row['answer']) else 'wrong'} ---\n{a.strip()}")
