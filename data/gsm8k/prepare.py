"""
Download GSM8K, a set of school maths word problems, and save it, split into
7,273 train, 200 val and 1,319 test questions, to gsm8k.json in this directory.
"""
import json
import os
import random

import requests

URL = 'https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/'

def download(split):
    response = requests.get(URL + split + '.jsonl', timeout=60)
    response.raise_for_status()
    rows = [json.loads(line) for line in response.content.decode('utf-8').splitlines()]
    # each solution ends with "#### " and the final number, the only part the reward needs
    return [{'question': r['question'], 'solution': r['answer'],
             'answer': r['answer'].split('####')[1].strip().replace(',', '')} for r in rows]

print("downloading GSM8K (about 5 MB)...")
train, test = download('train'), download('test')
random.Random(1337).shuffle(train)
data = {'train': train[200:], 'val': train[:200], 'test': test}

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gsm8k.json')
with open(path, 'w', encoding='utf-8') as f:
    json.dump(data, f)

for split, rows in data.items():
    print(f"{split}: {len(rows):,} questions")
print(f"saved to {path}")
