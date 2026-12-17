"""
The prompt and the scoring program for teaching a small language model maths with RL.
The score only looks at the final number and the format, never at how long the answer is.
"""

import re

SYSTEM = ("Solve the problem step by step. Write your reasoning between <think> and </think>, "
          "then only the final number between <answer> and </answer>.")

# one solved example, to show the format. It does not check its own work, because whether
# the model learns to do that is what we want to find out
EXAMPLE_QUESTION = "Tom has 3 bags with 4 apples each. He eats 2 apples. How many apples are left?"
EXAMPLE_ANSWER = ("<think>Tom starts with 3 * 4 = 12 apples. After eating 2, he has 12 - 2 = 10 apples left.</think>\n"
                  "<answer>10</answer>")

NUMBER = re.compile(r'-?\$?\d[\d,]*(?:\.\d+)?|-?\$?\.\d+')

def make_prompt(question, example=True):
    shown = [{'role': 'user', 'content': EXAMPLE_QUESTION}, {'role': 'assistant', 'content': EXAMPLE_ANSWER}]
    return [{'role': 'system', 'content': SYSTEM}] + (shown if example else []) + [{'role': 'user', 'content': question}]

def numbers(text):
    return [float(n.replace(',', '').replace('$', '')) for n in NUMBER.findall(text)]

def tagged_answer(text):
    """ the number inside <answer>...</answer>, or None unless there is exactly one """
    found = re.findall(r'<answer>(.*?)</answer>', text, re.DOTALL)
    values = numbers(found[-1]) if found else []
    return values[0] if len(values) == 1 else None

def is_correct(text, answer):
    value = tagged_answer(text)
    return value is not None and abs(value - float(answer)) < 1e-6

def last_number_correct(text, answer):
    """ a more forgiving check that ignores the format: is the last number right? """
    values = numbers(text)
    return bool(values) and abs(values[-1] - float(answer)) < 1e-6

def has_format(text):
    return re.fullmatch(r'\s*<think>.+?</think>\s*<answer>.+?</answer>\s*', text, re.DOTALL) is not None

def reward(text, answer):
    return 1.0 * is_correct(text, answer) + 0.1 * has_format(text)
