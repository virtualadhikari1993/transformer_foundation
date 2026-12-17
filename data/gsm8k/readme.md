# GSM8K

School maths word problems, each with a worked solution and a final number. Used by `sample_grpo.py`, `train_grpo.py` and `eval_grpo.py`.

Run `python data/gsm8k/prepare.py`. It downloads about 5 MB and writes `gsm8k.json` with:

- train: 7,273 questions
- val: 200 questions, taken from the original training set
- test: 1,319 questions

Source: https://github.com/openai/grade-school-math
