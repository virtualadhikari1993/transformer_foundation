# Mini-R1: reinforcement learning on GSM8K

Fine-tunes a small pretrained language model, [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), on school maths problems using reinforcement learning. It is a small version of the idea behind DeepSeek-R1.

[Back to the main README](../README.md)

## How it works

Nobody shows the model how to solve the problems. It only finds out whether its final answer was right. In each training step:

1. The model writes 4 attempts at each of 4 questions. They differ because the words are picked with some randomness.
2. A small program scores them: 1.0 for the right number inside `<answer>` tags, plus 0.1 for the right format.
3. Attempts that scored better than the others at the same question are made more likely, and worse ones less likely.

This method is called GRPO. The length of an answer is never rewarded, so any change in length is a result of training, not something we asked for.

To save memory, the original weights stay frozen and only a small set of added weights is trained (LoRA).

| File | What it does |
| --- | --- |
| [grpo_rewards.py](../grpo_rewards.py) | the prompt and the scoring |
| [train_grpo.py](../train_grpo.py) | trains with GRPO, using the TRL library |
| [eval_grpo.py](../eval_grpo.py) | measures accuracy and answer length |
| [sample_grpo.py](../sample_grpo.py) | shows several attempts at one question with their scores |
| [colab_grpo.ipynb](../colab_grpo.ipynb) | runs everything on Google Colab |
| [data/gsm8k/prepare.py](../data/gsm8k/prepare.py) | downloads the questions |

## Run it on your computer

You need an NVIDIA GPU with at least 4 GB and Python 3.11 or newer. Finish the [setup](../README.md#setup) first, and run every command from the root of the repo.

**1. Install two more libraries:**

```sh
pip install trl==1.20.0 peft
```

**2. Prepare the data** (5 MB):

```sh
python data/gsm8k/prepare.py
```

**3. Look at the untrained model.** The first run downloads Qwen, about 1 GB:

```sh
python sample_grpo.py
python sample_grpo.py --index=3     # another question
```

**4. Measure it before training**, on 200 validation questions (3 to 5 minutes on our laptop):

```sh
python eval_grpo.py --save=out-grpo-answers/before.json
```

`--save` is optional. It writes down every answer, so you can compare the same questions later.

**5. Check that training works** on your GPU:

```sh
python train_grpo.py --max_steps=20 --out_dir=out-grpo-test
```

Multiply the seconds per step by 200 to see how long the full run will take.

**6. Train** for 200 steps:

```sh
python train_grpo.py
```

The model is saved to `out-grpo`, with a checkpoint every 50 steps. To continue an interrupted run:

```sh
python train_grpo.py --resume=True
```

Without `--resume=True` it starts again from the beginning.

**7. Measure it again:**

```sh
python eval_grpo.py --model_name=out-grpo --save=out-grpo-answers/after.json
python sample_grpo.py --model_name=out-grpo
```

## Run it on Google Colab

The free T4 GPU is enough, and was faster than our laptop.

1. Pack the code:
   ```sh
   git archive --format=zip -o grpo_code.zip HEAD train_grpo.py eval_grpo.py sample_grpo.py grpo_rewards.py configurator.py data/gsm8k
   ```
   This packs the last commit, so commit your own changes first.
2. Open [colab.research.google.com](https://colab.research.google.com), choose **File > Upload notebook** and pick `colab_grpo.ipynb`.
3. Choose **Runtime > Change runtime type** and pick a GPU.
4. Run the cells from top to bottom, and upload `grpo_code.zip` when asked.

Results are saved to a `mini-r1` folder in your Google Drive, so they survive a disconnect. Keep the tab open and your computer awake while it trains.

**If you see `can't open file '/content/eval_grpo.py'`,** the session has restarted. Run cells 1 to 4 again, then carry on where you were.

## Reading the training log

Each step prints a line like this:

```
step 19: correct 0.44, last number 0.44, format 1.00, length 109, cut off 0.00, 39s, 3.51 GB
```

| Value | Meaning |
| --- | --- |
| `correct` | share of attempts with the right number inside the tags. This is rewarded |
| `last number` | share where the last number is right, whatever the format. The fairer measure of maths skill |
| `format` | share in the right format |
| `length` | average length in tokens |
| `cut off` | share that hit the length limit before finishing |

A step covers only 16 attempts, so the numbers jump around. Compare averages over 20 steps or more. The `loss` stays close to 0, which is normal for this method. All values are also saved in `log.jsonl` in the output folder.

## What to expect

On 200 validation questions, taking the model's most likely answer to each:

| | Untrained | After 20 steps |
| --- | --- | --- |
| Right format | 27.0% | 98.5% |
| Correct inside the tags | 18.0% | 45.0% |
| **Last number correct** | **48.5%** | **45.0%** |
| Average length | 168 tokens | 115 tokens |

The big jump in "correct inside the tags" comes from learning the format, not from better maths: the last number is right about as often as before.

A separate run of 200 steps on Colab fixed 28 of the 200 questions and broke 23. That is too close to call an improvement. With 200 questions, differences of a few points can be luck.

| Hardware | Time per step |
| --- | --- |
| Laptop, RTX 3050 (4 GB) | about 37 seconds |
| Colab, T4 | about 16 seconds |

## Useful settings

Add any of these to a command as `--name=value`.

| Script | Setting | Default | Meaning |
| --- | --- | --- | --- |
| `train_grpo.py` | `max_steps` | 200 | training steps |
| `train_grpo.py` | `questions_per_step` | 4 | more gives a steadier signal, but slower steps |
| `train_grpo.py` | `num_generations` | 4 | attempts at each question. More needs more memory |
| `train_grpo.py` | `max_completion_length` | 256 | longest answer in tokens |
| `train_grpo.py` | `loss_type` | `grpo` | `dr_grpo` removes the method's own preference for long answers |
| `train_grpo.py` | `gpu_memory_fraction` | 0.88 | share of the GPU's memory that may be used |
| `eval_grpo.py` | `num_questions` | 200 | fewer is faster but less reliable |
| `eval_grpo.py` | `num_samples` | 1 | with 4, it also counts the questions that can teach the model something |
| `eval_grpo.py` | `split` | `val` | keep `test` for the very end |

## Problems

- **Out of GPU memory:** close other programs that use the GPU, then try `--max_completion_length=192`.
- **`No module named 'triton'` or `liger-kernels` errors:** Transformers is loading optional GPU code. The scripts here turn this off. In your own script, set the environment variable `USE_HUB_KERNELS=NO`.
- **`FileNotFoundError` for `gsm8k.json`:** run the data script first.

## Papers

- [DeepSeekMath](https://arxiv.org/abs/2402.03300), which introduced GRPO
- [DeepSeek-R1](https://arxiv.org/abs/2501.12948)
- [Understanding R1-Zero-Like Training](https://arxiv.org/abs/2503.20783), which introduced Dr. GRPO
- [LoRA](https://arxiv.org/abs/2106.09685), [GSM8K](https://arxiv.org/abs/2110.14168) and [Qwen2.5](https://arxiv.org/abs/2412.15115)
