# GPT on Shakespeare

A small GPT that learns to write in the style of Shakespeare, one character at a time.

[Back to the main README](../README.md)

## How it works

The model reads up to 256 characters and predicts the next one. To write text, it picks a character, adds it to what it has read, and repeats. It starts with random weights, so everything it knows comes from a 1 MB text file.

| File | What it does |
| --- | --- |
| [model.py](../model.py) | the GPT model |
| [train.py](../train.py) | trains it |
| [sample.py](../sample.py) | writes text with a trained model |
| [config/train_shakespeare_char.py](../config/train_shakespeare_char.py) | settings for this small version |
| [data/shakespeare_char/prepare.py](../data/shakespeare_char/prepare.py) | downloads and prepares the text |

## Run it

Finish the [setup](../README.md#setup) first, and run every command from the root of the repo.

**1. Prepare the data** (1 MB):

```sh
python data/shakespeare_char/prepare.py
```

**2. Train:**

```sh
python train.py config/train_shakespeare_char.py --compile=False
```

On Linux you can leave out `--compile=False` for faster training. On Windows, keep it.

Every 250 steps it prints the training and validation loss. The model is saved to `out-shakespeare-char/ckpt.pt` whenever the validation loss improves. It is normal for the validation loss to stop improving long before step 5,000 while the training loss keeps falling: the model starts memorising the text. The best model is the one that is kept.

**3. Write some text:**

```sh
python sample.py --out_dir=out-shakespeare-char
```

To choose how the text starts:

```sh
python sample.py --out_dir=out-shakespeare-char --start="ROMEO:" --num_samples=3
```

### Without an NVIDIA GPU

Train a smaller model on the CPU:

```sh
python train.py config/train_shakespeare_char.py --device=cpu --compile=False --eval_iters=20 --log_interval=1 --block_size=64 --batch_size=12 --n_layer=4 --n_head=4 --n_embd=128 --max_iters=2000 --lr_decay_iters=2000 --dropout=0.0
python sample.py --out_dir=out-shakespeare-char --device=cpu
```

## What to expect

Our run with 10.65M parameters reached a validation loss of 1.468. The text has the shape of a play, with speaker names and mostly real words, but it does not make much sense:

```
ROMEO:
You have did sworn to life to be set board of and ruden
Beating him to the purpose.

CORIOLANUS:
Ae your way.
```

## Useful settings

Add any of these to a command as `--name=value`.

| Script | Setting | Default here | Meaning |
| --- | --- | --- | --- |
| `train.py` | `max_iters` | 5000 | training steps. Change `lr_decay_iters` to the same value |
| `train.py` | `batch_size` | 64 | lower it if you run out of GPU memory |
| `train.py` | `block_size` | 256 | how many characters the model can look back |
| `train.py` | `n_layer`, `n_head`, `n_embd` | 6, 6, 384 | model size. `n_embd` must be divisible by `n_head` |
| `train.py` | `init_from` | `scratch` | `resume` continues from the saved checkpoint |
| `sample.py` | `temperature` | 0.8 | lower is safer, higher is more surprising |
| `sample.py` | `max_new_tokens` | 500 | length of each sample |
| `sample.py` | `seed` | 1337 | change it to get different text |

## Fine-tune GPT-2 instead

This starts from OpenAI's pretrained GPT-2 and works with pieces of words instead of characters:

```sh
python data/shakespeare/prepare.py
python train.py config/finetune_shakespeare.py --compile=False
python sample.py --out_dir=out-shakespeare
```

The config uses GPT-2 XL, which needs a large GPU. On a smaller one, add `--init_from=gpt2` to the training command.

For reproducing GPT-2 (124M), multi-GPU training and the baselines, see the [nanoGPT README](https://github.com/karpathy/nanoGPT#readme). Those commands work here too.

## Problems

- **`torch.compile` errors:** add `--compile=False`.
- **"Torch not compiled with CUDA enabled":** install the GPU build of PyTorch as described in the [setup](../README.md#setup), or pass `--device=cpu`.
- **Out of GPU memory:** try `--batch_size=32`.

## Paper

[Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (GPT-2), built on [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
