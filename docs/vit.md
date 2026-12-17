# Vision Transformer on CIFAR-10

A small transformer that looks at a 16x16 photo and says which of 10 things it shows: airplane, automobile, bird, cat, deer, dog, frog, horse, ship or truck.

[Back to the main README](../README.md)

## How it works

A transformer reads a sequence, so the image is first cut into 16 patches of 4x4 pixels. Each patch is treated like a word in a sentence. An extra `[CLS]` token collects information from all the patches, and the class is predicted from it.

The transformer block is the same one GPT uses, with one difference: every patch can look at every other patch, while in GPT a token only sees the ones before it.

| File | What it does |
| --- | --- |
| [vit.py](../vit.py) | the model, using the block from [model.py](../model.py) |
| [train_vit.py](../train_vit.py) | trains and tests it |
| [predict_vit.py](../predict_vit.py) | shows its guesses for random test images |
| [data/cifar10/prepare.py](../data/cifar10/prepare.py) | downloads CIFAR-10 and shrinks it to 16x16 |

## Run it

Finish the [setup](../README.md#setup) first, and run every command from the root of the repo.

**1. Prepare the data** (170 MB download):

```sh
python data/cifar10/prepare.py
```

**2. Train** for 3,000 steps:

```sh
python train_vit.py
```

Every 500 steps it prints the validation accuracy and saves the best model so far to `out-vit/ckpt.pt`. At the end it tests that model once on the 10,000 test images.

**3. See its guesses:**

```sh
python predict_vit.py
```

This draws five test images in the terminal next to the model's top three guesses, so the terminal needs colour support (VS Code's has it). To print only the guesses, or to see other images:

```sh
python predict_vit.py --draw=False
python predict_vit.py --num_images=10 --seed=1
```

### Train longer for better accuracy

```sh
python train_vit.py --max_iters=10000 --out_dir=out-vit-long
python predict_vit.py --out_dir=out-vit-long
```

A separate `out_dir` keeps the first model from being overwritten.

### Without an NVIDIA GPU

The same commands work and use the CPU automatically, but training is much slower. To check that everything runs, start with `python train_vit.py --max_iters=200`.

## What to expect

| Training | Parameters | Test accuracy |
| --- | --- | --- |
| 3,000 steps (default) | 2.67M | 63.0% |
| 10,000 steps | 2.67M | 72.8% |

Guessing at random would give 10%. The prediction script prints lines like these:

```
actual: frog | predicted: frog 92%, cat 3%, bird 1% | correct
actual: airplane | predicted: cat 35%, frog 25%, dog 24% | WRONG
```

## Useful settings

Add any of these to a command as `--name=value`.

| Script | Setting | Default | Meaning |
| --- | --- | --- | --- |
| `train_vit.py` | `max_iters` | 3000 | training steps |
| `train_vit.py` | `batch_size` | 256 | lower it if you run out of GPU memory |
| `train_vit.py` | `patch_size` | 4 | must divide 16. Smaller patches mean a longer sequence and slower training |
| `train_vit.py` | `n_layer`, `n_head`, `n_embd` | 6, 6, 192 | model size. `n_embd` must be divisible by `n_head` |
| `train_vit.py` | `learning_rate` | 0.001 | highest learning rate |
| both | `out_dir` | `out-vit` | where the model is saved and loaded |

`train_vit.py` cannot continue an interrupted run: it always starts again.

## Problems

- **`FileNotFoundError` for `cifar10_16.pt`:** run the data script first.
- **`FileNotFoundError` for `ckpt.pt`:** train first, or check that `--out_dir` is the same as in training.
- **Strange characters instead of pictures:** your terminal does not support colours. Use `--draw=False`.

## Paper

[An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)
