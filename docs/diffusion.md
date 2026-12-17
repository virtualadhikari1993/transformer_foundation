# Diffusion on MNIST

A small model that draws handwritten digits, starting from random noise.

[Back to the main README](../README.md)

![Digits forming out of noise, one row per digit](../assets/diffusion_denoising.png)

## How it works

**Training:** take a real digit, add a random amount of noise, and ask the model to guess what noise was added.

**Drawing:** start from pure noise and remove a little of the guessed noise, 1,000 times, until a digit is left.

The model is also told which digit it is looking at. That is how you can ask it for a seven. One time in ten the digit is hidden during training, so it can draw without being told too. The model is a U-Net made of convolutions, not a transformer.

Everything is in one file, [diffusion.py](../diffusion.py).

## Run it

Finish the [setup](../README.md#setup) first, and run every command from the root of the repo.

**1. Train and draw.** This downloads MNIST (12 MB) the first time, trains for 10,000 steps and then draws samples:

```sh
python diffusion.py
```

**2. Draw more digits** with the trained model:

```sh
python diffusion.py sample      # 64 random digits
python diffusion.py sample 7    # 64 sevens
```

Each run draws new digits and replaces the picture from the last run with the same name.

### Pictures

Everything is saved in `out-diffusion`:

| File | What it shows |
| --- | --- |
| `progress.png` | the digits 0 to 9 after 200, 1,000, 5,000 and 10,000 steps, one row each. Appears during training |
| `samples.png` | 64 random digits |
| `samples_7.png` | 64 sevens, and the same for other digits |
| `digits.png` | the digits 0 to 9, eight times |
| `denoising.png` | noise turning into digits, as in the picture above |
| `ckpt.pt` | the trained model |

### Without an NVIDIA GPU

The same commands work and use the CPU automatically, but both training and drawing are much slower. For a quick try, lower `STEPS` at the top of the file.

## What to expect

Training took 16 minutes on a laptop with an RTX 3050 (4 GB), for a model with 2.29M parameters.

![Generated digits 0 to 9](../assets/diffusion_digits.png)

The loss drops quickly and then barely moves, although the pictures keep getting better. Judge the model by `progress.png`, not by the loss.

## Settings

This script has no `--name=value` options. Edit the constants at the top of [diffusion.py](../diffusion.py):

| Constant | Default | Meaning |
| --- | --- | --- |
| `STEPS` | 10000 | training steps |
| `BATCH` | 128 | lower it if you run out of GPU memory |
| `LR` | 3e-4 | learning rate |
| `GUIDANCE` | 2.0 | how strongly to push towards the requested digit. Higher gives clearer but less varied digits |
| `T` | 1000 | number of noise steps. Train again if you change it |

An interrupted run cannot be continued: `python diffusion.py` always starts again.

## Problems

- **`FileNotFoundError` for `ckpt.pt`:** run `python diffusion.py` before `sample`.
- **Out of GPU memory:** lower `BATCH`. If it happens while drawing, close other programs that use the GPU.

## Paper

[Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
