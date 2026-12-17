# transformer_foundation

Small, readable PyTorch implementations of four foundational models. Each one can be trained from this repo on a single consumer GPU.

| Model | What it does | Data | Guide |
| --- | --- | --- | --- |
| **GPT** | writes text, one character or token at a time | Tiny Shakespeare | [docs/gpt.md](docs/gpt.md) |
| **Vision Transformer (ViT)** | classifies images, reusing GPT's transformer block | CIFAR-10 at 16x16 | [docs/vit.md](docs/vit.md) |
| **CLIP** | finds images that match a text query | Flickr8k | [docs/clip.md](docs/clip.md) |
| **Diffusion (DDPM)** | draws handwritten digits from noise, using a small convolutional U-Net | MNIST | [docs/diffusion.md](docs/diffusion.md) |
| **Mini-R1** (experiment) | fine-tunes a small pretrained language model on school maths with reinforcement learning | GSM8K | [docs/mini-r1.md](docs/mini-r1.md) |

Each guide explains how the model works, how to run it step by step, what to expect, which settings to change and how to fix common problems.

![Digits forming out of noise, one row per digit](assets/diffusion_denoising.png)

*The diffusion model at work: each row starts as pure noise on the left and ends as a digit on the right.*

This project is built on Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT). The GPT code comes from there; the ViT, CLIP and diffusion models and Mini-R1 were added here.

## Setup

You need Python 3.10 or newer and git.

```sh
git clone https://github.com/virtualadhikari1993/transformer_foundation.git
cd transformer_foundation
python -m venv .venv
```

Activate the environment:

```sh
.venv\Scripts\activate         # Windows
source .venv/bin/activate      # Linux and macOS
```

**Windows with an NVIDIA GPU:** install the GPU build of PyTorch first, because the default Windows build is CPU-only. If this CUDA version does not suit your machine, pick another with the [PyTorch install selector](https://pytorch.org/get-started/locally/).

```sh
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

Then, on every system:

```sh
pip install -r requirements.txt
```

To check whether PyTorch sees your GPU:

```sh
python -c "import torch; print(torch.cuda.is_available())"
```

Run all commands below from the root of the repo. Datasets and trained checkpoints are not stored in git: the scripts download the data, and you train the models yourself.

## Quick start

These are the shortest versions. Follow the guides for the details, including how to run without an NVIDIA GPU.

**GPT** ([guide](docs/gpt.md)). On Linux you can leave out `--compile=False` for faster training.

```sh
python data/shakespeare_char/prepare.py
python train.py config/train_shakespeare_char.py --compile=False
python sample.py --out_dir=out-shakespeare-char
```

**Vision Transformer** ([guide](docs/vit.md))

```sh
python data/cifar10/prepare.py
python train_vit.py
python predict_vit.py
```

**CLIP** ([guide](docs/clip.md)). Downloads 1.1 GB of photos.

```sh
python data/flickr8k/prepare.py
python train_clip.py
python search_clip.py --query="a dog running on the beach"
```

**Diffusion** ([guide](docs/diffusion.md))

```sh
python diffusion.py             # download MNIST, train, then draw samples
python diffusion.py sample 7    # draw 64 sevens
```

**Mini-R1** ([guide](docs/mini-r1.md)). Needs an NVIDIA GPU and Python 3.11 or newer. It can also run on Google Colab.

```sh
pip install trl==1.20.0 peft
python data/gsm8k/prepare.py
python eval_grpo.py                            # before training
python train_grpo.py
python eval_grpo.py --model_name=out-grpo      # after training
```

## Data

Every dataset downloads automatically. The links are here in case you want to read about the data or fetch it by hand.

| Dataset | Downloaded by | Download size | Source |
| --- | --- | --- | --- |
| Tiny Shakespeare | [data/shakespeare_char/prepare.py](data/shakespeare_char/prepare.py) | 1 MB | [input.txt](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) |
| CIFAR-10 | [data/cifar10/prepare.py](data/cifar10/prepare.py) | 170 MB | [about](https://www.cs.toronto.edu/~kriz/cifar.html), [binary version](https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz) |
| Flickr8k | [data/flickr8k/prepare.py](data/flickr8k/prepare.py) | 1.1 GB | [images](https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_Dataset.zip), [captions](https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_text.zip) |
| MNIST | [diffusion.py](diffusion.py), on the first training run | 12 MB | [torchvision MNIST](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html) |
| GSM8K | [data/gsm8k/prepare.py](data/gsm8k/prepare.py) | 5 MB | [grade-school-math](https://github.com/openai/grade-school-math) |
| OpenWebText (optional) | [data/openwebtext/prepare.py](data/openwebtext/prepare.py) | very large: needs about 54 GB of disk space | [Hugging Face](https://huggingface.co/datasets/Skylion007/openwebtext) |

OpenWebText is only for reproducing GPT-2, and needs `pip install datasets tqdm`.

## Results

From single runs on a laptop with an NVIDIA RTX 3050 (4 GB). Your numbers will vary a little.

| Model | Parameters | Result | Training time |
| --- | --- | --- | --- |
| GPT, `config/train_shakespeare_char.py` | 10.65M | best validation loss 1.468 | not recorded |
| ViT, default 3,000 steps | 2.67M | 63.0% test accuracy | not recorded |
| ViT, 10,000 steps | 2.67M | 72.8% test accuracy | not recorded |
| CLIP, 3,000 steps | 34.12M, of which 12.17M trained | 23.5% text to image Recall@1 ([all scores](docs/clip.md#what-to-expect)) | about 13 minutes |
| Diffusion, 10,000 steps | 2.29M | [generated digits](docs/diffusion.md#what-to-expect) | 16 minutes |
| Mini-R1, 20 steps | 0.5B, mostly frozen | learned the answer format, but no better at maths ([details](docs/mini-r1.md#what-to-expect)) | about 12 minutes |

## Changing settings

All scripts except `diffusion.py` list their settings at the top of the file. Override any of them with `--name=value`, for example:

```sh
python train_vit.py --batch_size=128 --n_layer=4
```

`diffusion.py` has no command-line settings; edit the constants at the top of the file.

Each guide lists the settings that are most useful to change.

## Troubleshooting

- **`torch.compile` errors, especially on Windows:** add `--compile=False` to `train.py`.
- **"Torch not compiled with CUDA enabled":** you have the CPU-only build. Run `pip uninstall torch torchvision`, then follow the GPU step in [Setup](#setup), or pass `--device=cpu`.
- **`FileNotFoundError` for a file in `data/`:** run that dataset's `prepare.py` first, from the root of the repo.
- **`FileNotFoundError` for `ckpt.pt`:** train the model before sampling, predicting or searching.

## Papers

- GPT-2: [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- ViT: [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)
- CLIP: [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)
- Diffusion: [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- Transformer: [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- GRPO: [DeepSeekMath](https://arxiv.org/abs/2402.03300)
- DeepSeek-R1: [Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)
- Dr. GRPO: [Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783)
- LoRA: [Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- GSM8K: [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168)
- Qwen2.5: [Technical Report](https://arxiv.org/abs/2412.15115)

## License

MIT, see [LICENSE](LICENSE). The original nanoGPT code is copyright Andrej Karpathy. The datasets and pretrained weights have their own terms.
