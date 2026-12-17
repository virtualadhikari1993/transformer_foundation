# transformer_foundation

Small, readable PyTorch implementations of four foundational models. Each one can be trained from this repo on a single consumer GPU.

| Model | What it does | Data | Code |
| --- | --- | --- | --- |
| **GPT** | writes text, one character or token at a time | Tiny Shakespeare | [model.py](model.py), [train.py](train.py), [sample.py](sample.py) |
| **Vision Transformer (ViT)** | classifies images, reusing GPT's transformer block | CIFAR-10 at 16x16 | [vit.py](vit.py), [train_vit.py](train_vit.py), [predict_vit.py](predict_vit.py) |
| **CLIP** | finds images that match a text query | Flickr8k | [clip.py](clip.py), [train_clip.py](train_clip.py), [search_clip.py](search_clip.py) |
| **Diffusion (DDPM)** | draws handwritten digits from noise, using a small convolutional U-Net | MNIST | [diffusion.py](diffusion.py) |

![Digits forming out of noise, one row per digit](assets/diffusion_denoising.png)

*The diffusion model at work: each row starts as pure noise on the left and ends as a digit on the right.*

There is also an experiment, [Mini-R1](#5-mini-r1-reinforcement-learning-on-gsm8k), which fine-tunes a small pretrained language model on school maths with reinforcement learning.

This project is built on Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT). The GPT code comes from there; the ViT, CLIP and diffusion models were added here.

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

### 1. GPT on Shakespeare

```sh
python data/shakespeare_char/prepare.py
python train.py config/train_shakespeare_char.py --compile=False
python sample.py --out_dir=out-shakespeare-char
```

On Linux you can leave out `--compile=False` for faster training.

Without an NVIDIA GPU, train a smaller model on the CPU:

```sh
python train.py config/train_shakespeare_char.py --device=cpu --compile=False --eval_iters=20 --log_interval=1 --block_size=64 --batch_size=12 --n_layer=4 --n_head=4 --n_embd=128 --max_iters=2000 --lr_decay_iters=2000 --dropout=0.0
python sample.py --out_dir=out-shakespeare-char --device=cpu
```

### 2. Vision Transformer on CIFAR-10

```sh
python data/cifar10/prepare.py
python train_vit.py
python predict_vit.py
```

`predict_vit.py` draws test images in the terminal next to the model's guesses, so it needs a terminal with colour support. Add `--draw=False` to print only the guesses, or `--seed=1` to see other images.

For better accuracy, train longer:

```sh
python train_vit.py --max_iters=10000 --out_dir=out-vit-long
python predict_vit.py --out_dir=out-vit-long
```

### 3. CLIP on Flickr8k

```sh
python data/flickr8k/prepare.py
python train_clip.py
python search_clip.py --query="a dog running on the beach"
```

The search result is saved as a picture in `out-clip/search.png`. Training starts from a pretrained [ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) and [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), which are downloaded on the first run. Allow about 3 GB of disk space for the data, and 2 GB of free memory to load it.

If you run out of GPU memory, try `--batch_size=64`.

### 4. Diffusion on MNIST

```sh
python diffusion.py             # download MNIST, train, then draw samples
python diffusion.py sample      # draw 64 random digits
python diffusion.py sample 7    # draw 64 sevens
```

Pictures are saved in `out-diffusion`.

![Generated digits 0 to 9](assets/diffusion_digits.png)

### 5. Mini-R1: reinforcement learning on GSM8K

Fine-tunes [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) with GRPO. The model writes several attempts at each question, a small program checks the final number, and the better attempts are made more likely. Needs an NVIDIA GPU, Python 3.11 or newer and two more libraries:

```sh
pip install trl==1.20.0 peft
python data/gsm8k/prepare.py
python sample_grpo.py                          # the untrained model: four attempts at one question
python eval_grpo.py                            # accuracy and answer length before training
python train_grpo.py                           # 200 steps
python eval_grpo.py --model_name=out-grpo      # the same questions after training
```

The prompt and the rewards are in [grpo_rewards.py](grpo_rewards.py).

To train on Google Colab instead, pack the code with the command below, then open [colab_grpo.ipynb](colab_grpo.ipynb) in Colab and follow the steps in it.

```sh
git archive --format=zip -o grpo_code.zip HEAD train_grpo.py eval_grpo.py sample_grpo.py grpo_rewards.py configurator.py data/gsm8k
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
| Diffusion, 10,000 steps | 2.29M | see the pictures above | 16 minutes |

CLIP, after 3,000 steps (about 13 minutes), on the 1,000 Flickr8k test images. Recall@K is how often a correct match is among the K most similar results:

| Direction | Recall@1 | Recall@5 | Recall@10 |
| --- | --- | --- | --- |
| text to image | 23.5% | 52.6% | 66.1% |
| image to text | 29.8% | 58.8% | 70.7% |

Mini-R1, on 200 validation questions. "Last number correct" ignores the answer format, so it is the fairer measure of maths skill:

| | Untrained | After 20 steps (laptop) |
| --- | --- | --- |
| Right answer format | 27.0% | 98.5% |
| Correct inside the `<answer>` tags | 18.0% | 45.0% |
| Last number correct | 48.5% | 45.0% |
| Average answer length | 168 tokens | 115 tokens |

The model quickly learns the format, but not better maths. A separate run of 200 steps on a Colab T4 fixed 28 of the 200 questions and broke 23, which is too close to call an improvement.

## Changing settings

`train.py`, `sample.py` and the ViT and CLIP scripts list their settings at the top of the file. Override any of them with `--name=value`, for example:

```sh
python train_vit.py --batch_size=128 --n_layer=4
```

`diffusion.py` has no command-line settings; edit the constants at the top of the file.

## More GPT options

To finetune GPT-2 on Shakespeare:

```sh
python data/shakespeare/prepare.py
python train.py config/finetune_shakespeare.py --compile=False
python sample.py --out_dir=out-shakespeare
```

This config starts from GPT-2 XL, which needs a large GPU. On a smaller one, add `--init_from=gpt2`.

For reproducing GPT-2 (124M), multi-GPU training and the baselines, see the [nanoGPT README](https://github.com/karpathy/nanoGPT#readme). Those commands work here too.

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
