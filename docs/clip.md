# CLIP on Flickr8k

Type a sentence and the model finds the photos that match it.

[Back to the main README](../README.md)

## How it works

CLIP has two parts: one turns an image into a list of 256 numbers, the other does the same for a sentence. It is trained so that a photo and its caption get similar numbers, and a photo and someone else's caption get different ones. To search, the query is turned into numbers and compared with every photo.

Both parts start from pretrained models, [ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) for images and [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) for text. Training has two stages:

1. **Steps 0 to 500:** only the small layers that connect the two are trained.
2. **Steps 500 to 3,000:** the last part of both pretrained models is trained too, much more gently.

| File | What it does |
| --- | --- |
| [clip.py](../clip.py) | the model |
| [train_clip.py](../train_clip.py) | trains and tests it |
| [search_clip.py](../search_clip.py) | finds photos for a sentence |
| [data/flickr8k/prepare.py](../data/flickr8k/prepare.py) | downloads and resizes the photos |

## Run it

Finish the [setup](../README.md#setup) first, and run every command from the root of the repo. You need about 3 GB of disk space for the data and 2 GB of free memory.

**1. Prepare the data** (1.1 GB download):

```sh
python data/flickr8k/prepare.py
```

If the download is interrupted, run it again and it continues where it stopped. Once `data/flickr8k/flickr8k_256.pt` exists, you can delete the two zip files.

**2. Train:**

```sh
python train_clip.py
```

The first run also downloads the two pretrained models. Every 250 steps it prints the validation scores, and it saves the best model so far to `out-clip/ckpt.pt`. At the end it tests that model once on the 1,000 test photos.

**3. Search:**

```sh
python search_clip.py --query="a dog running on the beach"
```

The eight best matches are saved as one picture, best first, in `out-clip/search.png`. Each search replaces that picture. To keep it, choose another name:

```sh
python search_clip.py --query="children playing football" --top_k=12 --out_file=out-clip/football.png
```

It searches the 1,000 test photos, which the model has never seen. Use `--split=train` to search the 6,000 training photos instead.

### Without an NVIDIA GPU

Searching works on the CPU. Training does too, but it is very slow.

## What to expect

Training took about 13 minutes on a laptop with an RTX 3050 (4 GB). Recall@K is how often a correct match is among the K most similar results, on the 1,000 test photos:

| Direction | Recall@1 | Recall@5 | Recall@10 |
| --- | --- | --- | --- |
| text to image | 23.5% | 52.6% | 66.1% |
| image to text | 29.8% | 58.8% | 70.7% |

Guessing at random would give a text to image Recall@1 of 0.1%.

The search always returns the closest photos, even when nothing matches. If you search for something that is not in the photos, you get whatever looks most like it.

## Useful settings

Add any of these to a command as `--name=value`.

| Script | Setting | Default | Meaning |
| --- | --- | --- | --- |
| `train_clip.py` | `batch_size` | 128 | also how many captions each photo is compared with, so lowering it can reduce quality |
| `train_clip.py` | `max_iters` | 3000 | steps in both stages together |
| `train_clip.py` | `stage1_iters` | 500 | steps in the first stage |
| `train_clip.py` | `vision` | `resnet18` | `resnet50` is stronger, but slower and needs more memory |
| `train_clip.py` | `overfit` | False | `True` learns a single batch to check the code, and saves nothing |
| `search_clip.py` | `query` | a dog running on the beach | what to look for |
| `search_clip.py` | `top_k` | 8 | number of photos |
| `search_clip.py` | `split` | `test` | `test`, `val` or `train` |

`train_clip.py` cannot continue an interrupted run: it always starts again.

## Problems

- **Out of GPU memory:** try `--batch_size=64`.
- **`FileNotFoundError` for `flickr8k_256.pt`:** run the data script first.
- **`FileNotFoundError` for `ckpt.pt`:** train before searching.

## Paper

[Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)
