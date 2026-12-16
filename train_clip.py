"""
Train the small CLIP in clip.py on Flickr8k.
$ python data/flickr8k/prepare.py
$ python train_clip.py
Stage 1 trains only the projections, on top of frozen encoders. Stage 2 also fine-tunes
the last part of both encoders with a much lower learning rate.
Any setting below can be overridden, e.g. python train_clip.py --batch_size=64
"""

import math
import os
import time
from contextlib import nullcontext
from dataclasses import asdict

import torch
from torch.nn import functional as F

from clip import CLIP, CLIPConfig, center_crop, get_tokenizer

# -----------------------------------------------------------------------------
out_dir = 'out-clip'
eval_interval = 250
log_interval = 50
# model
vision = 'resnet18'
embed_dim = 256
dropout = 0.1
# training
batch_size = 128 # also the number of captions each image is compared with
stage1_iters = 500 # one pass over the training images is about 47 iterations
max_iters = 3000 # both stages together
learning_rate = 1e-3 # projections and temperature
encoder_lr = 5e-5 # pretrained encoders, stage 2 only
warmup_iters = 100
weight_decay = 0.1
grad_clip = 1.0
seed = 1337
overfit = False # check the code: learn a single fixed batch, without saving anything
device = 'cuda' if torch.cuda.is_available() else 'cpu'
exec(open('configurator.py').read()) # overrides from command line or config file
# -----------------------------------------------------------------------------

torch.manual_seed(seed)
os.makedirs(out_dir, exist_ok=True)
ckpt_path = os.path.join(out_dir, 'ckpt.pt')
# use faster, lower-precision numbers where the GPU supports it
use_amp = 'cuda' in device and torch.cuda.is_bf16_supported()
ctx = torch.amp.autocast('cuda', dtype=torch.bfloat16) if use_amp else nullcontext()

config = CLIPConfig(vision=vision, embed_dim=embed_dim, dropout=dropout)
model = CLIP(config).to(device)
tokenize = get_tokenizer(config)

# the images stay in normal memory, only the current batch goes to the GPU
data = torch.load(os.path.join('data', 'flickr8k', 'flickr8k_256.pt'))
splits = {}
for s, d in data.items():
    ids, mask = tokenize([c for five in d['captions'] for c in five])
    n = len(d['images'])
    splits[s] = (d['images'], ids.view(n, 5, -1).to(device), mask.view(n, 5, -1).to(device)) # (n, 5, T)

def augment(x, size=224, min_zoom=0.6):
    """ cut a random square out of each image, resize it to 224x224 and randomly mirror it """
    B = len(x)
    zoom = min_zoom + (1 - min_zoom) * torch.rand(B, device=x.device) # side of the square, as a share of the image
    shift_x, shift_y = ((2 * torch.rand(B, device=x.device) - 1) * (1 - zoom) for _ in range(2))
    flip = (torch.rand(B, device=x.device) < 0.5).float() * 2 - 1
    zero = torch.zeros_like(zoom)
    theta = torch.stack((torch.stack((zoom * flip, zero, shift_x), 1),
                         torch.stack((zero, zoom, shift_y), 1)), 1) # (B, 2, 3)
    grid = F.affine_grid(theta, (B, 3, size, size), align_corners=False)
    return F.grid_sample(x.float(), grid, mode='bilinear', padding_mode='reflection', align_corners=False)

def get_batch():
    """ different images, each with one of its 5 captions: two captions of the same image
    in one batch would be treated as a mismatch """
    images, ids, mask = splits['train']
    ix = torch.randperm(len(images))[:batch_size]
    pick = torch.randint(5, (batch_size,), device=device)
    rows = ix.to(device)
    return augment(images[ix].to(device)), ids[rows, pick], mask[rows, pick]

@torch.no_grad()
def evaluate(split):
    """ Recall@K in percent: how often a correct match is among the K most similar results """
    model.eval()
    images, ids, mask = splits[split]
    ids, mask = ids.flatten(0, 1), mask.flatten(0, 1)
    with ctx:
        image_emb = torch.cat([model.encode_image(center_crop(x).to(device)) for x in images.split(200)])
        text_emb = torch.cat([model.encode_text(i, m) for i, m in zip(ids.split(500), mask.split(500))])
    model.train()
    sim = text_emb @ image_emb.T # (5n, n)
    n = len(images)
    image_of = torch.arange(n, device=device).repeat_interleave(5) # the image each caption belongs to

    # rank = how many results are more similar than the correct one. For an image, its best caption counts
    correct = sim.gather(1, image_of[:, None])
    rank_t2i = (sim > correct).sum(1)
    best = correct.view(n, 5).max(1).values
    rank_i2t = (sim > best).sum(0)
    recall = {f't2i@{k}': (rank_t2i < k).float().mean().item() * 100 for k in (1, 5, 10)}
    recall |= {f'i2t@{k}': (rank_i2t < k).float().mean().item() * 100 for k in (1, 5, 10)}
    return recall

def show(recall):
    t2i, i2t = ('/'.join(f"{recall[f'{d}@{k}']:.1f}" for k in (1, 5, 10)) for d in ('t2i', 'i2t'))
    return f"Recall@1/5/10 text->image {t2i}, image->text {i2t}"

def get_lr(it, start, peak):
    """ zero before start, then linear warmup and cosine decay to zero """
    if it < start:
        return 0.0
    if it < start + warmup_iters:
        return peak * (it - start + 1) / (warmup_iters + 1)
    ratio = (it - start - warmup_iters) / max(1, max_iters - start - warmup_iters)
    return peak * 0.5 * (1 + math.cos(math.pi * ratio))

# turn fine-tuning on for a moment to find out which encoder weights will be trained in stage 2
model.set_finetune(True)
encoder = [p for m in (model.vision, model.text) for p in m.parameters() if p.requires_grad]
model.set_finetune(False)
head = [model.vision_proj.weight, model.text_proj.weight]
print(f"parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M in total, "
      f"{sum(p.numel() for p in head)/1e6:.2f}M trained in stage 1, "
      f"{sum(p.numel() for p in head + encoder)/1e6:.2f}M in stage 2")

# weight decay only for matrices and convolutions, not for norms, biases or the temperature
optimizer = torch.optim.AdamW([
    {'params': head, 'weight_decay': weight_decay, 'peak': learning_rate, 'start': 0},
    {'params': [model.logit_scale], 'weight_decay': 0.0, 'peak': learning_rate, 'start': 0},
    {'params': [p for p in encoder if p.dim() >= 2], 'weight_decay': weight_decay, 'peak': encoder_lr, 'start': stage1_iters},
    {'params': [p for p in encoder if p.dim() < 2], 'weight_decay': 0.0, 'peak': encoder_lr, 'start': stage1_iters},
])

fixed_batch = get_batch() if overfit else None
best_score = 0.0
model.train()
t0 = time.time()
for it in range(max_iters + 1):
    if not overfit and (it % eval_interval == 0 or it == max_iters or it == stage1_iters):
        recall = evaluate('val')
        score = sum(recall.values()) / len(recall)
        print(f"step {it}: val {show(recall)}", flush=True)
        if it > 0 and score > best_score:
            best_score = score
            torch.save({
                'model': model.state_dict(),
                'config': asdict(config),
                'iter_num': it, 'val_recall': recall,
            }, ckpt_path)
    if it == max_iters:
        break
    if it == stage1_iters:
        print("stage 2: fine-tuning the last part of both encoders", flush=True)
        model.set_finetune(True)

    for group in optimizer.param_groups:
        group['lr'] = get_lr(it, group['start'], group['peak'])
    x, ids, mask = fixed_batch or get_batch()
    with ctx:
        logits, loss = model(x, ids, mask)
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], grad_clip)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    model.logit_scale.data.clamp_(max=math.log(100)) # as in the paper, for stability

    if it % log_interval == 0:
        elapsed = time.time() - t0
        left = elapsed / (it + 1) * (max_iters - it - 1)
        print(f"iter {it}/{max_iters}: loss {loss.item():.4f}, scale {model.logit_scale.exp().item():.1f}, "
              f"elapsed {elapsed:.0f}s, about {left:.0f}s left", flush=True)

if 'cuda' in device:
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
if not overfit:
    # the test images are only used here, once, on the best saved model
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint['model'])
    print(f"best model is from step {checkpoint['iter_num']}: test {show(evaluate('test'))}")
