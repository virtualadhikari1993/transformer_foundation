"""
Train the Vision Transformer in vit.py on 16x16 CIFAR-10 images.
$ python data/cifar10/prepare.py
$ python train_vit.py
Any setting below can be overridden, e.g. python train_vit.py --batch_size=128
"""

import math
import os
import time
from contextlib import nullcontext
from dataclasses import asdict

import torch
from torch.nn import functional as F

from vit import ViT, ViTConfig

# -----------------------------------------------------------------------------
out_dir = 'out-vit'
eval_interval = 500
log_interval = 100
# model
patch_size = 4
n_layer = 6
n_head = 6
n_embd = 192
dropout = 0.1
# training
batch_size = 256
max_iters = 3000 # raise this for better accuracy
learning_rate = 1e-3
min_lr = 1e-5
warmup_iters = 200
weight_decay = 0.05
grad_clip = 1.0
seed = 1337
device = 'cuda' if torch.cuda.is_available() else 'cpu'
exec(open('configurator.py').read()) # overrides from command line or config file
# -----------------------------------------------------------------------------

torch.manual_seed(seed)
os.makedirs(out_dir, exist_ok=True)
ckpt_path = os.path.join(out_dir, 'ckpt.pt')
# use faster, lower-precision numbers where the GPU supports it
use_amp = 'cuda' in device and torch.cuda.is_bf16_supported()
ctx = torch.amp.autocast('cuda', dtype=torch.bfloat16) if use_amp else nullcontext()

# the whole dataset is small enough to keep on the GPU
data = torch.load(os.path.join('data', 'cifar10', 'cifar10_16.pt'))
splits = {s: (data[s][0].to(device), data[s][1].to(device)) for s in ('train', 'val', 'test')}
# average and spread of each colour channel, used to bring pixels to around -2..2
pixels = splits['train'][0].float() / 255
mean = pixels.mean(dim=(0, 2, 3), keepdim=True)
std = pixels.std(dim=(0, 2, 3), keepdim=True)
del pixels

def normalize(images):
    return (images.float() / 255 - mean) / std

def augment(x, max_shift=2):
    """ randomly mirror each image and shift it by up to max_shift pixels, to reduce overfitting """
    B, C, H, W = x.shape
    flip = torch.rand(B, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    # pad the borders, then cut out a randomly placed H x W window for each image
    x = F.pad(x, (max_shift,) * 4, mode='reflect')
    top = torch.randint(0, 2 * max_shift + 1, (B, 1), device=x.device)
    left = torch.randint(0, 2 * max_shift + 1, (B, 1), device=x.device)
    rows = (top + torch.arange(H, device=x.device))[:, None, :, None]  # (B, 1, H, 1)
    cols = (left + torch.arange(W, device=x.device))[:, None, None, :] # (B, 1, 1, W)
    batch = torch.arange(B, device=x.device)[:, None, None, None]
    channel = torch.arange(C, device=x.device)[None, :, None, None]
    return x[batch, channel, rows, cols]

def get_batch():
    images, labels = splits['train']
    ix = torch.randint(len(images), (batch_size,), device=device)
    return augment(normalize(images[ix])), labels[ix]

@torch.no_grad()
def evaluate(split):
    """ average loss and accuracy over a whole split """
    model.eval()
    images, labels = splits[split]
    total_loss, correct = 0.0, 0
    for i in range(0, len(images), 1000):
        x, y = normalize(images[i:i+1000]), labels[i:i+1000]
        with ctx:
            logits, loss = model(x, y)
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(dim=1) == y).sum().item()
    model.train()
    return total_loss / len(images), correct / len(images)

def get_lr(it):
    """ linear warmup, then cosine decay, as in train.py """
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    ratio = (it - warmup_iters) / max(1, max_iters - warmup_iters)
    return min_lr + 0.5 * (1 + math.cos(math.pi * ratio)) * (learning_rate - min_lr)

config = ViTConfig(patch_size=patch_size, n_layer=n_layer, n_head=n_head, n_embd=n_embd, dropout=dropout)
model = ViT(config).to(device)
print(f"number of parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

# weight decay only for the matrices, not for layer norms, biases, [CLS] or position embeddings
decay = [p for n, p in model.named_parameters() if p.dim() == 2]
no_decay = [p for n, p in model.named_parameters() if p.dim() != 2]
optimizer = torch.optim.AdamW([
    {'params': decay, 'weight_decay': weight_decay},
    {'params': no_decay, 'weight_decay': 0.0},
], lr=learning_rate)

best_val_acc = 0.0
t0 = time.time()
for it in range(max_iters + 1):
    if it % eval_interval == 0 or it == max_iters:
        val_loss, val_acc = evaluate('val')
        print(f"step {it}: val loss {val_loss:.4f}, val accuracy {val_acc*100:.2f}%")
        if it > 0 and val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'model': model.state_dict(),
                'config': asdict(config),
                'mean': mean.cpu(), 'std': std.cpu(),
                'classes': data['classes'],
                'iter_num': it, 'val_acc': val_acc,
            }, ckpt_path)
    if it == max_iters:
        break

    for group in optimizer.param_groups:
        group['lr'] = get_lr(it)
    x, y = get_batch()
    with ctx:
        logits, loss = model(x, y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    if it % log_interval == 0:
        acc = (logits.argmax(dim=1) == y).float().mean().item()
        print(f"iter {it}: loss {loss.item():.4f}, batch accuracy {acc*100:.1f}%, elapsed {time.time()-t0:.0f}s")

# the test images are only used here, once, on the best saved model
checkpoint = torch.load(ckpt_path, map_location=device)
model.load_state_dict(checkpoint['model'])
test_loss, test_acc = evaluate('test')
print(f"best model is from step {checkpoint['iter_num']}: test loss {test_loss:.4f}, test accuracy {test_acc*100:.2f}%")
