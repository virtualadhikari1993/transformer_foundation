"""
Show the trained Vision Transformer's predictions for random test images.
The images are drawn in the terminal, which needs colour support (VS Code's terminal has it).
$ python predict_vit.py
$ python predict_vit.py --num_images=10 --seed=1
"""

import os

import torch
from torch.nn import functional as F

from vit import ViT, ViTConfig

# -----------------------------------------------------------------------------
out_dir = 'out-vit'
num_images = 5
seed = 1337 # change this to see different images
draw = True # draw the images in the terminal
device = 'cuda' if torch.cuda.is_available() else 'cpu'
exec(open('configurator.py').read()) # overrides from command line or config file
# -----------------------------------------------------------------------------

checkpoint = torch.load(os.path.join(out_dir, 'ckpt.pt'), map_location=device)
model = ViT(ViTConfig(**checkpoint['config'])).to(device)
model.load_state_dict(checkpoint['model'])
model.eval()
classes = checkpoint['classes']

images, labels = torch.load(os.path.join('data', 'cifar10', 'cifar10_16.pt'))['test']
ix = torch.randperm(len(images), generator=torch.Generator().manual_seed(seed))[:num_images]
images, labels = images[ix], labels[ix]

with torch.no_grad():
    x = (images.to(device).float() / 255 - checkpoint['mean']) / checkpoint['std']
    logits, _ = model(x)
    probs = F.softmax(logits, dim=1).cpu()

for image, label, p in zip(images, labels, probs):
    if draw:
        for row in image.permute(1, 2, 0).tolist(): # (3, 16, 16) -> (16, 16, 3)
            print(''.join(f"\x1b[48;2;{r};{g};{b}m  " for r, g, b in row) + "\x1b[0m")
    top_p, top_i = p.topk(3)
    guesses = ', '.join(f"{classes[i]} {q*100:.0f}%" for q, i in zip(top_p.tolist(), top_i.tolist()))
    result = 'correct' if top_i[0] == label else 'WRONG'
    print(f"actual: {classes[label]} | predicted: {guesses} | {result}\n")
