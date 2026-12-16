"""
A small diffusion model (DDPM) that turns random noise into 28x28 handwritten digits.
Paper: "Denoising Diffusion Probabilistic Models", https://arxiv.org/abs/2006.11239
$ python diffusion.py           # train on MNIST, then draw samples
$ python diffusion.py sample    # draw 64 random digits
$ python diffusion.py sample 7  # draw 64 sevens
Pictures and the checkpoint are saved to out-diffusion. B is the batch size in the comments.
"""
import copy, math, os, sys, time
import torch
import torch.nn as nn
from torch.nn import functional as F
from torchvision.datasets import MNIST
from torchvision.utils import save_image

T = 1000            # number of noise steps
NO_LABEL = 10       # labels 0..9 are digits, 10 means "not told which digit"
GUIDANCE = 2.0      # how strongly to push samples towards the requested digit
STEPS, BATCH, LR = 10000, 128, 3e-4
OUT = 'out-diffusion'
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# noise schedule: beta is the share of noise added at each step, and
# alpha_bar[t] is how much of the original digit is left after step t (from almost 1 to almost 0)
beta = torch.linspace(1e-4, 0.02, T, device=device)
alpha = 1 - beta
alpha_bar = alpha.cumprod(0)

class Block(nn.Module):
    """ two convolutions plus a shortcut. emb tells the block the noise step and the digit """
    def __init__(self, c_in, c_out, c_emb):
        super().__init__()
        self.conv1 = nn.Sequential(nn.GroupNorm(8, c_in), nn.SiLU(), nn.Conv2d(c_in, c_out, 3, padding=1))
        self.emb = nn.Linear(c_emb, c_out)
        self.conv2 = nn.Sequential(nn.GroupNorm(8, c_out), nn.SiLU(), nn.Conv2d(c_out, c_out, 3, padding=1))
        self.shortcut = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(x) + self.emb(emb)[:, :, None, None]
        return self.conv2(h) + self.shortcut(x)

class UNet(nn.Module):
    """ noisy images, noise step and digit label -> a guess of the noise in the images """
    def __init__(self, c=64, c_emb=256):
        super().__init__()
        self.c = c
        self.time = nn.Sequential(nn.Linear(c, c_emb), nn.SiLU(), nn.Linear(c_emb, c_emb))
        self.label = nn.Embedding(11, c_emb) # ten digits and NO_LABEL
        self.first = nn.Conv2d(1, c, 3, padding=1)
        self.down1, self.down2 = Block(c, c, c_emb), Block(c, 2 * c, c_emb)
        self.mid1, self.mid2 = Block(2 * c, 4 * c, c_emb), Block(4 * c, 2 * c, c_emb)
        self.up2, self.up1 = Block(4 * c, c, c_emb), Block(2 * c, c, c_emb)
        self.last = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 1, 3, padding=1))

    def forward(self, x, t, label):
        # describe t with sines and cosines of different speeds, then add the digit: this is how the label gets in
        freq = torch.exp(-math.log(10000) * torch.arange(self.c // 2, device=x.device) / (self.c // 2))
        angles = t[:, None] * freq
        emb = self.time(torch.cat((angles.sin(), angles.cos()), 1)) + self.label(label) # (B, 256)
        d1 = self.down1(self.first(x), emb)                                 # (B, 64, 28, 28)
        d2 = self.down2(F.avg_pool2d(d1, 2), emb)                           # (B, 128, 14, 14)
        m = self.mid2(self.mid1(F.avg_pool2d(d2, 2), emb), emb)             # (B, 128, 7, 7)
        u2 = self.up2(torch.cat((F.interpolate(m, scale_factor=2), d2), 1), emb)  # skip from d2: (B, 64, 14, 14)
        u1 = self.up1(torch.cat((F.interpolate(u2, scale_factor=2), d1), 1), emb) # skip from d1: (B, 64, 28, 28)
        return self.last(u1)                                                # (B, 1, 28, 28)

def add_noise(x0, t, noise):
    """ jump straight from clean digits to noise step t """
    ab = alpha_bar[t][:, None, None, None]
    return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

@torch.no_grad()
def sample(model, labels, seed=None, keep=()):
    """ start from pure noise and remove a little of the predicted noise T times.
    Also returns the half-finished images at the steps listed in keep """
    gen = torch.Generator(device)
    gen.manual_seed(seed) if seed is not None else gen.seed()
    randn = lambda: torch.randn(len(labels), 1, 28, 28, device=device, generator=gen)
    x, kept = randn(), []
    for i in reversed(range(T)):
        if i in keep:
            kept.append(x)
        t = torch.full((len(labels),), i, device=device)
        noise = model(x, t, labels)
        if (labels != NO_LABEL).any(): # exaggerate the difference that knowing the digit makes
            free = model(x, t, torch.full_like(labels, NO_LABEL))
            noise = free + GUIDANCE * (noise - free)
        # the finished digit this guess implies, then one small step towards it, plus a bit of fresh noise
        ab, ab_prev = alpha_bar[i], alpha_bar[i - 1] if i > 0 else torch.ones((), device=device)
        x0 = ((x - (1 - ab).sqrt() * noise) / ab.sqrt()).clamp(-1, 1)
        x = (ab_prev.sqrt() * beta[i] * x0 + alpha[i].sqrt() * (1 - ab_prev) * x) / (1 - ab)
        if i > 0:
            x = x + (beta[i] * (1 - ab_prev) / (1 - ab)).sqrt() * randn()
    return x, kept + [x]

def save(images, name, per_row):
    save_image((images.clamp(-1, 1) + 1) / 2, os.path.join(OUT, name), nrow=per_row, pad_value=0.3)
    print(f"saved {os.path.join(OUT, name)}", flush=True)

def train():
    data = MNIST('data/mnist', train=True, download=True)
    images = data.data[:, None].to(device) / 127.5 - 1 # (60000, 1, 28, 28), from -1 (black) to 1 (white)
    labels = data.targets.to(device)
    model = UNet().to(device)
    ema = copy.deepcopy(model).requires_grad_(False) # running average of the weights: gives cleaner samples
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    print(f"number of parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    digits, progress, t0 = torch.arange(10, device=device), [], time.time()
    for step in range(1, STEPS + 1):
        ix = torch.randint(len(images), (BATCH,), device=device)
        x0, label = images[ix], labels[ix]
        label = torch.where(torch.rand(BATCH, device=device) < 0.1, NO_LABEL, label) # sometimes hide the digit
        t = torch.randint(T, (BATCH,), device=device)
        noise = torch.randn_like(x0)
        loss = F.mse_loss(model(add_noise(x0, t, noise), t, label), noise) # how wrong was the guess?
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        for e, p in zip(ema.parameters(), model.parameters()):
            e.lerp_(p.detach(), 1 - min(0.999, step / (step + 10)))
        if step == 1 or step % 500 == 0:
            elapsed = time.time() - t0
            print(f"step {step}/{STEPS}: loss {loss.item():.4f}, elapsed {elapsed:.0f}s, "
                  f"about {elapsed / step * (STEPS - step):.0f}s left", flush=True)
        if step in (STEPS // 50, STEPS // 10, STEPS // 2, STEPS):
            progress.append(sample(ema, digits, seed=0)[0])
            save(torch.cat(progress), 'progress.png', per_row=10) # one row per point in training
            torch.save(ema.state_dict(), os.path.join(OUT, 'ckpt.pt'))
    return ema

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1:2] == ['sample']:
        model = UNet().to(device)
        model.load_state_dict(torch.load(os.path.join(OUT, 'ckpt.pt'), map_location=device))
        digit = int(sys.argv[2]) if len(sys.argv) > 2 else NO_LABEL
        assert 0 <= digit <= 9 or len(sys.argv) == 2, "the digit must be from 0 to 9"
        name = 'samples.png' if digit == NO_LABEL else f'samples_{digit}.png'
        save(sample(model, torch.full((64,), digit, device=device))[0], name, per_row=8)
    else:
        model = train()
        save(sample(model, torch.full((64,), NO_LABEL, device=device))[0], 'samples.png', per_row=8)
        save(sample(model, torch.arange(10, device=device).repeat(8))[0], 'digits.png', per_row=10)
        kept = sample(model, torch.arange(10, device=device), keep=(999, 600, 400, 300, 200, 100, 50))[1]
        save(torch.stack(kept, 1).flatten(0, 1), 'denoising.png', per_row=len(kept)) # one row per digit
