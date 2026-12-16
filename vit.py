"""
A small Vision Transformer (ViT) that reuses the transformer Block from model.py.
Paper: "An Image is Worth 16x16 Words", https://arxiv.org/abs/2010.11929

Shapes in the comments are for the default config: 16x16 images, 4x4 patches.
B is the batch size.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F

from model import Block, LayerNorm

@dataclass
class ViTConfig:
    image_size: int = 16
    patch_size: int = 4
    n_channels: int = 3 # red, green, blue
    n_classes: int = 10
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 192
    dropout: float = 0.1
    bias: bool = False
    causal: bool = False # every patch can look at every other patch

    @property
    def n_patches(self):
        return (self.image_size // self.patch_size) ** 2 # 16

    @property
    def block_size(self):
        return self.n_patches + 1 # 17: the patches plus [CLS]

class ViT(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.image_size % config.patch_size == 0
        self.config = config
        patch_dim = config.n_channels * config.patch_size ** 2 # 3 * 4 * 4 = 48

        self.patch_proj = nn.Linear(patch_dim, config.n_embd) # replaces GPT's token embedding table
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.n_embd))
        self.pos_emb = nn.Parameter(torch.zeros(1, config.block_size, config.n_embd))
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = LayerNorm(config.n_embd, bias=config.bias)
        self.head = nn.Linear(config.n_embd, config.n_classes) # replaces GPT's lm_head

        # same initialization scheme as GPT
        self.apply(self._init_weights)
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.pos_emb, std=0.02)
        for name, p in self.named_parameters():
            if name.endswith('c_proj.weight'):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def patchify(self, images):
        """ cut images into a sequence of flat patches, left to right, top to bottom """
        B, C, H, W = images.shape # (B, 3, 16, 16)
        P = self.config.patch_size
        x = images.view(B, C, H // P, P, W // P, P) # (B, 3, 4, 4, 4, 4): split height and width into patches
        x = x.permute(0, 2, 4, 1, 3, 5)             # (B, 4, 4, 3, 4, 4): patch row, patch column, then its pixels
        return x.reshape(B, -1, C * P * P)          # (B, 16, 48)

    def forward(self, images, targets=None):
        B = images.size(0)
        x = self.patch_proj(self.patchify(images)) # (B, 16, 48) -> (B, 16, 192)
        cls = self.cls_token.expand(B, -1, -1)     # (B, 1, 192): the same learned vector for every image
        x = torch.cat((cls, x), dim=1)             # (B, 17, 192)
        x = self.drop(x + self.pos_emb)            # (B, 17, 192)
        for block in self.blocks:
            x = block(x)                           # (B, 17, 192)
        x = self.ln_f(x)
        logits = self.head(x[:, 0])                # (B, 192) from [CLS] only -> (B, 10)

        loss = F.cross_entropy(logits, targets) if targets is not None else None
        return logits, loss
