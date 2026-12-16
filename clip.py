"""
A small CLIP: a pretrained image encoder and a pretrained text encoder, trained so that
an image and its caption end up close together in one shared space.
Paper: "Learning Transferable Visual Models From Natural Language Supervision", https://arxiv.org/abs/2103.00020

Shapes in the comments are for the default config. B is the batch size, T the caption length in tokens.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F
import torchvision
from transformers import AutoConfig, AutoModel, AutoTokenizer

@dataclass
class CLIPConfig:
    vision: str = 'resnet18' # or 'resnet50': stronger, but slower and needs more memory
    text: str = 'sentence-transformers/all-MiniLM-L6-v2'
    embed_dim: int = 256 # size of the shared space
    dropout: float = 0.1
    max_tokens: int = 40 # longer captions are cut off

class CLIP(nn.Module):

    def __init__(self, config, pretrained=True):
        """ pretrained=False skips loading the encoder weights, for when a checkpoint will replace them """
        super().__init__()
        self.config = config

        self.vision = torchvision.models.get_model(config.vision, weights='DEFAULT' if pretrained else None)
        vision_dim = self.vision.fc.in_features # 512
        self.vision.fc = nn.Identity() # drop the ImageNet classifier, keep the features before it

        if pretrained:
            self.text = AutoModel.from_pretrained(config.text, dtype=torch.float32)
        else:
            self.text = AutoModel.from_config(AutoConfig.from_pretrained(config.text))
        text_dim = self.text.config.hidden_size # 384

        self.drop = nn.Dropout(config.dropout)
        self.vision_proj = nn.Linear(vision_dim, config.embed_dim, bias=False)
        self.text_proj = nn.Linear(text_dim, config.embed_dim, bias=False)
        # learned temperature, stored as a log so that the scale stays positive. Starts at 1/0.07, as in the paper
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

        # the average and spread of ImageNet's colour channels, which the ResNet was trained with
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.set_finetune(False)

    def set_finetune(self, on):
        """ off: only the projections and temperature learn. on: also the last part of each encoder """
        self.finetune = on
        self.vision.requires_grad_(False)
        self.text.requires_grad_(False)
        self.vision.layer4.requires_grad_(on)
        for layer in self.text.encoder.layer[-2:]:
            layer.requires_grad_(on)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        self.vision.eval() # keep the ImageNet BatchNorm statistics: our batches are too small to replace them
        self.text.train(mode and self.finetune) # no dropout while the text encoder is frozen
        return self

    def encode_image(self, images):
        """ images: (B, 3, 224, 224) with values 0..255 -> (B, 256) vectors of length 1 """
        x = (images.float() / 255 - self.mean) / self.std
        x = self.vision(x)                     # (B, 512)
        x = self.vision_proj(self.drop(x))     # (B, 256)
        return F.normalize(x.float(), dim=-1)

    def encode_text(self, ids, mask):
        """ ids, mask: (B, T), where mask is 0 for padding -> (B, 256) vectors of length 1 """
        x = self.text(input_ids=ids, attention_mask=mask).last_hidden_state # (B, T, 384)
        m = mask.unsqueeze(-1).to(x.dtype)     # (B, T, 1)
        x = (x * m).sum(1) / m.sum(1)          # (B, 384): average over the real tokens
        x = self.text_proj(self.drop(x))       # (B, 256)
        return F.normalize(x.float(), dim=-1)

    def forward(self, images, ids, mask):
        """ caption i must describe image i, and no other image in the batch """
        image_emb = self.encode_image(images)
        text_emb = self.encode_text(ids, mask)
        # similarity of every image (rows) to every caption (columns)
        logits = self.logit_scale.exp() * image_emb @ text_emb.T # (B, B)
        # the matching pairs are on the diagonal
        targets = torch.arange(len(images), device=images.device)
        loss_image = F.cross_entropy(logits, targets)   # pick the right caption for each image
        loss_text = F.cross_entropy(logits.T, targets)  # pick the right image for each caption
        return logits, (loss_image + loss_text) / 2

def get_tokenizer(config):
    """ returns a function: list of N strings -> ids (N, T), mask (N, T) """
    tok = AutoTokenizer.from_pretrained(config.text)
    def tokenize(texts):
        out = tok(texts, padding=True, truncation=True, max_length=config.max_tokens, return_tensors='pt')
        return out['input_ids'], out['attention_mask']
    return tokenize

def center_crop(images, size=224):
    top, left = (images.size(-2) - size) // 2, (images.size(-1) - size) // 2
    return images[..., top:top + size, left:left + size]
