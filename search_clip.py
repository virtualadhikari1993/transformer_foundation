"""
Search the Flickr8k test images with a text query, using the model trained by train_clip.py.
The best matches are saved as one picture, best first.
$ python search_clip.py --query="a dog running on the beach"
$ python search_clip.py --query="children playing football" --top_k=12 --split=train
"""

import os

import torch
from PIL import Image, ImageDraw

from clip import CLIP, CLIPConfig, center_crop, get_tokenizer

# -----------------------------------------------------------------------------
out_dir = 'out-clip'
query = 'a dog running on the beach'
split = 'test' # 'test' and 'val' were not trained on
top_k = 8
out_file = '' # empty: out_dir/search.png
device = 'cuda' if torch.cuda.is_available() else 'cpu'
exec(open('configurator.py').read()) # overrides from command line or config file
# -----------------------------------------------------------------------------

checkpoint = torch.load(os.path.join(out_dir, 'ckpt.pt'), map_location=device)
config = CLIPConfig(**checkpoint['config'])
model = CLIP(config, pretrained=False).to(device)
model.load_state_dict(checkpoint['model'])
model.eval()

data = torch.load(os.path.join('data', 'flickr8k', 'flickr8k_256.pt'), mmap=True)[split]
images = data['images']
with torch.no_grad():
    image_emb = torch.cat([model.encode_image(center_crop(x).to(device)) for x in images.split(200)]) # (n, 256)
    ids, mask = get_tokenizer(config)([query])
    text_emb = model.encode_text(ids.to(device), mask.to(device)) # (1, 256)
scores, best = (image_emb @ text_emb[0]).topk(min(top_k, len(images)))

print(f'results for "{query}" in {len(images)} {split} images:')
columns, cell, bar = 4, images.size(-1), 22
rows = -(-len(best) // columns) # rounded up
sheet = Image.new('RGB', (columns * cell, rows * (cell + bar) + bar), 'white')
draw = ImageDraw.Draw(sheet)
draw.text((6, 5), f'query: {query}', fill='black')
for i, (score, ix) in enumerate(zip(scores.tolist(), best.tolist())):
    print(f"{i+1:2d}. similarity {score:.3f}  {data['names'][ix]}  one caption: {data['captions'][ix][0]}")
    left, top = i % columns * cell, i // columns * (cell + bar) + bar
    sheet.paste(Image.fromarray(images[ix].permute(1, 2, 0).numpy()), (left, top))
    draw.text((left + 6, top + cell + 5), f'{i+1}. similarity {score:.3f}', fill='black')
path = out_file or os.path.join(out_dir, 'search.png')
sheet.save(path)
print(f"saved to {path}")
