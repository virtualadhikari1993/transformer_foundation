"""
Download Flickr8k (about 1.1 GB), resize the images to 256x256 and save them with their
captions to flickr8k_256.pt in this directory, using the standard split:
6,000 train, 1,000 val and 1,000 test images, with 5 captions each.
An interrupted download continues where it stopped when this script is run again.
"""
import io
import os
import time
import zipfile
from collections import defaultdict

import numpy as np
import requests
import torch
from PIL import Image

URL = 'https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/'
SIZE = 256
here = os.path.dirname(os.path.abspath(__file__))

def download(name):
    """ download a file into this directory, printing progress every 5% """
    path = os.path.join(here, name)
    if os.path.exists(path):
        print(f"{name}: already downloaded", flush=True)
        return path
    part = path + '.part'
    done = os.path.getsize(part) if os.path.exists(part) else 0
    headers = {'Range': f'bytes={done}-'} if done else {}
    with requests.get(URL + name, headers=headers, stream=True, timeout=60) as r:
        if r.status_code != 416: # 416: the partial file is already complete
            r.raise_for_status()
            if r.status_code != 206: # the server is sending the file from the start
                done = 0
            total = done + int(r.headers['Content-Length'])
            start, t0 = done, time.time()
            next_report = done
            with open(part, 'ab' if done else 'wb') as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    if done >= next_report or done == total:
                        speed = (done - start) / max(time.time() - t0, 1e-6)
                        left = (total - done) / max(speed, 1)
                        bar = '#' * int(20 * done / total)
                        print(f"{name}: [{bar:<20}] {100*done/total:3.0f}%  {done/1e6:.0f}/{total/1e6:.0f} MB, "
                              f"{speed/1e6:.1f} MB/s, {left:.0f}s left", flush=True)
                        next_report = done + total // 20
            assert done == total, "download was cut short, please run again"
    os.replace(part, path)
    return path

text_zip = zipfile.ZipFile(download('Flickr8k_text.zip'))
image_zip = zipfile.ZipFile(download('Flickr8k_Dataset.zip'))

# each line is "<image file>#<caption number>\t<caption>"
captions = defaultdict(list)
for line in text_zip.read('Flickr8k.token.txt').decode('utf-8').splitlines():
    key, caption = line.split('\t')
    captions[key.split('#')[0]].append(caption.strip())

members = {os.path.basename(n): n for n in image_zip.namelist()
           if n.endswith('.jpg') and not n.startswith('__MACOSX')}

def load_image(name):
    """ shrink the short side to 256, then cut out the centre square -> (3, 256, 256) uint8 """
    img = Image.open(io.BytesIO(image_zip.read(members[name]))).convert('RGB')
    w, h = img.size
    scale = SIZE / min(w, h)
    w, h = max(SIZE, round(w * scale)), max(SIZE, round(h * scale))
    img = img.resize((w, h), Image.Resampling.BICUBIC)
    left, top = (w - SIZE) // 2, (h - SIZE) // 2
    img = img.crop((left, top, left + SIZE, top + SIZE))
    return torch.from_numpy(np.array(img)).permute(2, 0, 1)

data = {}
for split, file in (('train', 'trainImages'), ('val', 'devImages'), ('test', 'testImages')):
    names = text_zip.read(f'Flickr_8k.{file}.txt').decode().split()
    images = torch.empty(len(names), 3, SIZE, SIZE, dtype=torch.uint8)
    for i, name in enumerate(names):
        images[i] = load_image(name)
        if (i + 1) % 1000 == 0:
            print(f"resizing {split}: {i+1}/{len(names)}", flush=True)
    data[split] = {'images': images, 'captions': [captions[n] for n in names], 'names': names}
    assert all(len(c) == 5 for c in data[split]['captions'])

path = os.path.join(here, 'flickr8k_256.pt')
torch.save(data, path)
for split, d in data.items():
    print(f"{split}: {tuple(d['images'].shape)}, {sum(map(len, d['captions']))} captions")
print(f"saved to {path}")
