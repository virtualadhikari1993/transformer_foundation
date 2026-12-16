"""
Download CIFAR-10, shrink the images from 32x32 to 16x16 and save them, split into
45,000 train, 5,000 val and 10,000 test images, to cifar10_16.pt in this directory.
"""
import hashlib
import io
import os
import tarfile

import numpy as np
import requests
import torch

URL = 'https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz'
MD5 = 'c32a1d4ab5d03f1284b67883e8d87530'

print("downloading CIFAR-10 (about 170 MB)...")
response = requests.get(URL, timeout=60)
response.raise_for_status()
assert hashlib.md5(response.content).hexdigest() == MD5, "download is corrupted, please run again"

with tarfile.open(fileobj=io.BytesIO(response.content), mode='r:gz') as tar:
    read = lambda name: tar.extractfile('cifar-10-batches-bin/' + name).read()
    train_raw = b''.join(read(f'data_batch_{i}.bin') for i in range(1, 6))
    test_raw = read('test_batch.bin')
    classes = read('batches.meta.txt').decode().split()

def parse(raw):
    # each record is 1 label byte followed by 3 * 32 * 32 pixel bytes
    records = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 1 + 3 * 32 * 32)
    labels = torch.from_numpy(records[:, 0].astype(np.int64))
    images = records[:, 1:].reshape(-1, 3, 32, 32).astype(np.float32)
    # shrink: average every 2x2 square of pixels into one pixel
    images = images.reshape(-1, 3, 16, 2, 16, 2).mean(axis=(3, 5))
    return torch.from_numpy(images.round().astype(np.uint8)), labels

images, labels = parse(train_raw)
test_images, test_labels = parse(test_raw)
order = torch.randperm(len(images), generator=torch.Generator().manual_seed(1337))
train, val = order[:45000], order[45000:]

data = {
    'classes': classes,
    'train': (images[train], labels[train]),
    'val': (images[val], labels[val]),
    'test': (test_images, test_labels),
}
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cifar10_16.pt')
torch.save(data, path)

for split in ('train', 'val', 'test'):
    print(f"{split}: {tuple(data[split][0].shape)}")
print(f"classes: {', '.join(classes)}")
print(f"saved to {path}")
