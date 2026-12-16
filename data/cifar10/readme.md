# CIFAR-10 at 16x16

60,000 small colour photos in 10 classes, shrunk from 32x32 to 16x16. Used by `train_vit.py`.

Run `python data/cifar10/prepare.py`. It downloads about 170 MB and writes `cifar10_16.pt` (about 45 MB) with:

- train: 45,000 images
- val: 5,000 images, taken from the original training set
- test: 10,000 images

Source: https://www.cs.toronto.edu/~kriz/cifar.html
(direct download: https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz)
