# Flickr8k

8,000 photos, each with 5 captions written by people. Used by `train_clip.py`.

Run `python data/flickr8k/prepare.py`. It downloads about 1.1 GB and writes `flickr8k_256.pt` (about 1.6 GB) with:

- train: 6,000 images
- val: 1,000 images
- test: 1,000 images

If the download is interrupted, run the script again and it continues where it stopped.
Once `flickr8k_256.pt` exists, the two zip files can be deleted.

Direct downloads, from the mirror in https://github.com/jbrownlee/Datasets:

- https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_Dataset.zip
- https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_text.zip

The photos belong to their Flickr authors. Check the dataset's terms before using them beyond research or study.
