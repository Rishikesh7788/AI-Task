# Run in a notebook cell. Requires: pip install tensorflow-datasets pillow
import os, math, random, shutil, zipfile
from pathlib import Path

import tensorflow_datasets as tfds
from PIL import Image
import numpy as np

random.seed(42)

# Parameters
OUT_BASE = Path('/mnt/data/dagtaste_dataset')   # output dataset folder (matches previous Task5 code)
ZIP_PATH = Path('/mnt/data/dagtaste_dataset.zip')
SPLIT_RATIOS = (0.8, 0.1, 0.1)  # train, val, test

# Clean previous
if OUT_BASE.exists():
    print("Removing existing folder:", OUT_BASE)
    shutil.rmtree(OUT_BASE)
OUT_BASE.mkdir(parents=True, exist_ok=True)

# Download Oxford-IIIT Pet from TensorFlow Datasets
print("Downloading Oxford-IIIT Pet dataset via tensorflow_datasets...")
ds, ds_info = tfds.load('oxford_iiit_pet', split='train', shuffle_files=True, with_info=True, as_supervised=False)
print("Dataset info:", ds_info)

# Collect examples into memory indexes: image and label_name
examples = []
for ex in tfds.as_numpy(ds):
    # ex['image'] is a numpy array HxWx3, ex['label'] is an integer, ex['label_text'] is bytes
    img = ex['image']
    label_text = ex['label_text'].decode('utf-8') if isinstance(ex['label_text'], (bytes, bytearray)) else ex['label_text']
    examples.append((img, label_text))

print("Total examples downloaded:", len(examples))

# Shuffle (tfds already shuffled, but ensure reproducibility)
random.shuffle(examples)

# Split indices for train, val, test
n = len(examples)
n_train = int(n * SPLIT_RATIOS[0])
n_val = int(n * SPLIT_RATIOS[1])
n_test = n - n_train - n_val

splits = {
    'train': examples[:n_train],
    'val': examples[n_train:n_train+n_val],
    'test': examples[n_train+n_val:]
}
print(f"Split counts -> train: {len(splits['train'])}, val: {len(splits['val'])}, test: {len(splits['test'])}")

# Save images into folder structure: OUT_BASE/{train,val,test}/{class_name}/image_####.jpg
def save_split_images(split_name, data_list):
    out_split = OUT_BASE / split_name
    out_split.mkdir(parents=True, exist_ok=True)
    counters = {}
    for i, (img_arr, label) in enumerate(data_list):
        class_dir = out_split / label
        class_dir.mkdir(parents=True, exist_ok=True)
        # Ensure consistent file extension and convert if necessary
        img = Image.fromarray(img_arr.astype('uint8'))
        # create filename safe
        cnt = counters.get(label, 0) + 1
        counters[label] = cnt
        fname = class_dir / f'{label}_{cnt:04d}.jpg'
        # Save as JPEG with reasonable quality
        img.save(fname, format='JPEG', quality=90)

for split_name, items in splits.items():
    print("Saving split:", split_name)
    save_split_images(split_name, items)

# Quick sanity: list classes and counts in train
print("Classes and sample counts (train):")
for c in sorted((OUT_BASE/'train').iterdir()):
    print(c.name, len(list(c.iterdir())))

# Create a ZIP of the whole dataset folder
print("Creating ZIP:", ZIP_PATH)
with zipfile.ZipFile(ZIP_PATH, 'w', zipfile.ZIP_DEFLATED) as zf:
    for root, dirs, files in os.walk(OUT_BASE):
        for file in files:
            full = os.path.join(root, file)
            arcname = os.path.relpath(full, OUT_BASE)
            zf.write(full, arcname)
print("Saved zip to:", ZIP_PATH)
