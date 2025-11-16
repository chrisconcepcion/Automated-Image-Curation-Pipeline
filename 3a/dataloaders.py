# Purpose:
# - Load CIFAR-10 images from flat folders using CSV files that map id -> label.
# - Build PyTorch Datasets and DataLoaders for train and validation.
# - Apply simple 32x32 transforms (crop/flip/normalize) that are standard for CIFAR-10.

import os
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# These are the standard mean and std for CIFAR-10 images.
# We use them to normalize images so the model trains better.
CIFAR10_MEAN = [0.4914, 0.4822, 0.4465]
CIFAR10_STD  = [0.2023, 0.1994, 0.2010]


class Cifar10CsvDataset(Dataset):
    """
    What this class does (in simple words):
    - Reads a CSV file that has two columns: id, label.
    - Uses 'id' to open the image file <id>.png from a folder you give it.
    - Converts the image to RGB and applies any transform you pass in.
    - Turns the label string into an integer using a mapping (class_to_idx).
    """

    def __init__(self, root_dir, csv_path, transform=None, class_to_idx=None):
        # root_dir: folder with images, for example "data/clean/train"
        # csv_path: CSV that has columns 'id' and 'label'
        # transform: torchvision transforms to run on the image (like crop/flip/normalize)
        # class_to_idx: a dict like {'airplane':0, 'automobile':1, ...}. If None, we build it.
        self.root_dir = root_dir
        self.df = pd.read_csv(csv_path)
        self.transform = transform

        # If no mapping is given, we build one from the labels in this CSV.
        # We sort labels so the order is stable and repeatable.
        if class_to_idx is None:
            classes = sorted(self.df['label'].unique().tolist())
            self.class_to_idx = {c: i for i, c in enumerate(classes)}
        else:
            self.class_to_idx = class_to_idx

    def __len__(self):
        # Return how many rows (images) are in the CSV.
        return len(self.df)

    def __getitem__(self, idx):
        # Read 1 row from the CSV using the index.
        row = self.df.iloc[idx]

        # The CSV has an 'id' column. The image filename is "<id>.png".
        img_id = str(row['id'])
        label_str = row['label']

        # Build the full path to the image file.
        img_path = os.path.join(self.root_dir, f"{img_id}.png")

        # Open the image. Convert to RGB to be safe (3 channels).
        img = Image.open(img_path).convert("RGB")

        # If we have transforms (like crop/flip/normalize), apply them here.
        if self.transform:
            img = self.transform(img)

        # Turn the label string into an integer using the mapping.
        y = self.class_to_idx[label_str]

        # Return image tensor and label integer.
        return img, y


def get_transforms_32():
    """
    What this does:
    - Returns two sets of transforms: one for training and one for validation.
    - Train transforms include small random changes (crop and flip) to help generalization.
    - Both train and val transforms convert to tensor and normalize with CIFAR-10 stats.
    """
    train_tfms = transforms.Compose([
        # Pad by 4 and randomly crop back to 32x32 (standard CIFAR trick).
        transforms.RandomCrop(32, padding=4),
        # Randomly flip left-right. Helps the model see variations.
        transforms.RandomHorizontalFlip(),
        # Turn PIL image into a PyTorch tensor (C x H x W) with values in [0,1].
        transforms.ToTensor(),
        # Normalize using CIFAR-10 mean and std (per channel).
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    val_tfms = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    return train_tfms, val_tfms


def get_loaders(
    img_root="data/clean/train",
    train_csv="data/reports/train_split_clean.csv",
    val_csv="data/reports/val_split_clean.csv",
    batch_train=128,
    batch_val=256,
    num_workers=4,
    pin_memory=True,
):
    """
    What this does:
    - Builds train and validation DataLoaders from cleaned image folders and cleaned split CSVs.
    - Keeps a stable label-to-index mapping from the train split.
    - Returns (train_loader, val_loader, class_to_idx dict).
    How to use:
    - Point img_root to the folder with your cleaned train images.
    - Point CSV paths to your split files.
    """

    # Get the transform sets for training (with crop/flip) and validation (no augmentation).
    train_tfms, val_tfms = get_transforms_32()

    # Read the train CSV to build a stable class mapping (label string -> integer id).
    tmp = pd.read_csv(train_csv)
    classes = sorted(tmp['label'].unique().tolist())
    class_to_idx = {c: i for i, c in enumerate(classes)}

    # Create Dataset objects for train and val using the same class mapping.
    train_ds = Cifar10CsvDataset(img_root, train_csv, transform=train_tfms, class_to_idx=class_to_idx)
    val_ds   = Cifar10CsvDataset(img_root, val_csv,   transform=val_tfms,   class_to_idx=class_to_idx)

    # Wrap datasets in DataLoaders to get batches.
    # shuffle=True for train (to mix data), False for val (order does not matter).
    train_loader = DataLoader(train_ds, batch_size=batch_train, shuffle=True,
                              num_workers=num_workers, pin_memory=pin_memory)
    val_loader   = DataLoader(val_ds,   batch_size=batch_val,   shuffle=False,
                              num_workers=num_workers, pin_memory=pin_memory)

    return train_loader, val_loader, class_to_idx


if __name__ == "__main__":
    # Simple self-test:
    # This code tries to build loaders and print one batch shape.
    # Change the paths below if your folders/CSVs are different.
    tl, vl, c2i = get_loaders(
        img_root="data/clean/train",
        train_csv="data/reports/train_split_clean.csv",
        val_csv="data/reports/val_split_clean.csv",
        batch_train=8,
        batch_val=8
    )
    xb, yb = next(iter(tl))
    print("Train batch shapes:", xb.shape, yb.shape)  # expected [8, 3, 32, 32], [8]
    print("Num classes:", len(c2i))
