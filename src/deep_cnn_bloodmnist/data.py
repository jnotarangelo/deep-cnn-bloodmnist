"""Standard loading of the BloodMNIST dataset.

Usage in a notebook or script:

    from deep_cnn_bloodmnist.data import load_dataloaders

    train_loader, val_loader, test_loader = load_dataloaders(batch_size=128)
"""

from pathlib import Path

import numpy as np
import torch
from medmnist import BloodMNIST
from torch.utils.data import DataLoader
from torchvision import transforms

from deep_cnn_bloodmnist.utils import set_seed

# Project root (src/deep_cnn_bloodmnist/data.py -> root), data/ folder next to it
DATA_ROOT = Path(__file__).resolve().parents[2] / "data"

CLASS_NAMES = [
    "basophil",
    "eosinophil",
    "erythroblast",
    "immature granulocytes",
    "lymphocyte",
    "monocyte",
    "neutrophil",
    "platelet",
]


def train_transform(fill: float=0.0, rotation_degrees=15, preprocess=None) -> transforms.Compose:
    """Transforms with data augmentation, reserved for the train split.
    Preprocess is applied if required for transfer learning.
    """

    tf = [
        transforms.ToTensor(),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=rotation_degrees, fill=fill),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1), fill=fill),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
    ]
    if preprocess is not None:
        tf.append(preprocess)  # model preprocessing LAST (after ToTensor)
    return transforms.Compose(tf)


def eval_transform(preprocess=None) -> transforms.Compose:
    """Transforms without augmentation, for the val and test splits.
    Preprocess is applied if required for transfer learning.
    """
    tf = [transforms.ToTensor()]
    if preprocess is not None:
        tf.append(preprocess)
    return transforms.Compose(tf)


def load_datasets(
    root: str | Path = DATA_ROOT,
    augment: bool = False,
    fill = 0,
    rotation_degrees = 15,
    preprocess = None,
) -> tuple[BloodMNIST, BloodMNIST, BloodMNIST]:
    """Load the three BloodMNIST splits.

    Labels are flattened from (N, 1) to (N,) as expected by CrossEntropyLoss.
    Augmentation is applied to the train split only if `augment=True`.
    preprocess: optional callable appended last in every split's transform,
    e.g. weights.transforms() of a pretrained model.
    """
    root = str(root)
    train_tf = train_transform(fill, rotation_degrees, preprocess) if augment else eval_transform(preprocess)
    eval_tf = eval_transform(preprocess)
    test_tf = eval_transform(preprocess)

    train_dataset = BloodMNIST(split="train", transform=train_tf, download=True, root=root)
    val_dataset = BloodMNIST(split="val", transform=eval_tf, download=True, root=root)
    test_dataset = BloodMNIST(split="test", transform=test_tf, download=True, root=root)

    for ds in (train_dataset, val_dataset, test_dataset):
        ds.labels = ds.labels.flatten()

    return train_dataset, val_dataset, test_dataset


def load_dataloaders(
    batch_size: int = 128,
    root: str | Path = DATA_ROOT,
    augment: bool = False,
    fill = 0,
    rotation_degrees = 15,
    preprocess = None,
    num_workers: int = 0,
    prefetch_factor = None,
    persistent_workers=False,
    seed: int | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Load BloodMNIST and return (train_loader, val_loader, test_loader).
    preprocess: optional callable appended last in every split's transform,
    e.g. weights.transforms() of a pretrained model.
    seed: if set, fixes the global RNG (via set_seed, so augmentations are
    reproducible too) and gives the shuffled train loader its own seeded
    generator, independent of the global RNG state.
    """
    if seed is not None:
        set_seed(seed)
        generator = torch.Generator().manual_seed(seed)
    else:
        generator = None
    train_dataset, val_dataset, test_dataset = load_datasets(root=root, augment=augment, fill=fill, rotation_degrees=rotation_degrees, preprocess=preprocess)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=generator, num_workers=num_workers,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        persistent_workers=persistent_workers and num_workers > 0,)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        persistent_workers=persistent_workers and num_workers > 0,)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader

def estimate_background_fill(root=DATA_ROOT, border=3) -> tuple[float, float, float]:
    """Median per channel of the border pixels (a `border`-px band around each image)
    over all the training set images -> background color in [0,1], to use as `fill=`
    in the geometric transforms, so that corners uncovered by rotation/translation
    are filled with the light background color instead of black."""
    raw = BloodMNIST(split="train", transform=None, download=True, root=str(root))
    pixels = []
    for i in range(len(raw)):
        img = np.asarray(raw[i][0])                     # (28,28,3) uint8
        b = border
        pixels.append(np.concatenate([img[:b].reshape(-1, 3), img[-b:].reshape(-1, 3),
                                      img[:, :b].reshape(-1, 3), img[:, -b:].reshape(-1, 3)]))
    med = np.median(np.concatenate(pixels), axis=0) / 255.0
    return tuple(med.round(4))