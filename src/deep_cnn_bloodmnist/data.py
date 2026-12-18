"""Standard loading of the BloodMNIST dataset.

Usage in a notebook or script:

    from deep_cnn_bloodmnist.data import load_dataloaders

    train_loader, val_loader, test_loader = load_dataloaders(batch_size=128)
"""

from pathlib import Path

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
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=rotation_degrees, fill=fill),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1), fill=fill),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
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
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader
