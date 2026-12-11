"""Standard loading of the BloodMNIST dataset.

Usage in a notebook or script:

    from deep_cnn_bloodmnist.data import load_dataloaders

    train_loader, val_loader, test_loader = load_dataloaders(batch_size=128)
"""

from pathlib import Path

from medmnist import BloodMNIST
from torch.utils.data import DataLoader
from torchvision import transforms

# Project root (src/deep_cnn_bloodmnist/data.py -> root), data/ folder next to it
DATA_ROOT = Path(__file__).resolve().parents[2] / "data"

CLASS_NAMES = [
    "basophil",
    "eosinophil",
    "erythroblast",
    "immature granulocyte",
    "lymphocyte",
    "monocyte",
    "neutrophil",
    "platelet",
]


def train_transform() -> transforms.Compose:
    """Transforms with data augmentation, reserved for the train split."""
    return transforms.Compose(
        [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
        ]
    )


def eval_transform() -> transforms.Compose:
    """Transforms without augmentation, for the val and test splits."""
    return transforms.Compose([transforms.ToTensor()])


def load_datasets(
    root: str | Path = DATA_ROOT,
    augment: bool = False,
) -> tuple[BloodMNIST, BloodMNIST, BloodMNIST]:
    """Load the three BloodMNIST splits.

    Labels are flattened from (N, 1) to (N,) as expected by CrossEntropyLoss.
    Augmentation is applied to the train split only if `augment=True`.
    """
    root = str(root)
    train_tf = train_transform() if augment else eval_transform()

    train_dataset = BloodMNIST(split="train", transform=train_tf, download=True, root=root)
    val_dataset = BloodMNIST(split="val", transform=eval_transform(), download=True, root=root)
    test_dataset = BloodMNIST(split="test", transform=eval_transform(), download=True, root=root)

    for ds in (train_dataset, val_dataset, test_dataset):
        ds.labels = ds.labels.flatten()

    return train_dataset, val_dataset, test_dataset


def load_dataloaders(
    batch_size: int = 128,
    root: str | Path = DATA_ROOT,
    augment: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Load BloodMNIST and return (train_loader, val_loader, test_loader)."""
    train_dataset, val_dataset, test_dataset = load_datasets(root=root, augment=augment)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader
