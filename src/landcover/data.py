"""EuroSAT: 27,000 Sentinel-2 RGB images (64x64 px) in 10 land cover classes."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

CLASSES = (
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
)
LABELS_FR = {
    "AnnualCrop": "Cultures annuelles",
    "Forest": "Forêt",
    "HerbaceousVegetation": "Végétation herbacée",
    "Highway": "Autoroute",
    "Industrial": "Zone industrielle",
    "Pasture": "Pâturage",
    "PermanentCrop": "Cultures permanentes",
    "Residential": "Zone résidentielle",
    "River": "Rivière",
    "SeaLake": "Mer ou lac",
}

# ImageNet statistics: the pretrained backbone expects inputs normalised this way.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IMAGE_SIZE = 64


class RandomRotate90:
    """Seen from above, a field rotated by 90° is still a field."""

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        return torch.rot90(image, k=random.randint(0, 3), dims=(1, 2))


def train_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            RandomRotate90(),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.Normalize(MEAN, STD),
        ]
    )


def eval_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )


def stratified_split(
    targets: Sequence[int], val: float = 0.1, test: float = 0.2, seed: int = 42
) -> tuple[list[int], list[int], list[int]]:
    """Split indices so that every class keeps the same proportions in each part."""
    by_class: dict[int, list[int]] = defaultdict(list)
    for index, target in enumerate(targets):
        by_class[target].append(index)
    rng = random.Random(seed)
    train, validation, testing = [], [], []
    for indices in by_class.values():
        rng.shuffle(indices)
        n_test, n_val = round(len(indices) * test), round(len(indices) * val)
        testing += indices[:n_test]
        validation += indices[n_test : n_test + n_val]
        train += indices[n_test + n_val :]
    return sorted(train), sorted(validation), sorted(testing)


class _Transformed(Dataset):
    """A subset with its own transform (train and eval need different ones)."""

    def __init__(self, base: Dataset, indices: list[int], transform) -> None:
        self.subset = Subset(base, indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.subset)

    def __getitem__(self, index: int):
        image, target = self.subset[index]
        return self.transform(image), target


def eurosat_loaders(root: str, batch_size: int = 128, workers: int = 2, seed: int = 42):
    base = datasets.EuroSAT(root=root, download=True)
    train_idx, val_idx, test_idx = stratified_split(base.targets, seed=seed)
    make = lambda idx, tf, shuffle: DataLoader(  # noqa: E731
        _Transformed(base, idx, tf),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        persistent_workers=workers > 0,
    )
    return (
        make(train_idx, train_transform(), True),
        make(val_idx, eval_transform(), False),
        make(test_idx, eval_transform(), False),
    )
