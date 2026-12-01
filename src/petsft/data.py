"""Oxford-IIIT Pet (37 breeds) through torchvision. Splits: train and validation from the official 'trainval' part, test from the official 'test' part."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .splits import limit_per_class, stratified_split

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def eval_transform():
    return transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def train_transform():
    return transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def _pets(root: str, split: str, transform):
    return datasets.OxfordIIITPet(root=root, split=split, target_types="category", transform=transform, download=True)


class Data:
    """Holds the three splits. 'labels' come from the dataset metadata, so no image is decoded to split."""

    def __init__(self, root: str, val_fraction: float = 0.2, split_seed: int = 123, limit_per_class_n: int | None = None):
        tv_aug = _pets(root, "trainval", train_transform())
        tv_eval = _pets(root, "trainval", eval_transform())
        test = _pets(root, "test", eval_transform())
        self.classes = [c.replace("_", " ") for c in tv_eval.classes]
        tv_labels = np.array(tv_eval._labels)
        train_idx, val_idx = stratified_split(tv_labels, val_fraction, split_seed)
        test_idx = list(range(len(test)))
        if limit_per_class_n:
            train_idx = limit_per_class(tv_labels, train_idx, limit_per_class_n)
            val_idx = limit_per_class(tv_labels, val_idx, max(2, limit_per_class_n // 2))
            test_idx = limit_per_class(np.array(test._labels), test_idx, limit_per_class_n)
        self.train_aug = Subset(tv_aug, train_idx)       # augmented, for training
        self.train_eval = Subset(tv_eval, train_idx)     # same images, no augmentation, for feature extraction and calibration
        self.val = Subset(tv_eval, val_idx)
        self.test = Subset(test, test_idx)
        self.train_labels = tv_labels[train_idx]
        self.val_labels = tv_labels[val_idx]
        self.test_labels = np.array(test._labels)[test_idx]

    def sizes(self) -> dict:
        return {"train": len(self.train_aug), "val": len(self.val), "test": len(self.test), "classes": len(self.classes)}


def loader(ds, batch_size: int = 64, shuffle: bool = False, workers: int = 2) -> DataLoader:
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers, pin_memory=False, drop_last=False)


@torch.no_grad()
def collect_logits(model, dl: DataLoader) -> np.ndarray:
    model.eval()
    out = []
    for x, _ in dl:
        out.append(model(x).float().numpy())
    return np.concatenate(out)
