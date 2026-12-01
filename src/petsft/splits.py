"""Deterministic, stratified splits and small subsets (numpy only)."""
from __future__ import annotations

import numpy as np


def stratified_split(labels, val_fraction: float, seed: int):
    """Split indices so every class keeps about the same proportion in train and validation."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    train, val = [], []
    for c in sorted(set(labels.tolist())):
        idx = np.flatnonzero(labels == c)
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * val_fraction)))
        val += idx[:n_val].tolist()
        train += idx[n_val:].tolist()
    return sorted(train), sorted(val)


def limit_per_class(labels, indices, k: int):
    """Keep at most k indices per class, in order (used for quick smoke runs)."""
    labels = np.asarray(labels)
    seen: dict[int, int] = {}
    out = []
    for i in indices:
        c = int(labels[i])
        if seen.get(c, 0) < k:
            out.append(i)
            seen[c] = seen.get(c, 0) + 1
    return out
