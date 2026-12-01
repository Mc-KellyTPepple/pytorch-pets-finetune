"""Evaluation metrics in plain numpy (no torch needed, so they are unit-tested without it)."""
from __future__ import annotations

import math

import numpy as np


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def rate(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": int(k), "n": int(n), "rate": (k / n) if n else None, "lo": lo, "hi": hi}


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def top_k_correct(logits: np.ndarray, labels: np.ndarray, k: int) -> int:
    k = min(k, logits.shape[1])
    top = np.argpartition(-logits, k - 1, axis=1)[:, :k]
    return int((top == labels[:, None]).any(axis=1).sum())


def macro_f1(pred: np.ndarray, labels: np.ndarray, n_classes: int) -> float:
    f1s = []
    for c in range(n_classes):
        tp = int(((pred == c) & (labels == c)).sum())
        fp = int(((pred == c) & (labels != c)).sum())
        fn = int(((pred != c) & (labels == c)).sum())
        if tp + fp + fn == 0:
            continue                                  # class absent from both: skip
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s)) if f1s else 0.0


def ece(probs: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error: gap between confidence and accuracy, averaged over confidence bins."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    ok = (pred == labels).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    total, n = 0.0, len(labels)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.sum() / n * abs(ok[m].mean() - conf[m].mean())
    return float(total)


def per_class_accuracy(pred: np.ndarray, labels: np.ndarray, n_classes: int) -> list:
    out = []
    for c in range(n_classes):
        m = labels == c
        out.append((int(((pred == c) & m).sum()), int(m.sum())))
    return out


def top_confusions(pred: np.ndarray, labels: np.ndarray, names: list, top: int = 5) -> list:
    counts: dict[tuple[int, int], int] = {}
    for p, t in zip(pred, labels):
        if p != t:
            counts[(int(t), int(p))] = counts.get((int(t), int(p)), 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: -kv[1])[:top]
    return [{"true": names[t], "predicted": names[p], "count": c} for (t, p), c in ranked]


def summarize(logits: np.ndarray, labels: np.ndarray, names: list) -> dict:
    """Everything reported for one model on one evaluation set."""
    n_classes = len(names)
    pred = logits.argmax(axis=1)
    pc = per_class_accuracy(pred, labels, n_classes)
    worst = sorted(((k / n if n else 0.0, names[i], k, n) for i, (k, n) in enumerate(pc)))[:5]
    return {
        "accuracy": rate(int((pred == labels).sum()), len(labels)),
        "top5_accuracy": rate(top_k_correct(logits, labels, 5), len(labels)),
        "macro_f1": macro_f1(pred, labels, n_classes),
        "ece": ece(softmax(logits), labels),
        "worst_classes": [{"class": c, "accuracy": a, "correct": k, "n": n} for a, c, k, n in worst],
        "top_confusions": top_confusions(pred, labels, names),
    }
