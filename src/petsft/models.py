from __future__ import annotations

import torch
from torch import nn
from torchvision import models


def build(n_classes: int, pretrained: bool = True) -> nn.Module:
    """MobileNetV3-Small with the ImageNet head replaced by a fresh n_classes layer."""
    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    m = models.mobilenet_v3_small(weights=weights)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, n_classes)
    return m


@torch.no_grad()
def frozen_features(model: nn.Module, dl) -> tuple:
    """576-dimensional pooled features from the pretrained backbone, with no training."""
    model.eval()
    feats, labels = [], []
    for x, y in dl:
        f = model.avgpool(model.features(x)).flatten(1)
        feats.append(f.numpy())
        labels.append(y.numpy())
    import numpy as np
    return np.concatenate(feats), np.concatenate(labels)
