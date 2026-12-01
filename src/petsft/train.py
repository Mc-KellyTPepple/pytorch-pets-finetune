"""Fine-tune all layers; keep the epoch with the best validation accuracy."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch import nn

from .data import collect_logits, loader
from .models import build


def fit(data, seed: int, epochs: int = 8, batch_size: int = 64, lr_head: float = 1e-3, lr_body: float = 2e-4,
        weight_decay: float = 1e-4, label_smoothing: float = 0.1, log=print) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build(len(data.classes), pretrained=True)
    head = list(model.classifier[3].parameters())
    head_ids = {id(p) for p in head}
    body = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([{"params": body, "lr": lr_body}, {"params": head, "lr": lr_head}], weight_decay=weight_decay)
    train_dl = loader(data.train_aug, batch_size, shuffle=True)
    val_dl = loader(data.val, batch_size)
    steps = epochs * max(1, len(train_dl))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr_body, lr_head], total_steps=steps, pct_start=0.15)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    best, best_state, history = -1.0, None, []
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        running, seen = 0.0, 0
        for x, y in train_dl:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item() * len(y)
            seen += len(y)
        val_acc = float((collect_logits(model, val_dl).argmax(1) == data.val_labels).mean())
        history.append({"epoch": epoch + 1, "train_loss": running / max(1, seen), "val_accuracy": val_acc})
        log(f"seed {seed} epoch {epoch + 1}/{epochs} loss {running / max(1, seen):.3f} val_acc {val_acc:.4f} ({time.time() - t0:.0f}s)")
        if val_acc > best:
            best, best_state = val_acc, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    best_epoch = max(history, key=lambda h: h["val_accuracy"])["epoch"]
    return {"model": model, "best_val_accuracy": best, "best_epoch": best_epoch, "history": history, "train_seconds": time.time() - t0}
