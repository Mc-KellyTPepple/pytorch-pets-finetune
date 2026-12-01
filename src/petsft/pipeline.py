"""The whole experiment: baselines, fine-tuning over several seeds, a single test evaluation, ONNX and INT8 export."""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import torch

from . import metrics as M
from .data import Data, collect_logits, loader
from .models import build, frozen_features
from .onnx_tools import export_fp32, latency, ort_logits, parity, quantize_int8, session, size_mb
from .train import fit


def _log(msg: str) -> None:
    print(msg, flush=True)


def majority_baseline(data: Data) -> dict:
    counts = np.bincount(data.train_labels, minlength=len(data.classes))
    guess = int(counts.argmax())
    logits = np.zeros((len(data.test_labels), len(data.classes)), dtype=np.float32)
    logits[:, guess] = 1.0
    return {"predicts": data.classes[guess], **M.summarize(logits, data.test_labels, data.classes)}


def linear_probe(data: Data) -> dict:
    """Logistic regression on frozen pretrained features: what you get with no fine-tuning at all."""
    from sklearn.linear_model import LogisticRegression
    base = build(len(data.classes), pretrained=True)
    xs, ys = frozen_features(base, loader(data.train_eval))
    xv, yv = frozen_features(base, loader(data.val))
    xt, yt = frozen_features(base, loader(data.test))
    best = None
    for C in (0.1, 1.0, 10.0):
        clf = LogisticRegression(C=C, max_iter=2000).fit(xs, ys)
        acc = float((clf.predict(xv) == yv).mean())
        _log(f"linear probe C={C}: val accuracy {acc:.4f}")
        if best is None or acc > best[0]:
            best = (acc, C, clf)
    acc, C, clf = best
    logits = clf.decision_function(xt)
    return {"C": C, "val_accuracy": acc, **M.summarize(logits, yt, data.classes)}


def run(args) -> dict:
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    t_start = time.time()
    data = Data(args.data_dir, limit_per_class_n=args.limit_per_class)
    _log(f"data: {data.sizes()}")
    results: dict = {
        "environment": {"python": sys.version.split()[0], "torch": torch.__version__, "platform": platform.platform(),
                        "cpu_count": os.cpu_count(), "smoke_run": bool(args.limit_per_class)},
        "data": data.sizes(), "settings": {"epochs": args.epochs, "seeds": args.seeds, "model": "MobileNetV3-Small (ImageNet weights)"},
    }
    results["baselines"] = {"majority_class": majority_baseline(data), "linear_probe_frozen_features": linear_probe(data)}

    runs = []
    for seed in args.seeds:
        r = fit(data, seed, epochs=args.epochs, log=_log)
        logits = collect_logits(r["model"], loader(data.test))          # the test set is evaluated once per trained model
        runs.append({"seed": seed, "model": r["model"], "best_epoch": r["best_epoch"], "best_val_accuracy": r["best_val_accuracy"],
                     "train_seconds": r["train_seconds"], "history": r["history"], "test": M.summarize(logits, data.test_labels, data.classes)})
        _log(f"seed {seed}: test accuracy {runs[-1]['test']['accuracy']['rate']:.4f}")
    accs = [x["test"]["accuracy"]["rate"] for x in runs]
    results["finetune"] = {
        "seeds": [{k: v for k, v in x.items() if k != "model"} for x in runs],
        "test_accuracy_mean": float(np.mean(accs)), "test_accuracy_sd": float(np.std(accs, ddof=1)) if len(accs) > 1 else None,
    }

    chosen = max(runs, key=lambda x: x["best_val_accuracy"])           # chosen on validation accuracy, never on test
    results["selected_seed"] = {"seed": chosen["seed"], "chosen_by": "best validation accuracy"}
    os.makedirs(args.out_dir, exist_ok=True)
    fp32, int8_mm, int8_pc = (os.path.join(args.out_dir, n) for n in ("pets_mobilenetv3_fp32.onnx", "pets_int8_minmax.onnx", "pets_int8_percentile.onnx"))
    export_fp32(chosen["model"], fp32)
    sess32 = session(fp32)
    test_dl, val_dl = loader(data.test), loader(data.val)
    onnx_res = {"fp32": {"size_mb": size_mb(fp32), "parity_with_pytorch": parity(chosen["model"], sess32, test_dl),
                         "test": M.summarize(ort_logits(sess32, test_dl), data.test_labels, data.classes), "latency": latency(fp32)}}
    # INT8: static QDQ, calibrated on training images only. The first convolutions of MobileNetV3 are very sensitive
    # (quantizing them took validation accuracy from ~0.90 to ~0.05 in earlier trials), so the search below chooses where
    # quantization starts and which calibration method to use, on VALIDATION images only. Rule: the smallest model whose
    # validation accuracy is within one point of fp32. The test set plays no part in the choice.
    fp32_val = float((ort_logits(sess32, val_dl).argmax(1) == data.val_labels).mean())
    candidates = {}
    for start in (0.20, 0.34, 0.50):
        for name in ("minmax", "percentile"):
            key = f"{name}@{int(start * 100)}%"
            path = os.path.join(args.out_dir, f"pets_int8_{name}_{int(start * 100)}.onnx")
            try:
                quantize_int8(fp32, path, data.train_eval, method=name, op_types=["Conv", "Gemm"], conv_range=(start, 1.0))
                val_acc = float((ort_logits(session(path), val_dl).argmax(1) == data.val_labels).mean())
                candidates[key] = (val_acc, path, size_mb(path))
                _log(f"int8 {key}: val accuracy {val_acc:.4f}, {size_mb(path):.2f} MB")
            except Exception as exc:
                _log(f"int8 {key} failed: {type(exc).__name__}: {str(exc)[:200]}")
                onnx_res.setdefault("int8_failures", {})[key] = f"{type(exc).__name__}: {str(exc)[:200]}"
    onnx_res["fp32"]["val_accuracy"] = fp32_val
    if candidates:
        ok = {k: v for k, v in candidates.items() if v[0] >= fp32_val - 0.01}
        pick = min(ok, key=lambda k: candidates[k][2]) if ok else max(candidates, key=lambda k: candidates[k][0])
        path = candidates[pick][1]
        s8 = session(path)
        onnx_res["int8"] = {"choice": pick, "rule": "smallest model within 1 point of fp32 validation accuracy",
                            "validation": {k: {"val_accuracy": v[0], "size_mb": v[2]} for k, v in candidates.items()},
                            "size_mb": size_mb(path), "test": M.summarize(ort_logits(s8, test_dl), data.test_labels, data.classes),
                            "latency": latency(path)}
        final = os.path.join(args.out_dir, "pets_mobilenetv3_int8.onnx")
        os.replace(path, final)
        for k, v in candidates.items():
            if v[1] != path and os.path.exists(v[1]):
                os.remove(v[1])
    results["onnx"] = onnx_res
    results["classes"] = data.classes
    results["total_seconds"] = time.time() - t_start
    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="petsft")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="runs/out")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--limit-per-class", type=int, default=None, help="quick smoke run: at most this many training images per breed")
    run(p.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
