"""Export to ONNX, check it matches PyTorch, quantize to INT8, and time it on CPU."""
from __future__ import annotations

import os
import statistics
import time

import numpy as np
import torch


def export_fp32(model, path: str, opset: int = 17) -> None:
    import onnx
    model.eval()
    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(model, dummy, path, input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=opset)
    onnx.checker.check_model(onnx.load(path))


def session(path: str, threads: int = 1):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def ort_logits(sess, dl) -> np.ndarray:
    out = []
    for x, _ in dl:
        out.append(sess.run(None, {"input": x.numpy()})[0])
    return np.concatenate(out)


def parity(model, sess, dl, max_batches: int = 4) -> dict:
    """PyTorch against ONNX Runtime on the same images: largest logit difference and how often the top-1 class agrees."""
    model.eval()
    diffs, agree, total = [], 0, 0
    with torch.no_grad():
        for b, (x, _) in enumerate(dl):
            if b >= max_batches:
                break
            ref = model(x).numpy()
            got = sess.run(None, {"input": x.numpy()})[0]
            diffs.append(float(np.abs(ref - got).max()))
            agree += int((ref.argmax(1) == got.argmax(1)).sum())
            total += len(x)
    return {"max_abs_logit_difference": max(diffs) if diffs else None, "top1_agreement": agree / max(1, total), "images": total}


class _Reader:
    def __init__(self, ds, n: int):
        self.batches = []
        # The training subset is ordered by breed, so take images spread evenly across the whole set,
        # not the first n (which would cover only a few breeds).
        idx = np.unique(np.linspace(0, len(ds) - 1, min(n, len(ds))).round().astype(int))
        for i in idx:
            x, _ = ds[int(i)]
            self.batches.append({"input": x.unsqueeze(0).numpy()})
        self.it = iter(self.batches)

    def get_next(self):
        return next(self.it, None)

    def rewind(self):
        self.it = iter(self.batches)


def quantize_int8(fp32_path: str, out_path: str, calibration_ds, n_calibration: int = 200, method: str = "minmax",
                  op_types=None, keep_first_last_fp32: bool = False,
                  exclude_depthwise: bool = False, signed_activations: bool = False, per_channel: bool = True,
                  qoperator: bool = False, reduce_range: bool = False,
                  exclude_se: bool = False, conv_range=None) -> None:
    """Static INT8 (QDQ) quantization calibrated on training images only."""
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static

    class Reader(_Reader, CalibrationDataReader):
        pass

    pre = fp32_path
    try:
        from onnxruntime.quantization.shape_inference import quant_pre_process
        pre = fp32_path.replace(".onnx", ".pre.onnx")
        quant_pre_process(fp32_path, pre)
    except Exception as exc:                                  # shape inference can fail on dynamic axes; quantize the original
        print(f"quant_pre_process skipped: {type(exc).__name__}: {str(exc)[:120]}")
        pre = fp32_path
    cm = CalibrationMethod.MinMax if method == "minmax" else CalibrationMethod.Percentile
    exclude = []
    if keep_first_last_fp32 or exclude_depthwise or exclude_se or conv_range:
        import onnx
        graph = onnx.load(pre).graph
        nodes = [n for n in graph.node if n.op_type in ("Conv", "Gemm", "MatMul")]
        if keep_first_last_fp32:
            exclude += [nodes[0].name, nodes[-1].name]
        if exclude_depthwise:                                   # grouped (depthwise) convolutions stay in fp32
            for n in nodes:
                if n.op_type == "Conv" and any(a.name == "group" and a.i > 1 for a in n.attribute):
                    exclude.append(n.name)
        convs = [n for n in nodes if n.op_type == "Conv"]
        if exclude_se:                                          # squeeze-and-excitation convs: fed by global pooling or feeding a hard-sigmoid
            producer = {o: n for n in graph.node for o in n.output}
            consumers = {}
            for n in graph.node:
                for i in n.input:
                    consumers.setdefault(i, []).append(n)
            for n in convs:
                src = producer.get(n.input[0])
                if (src is not None and src.op_type == "GlobalAveragePool") or any(c.op_type == "HardSigmoid" for c in consumers.get(n.output[0], [])):
                    exclude.append(n.name)
        if conv_range:                                          # quantize only convs in [lo, hi) of the depth order
            lo, hi = conv_range
            exclude += [c.name for k, c in enumerate(convs) if not (lo * len(convs) <= k < hi * len(convs))]
    quantize_static(pre, out_path, Reader(calibration_ds, n_calibration), quant_format=QuantFormat.QOperator if qoperator else QuantFormat.QDQ, reduce_range=reduce_range,
                    activation_type=QuantType.QInt8 if signed_activations else QuantType.QUInt8, weight_type=QuantType.QInt8,
                    per_channel=per_channel, calibrate_method=cm,
                    op_types_to_quantize=op_types, nodes_to_exclude=exclude)
    if pre != fp32_path and os.path.exists(pre):
        os.remove(pre)


def latency(path: str, runs: int = 200, warmup: int = 20, threads: int = 1) -> dict:
    sess = session(path, threads)
    x = np.random.default_rng(0).standard_normal((1, 3, 224, 224), dtype=np.float32)
    for _ in range(warmup):
        sess.run(None, {"input": x})
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {"input": x})
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return {"median_ms": statistics.median(times), "p95_ms": times[int(0.95 * (len(times) - 1))], "threads": threads, "runs": runs}


def size_mb(path: str) -> float:
    return os.path.getsize(path) / 1e6
