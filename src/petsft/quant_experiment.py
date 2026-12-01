"""Compare INT8 quantization settings on the already-trained fp32 ONNX model, scored on VALIDATION images only."""
import argparse, itertools, json, os
from .data import Data, loader
from .onnx_tools import ort_logits, quantize_int8, session, size_mb

VARIANTS = {
    "gemm_only": dict(op_types=["Gemm"]),
    "gemm_only_qoperator": dict(op_types=["Gemm"], qoperator=True),
    "conv_gemm_reduce_range": dict(op_types=["Conv", "Gemm"], reduce_range=True),
    "conv_gemm_qoperator": dict(op_types=["Conv", "Gemm"], qoperator=True),
    "conv_gemm_qoperator_reduce_range": dict(op_types=["Conv", "Gemm"], qoperator=True, reduce_range=True),
    "conv_gemm_reduce_range_signed": dict(op_types=["Conv", "Gemm"], reduce_range=True, signed_activations=True),
}

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data"); p.add_argument("--fp32", default="models/pets_mobilenetv3_fp32.onnx")
    p.add_argument("--out", default="runs/quant/quant_experiment.json")
    a = p.parse_args(argv)
    data = Data(a.data_dir); val_dl = loader(data.val)
    base = float((ort_logits(session(a.fp32), val_dl).argmax(1) == data.val_labels).mean())
    out = {"fp32_val_accuracy": base, "variants": {}}
    print("fp32 val", base, flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for (vn, kw), m in itertools.product(VARIANTS.items(), ("minmax", "percentile")):
        key = f"{vn}/{m}"; path = f"runs/quant/{vn}_{m}.onnx"
        try:
            quantize_int8(a.fp32, path, data.train_eval, method=m, **kw)
            acc = float((ort_logits(session(path), val_dl).argmax(1) == data.val_labels).mean())
            out["variants"][key] = {"val_accuracy": acc, "size_mb": size_mb(path)}
        except Exception as e:
            out["variants"][key] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        print(key, out["variants"][key], flush=True)
    json.dump(out, open(a.out, "w"), indent=2)

if __name__ == "__main__":
    main()
