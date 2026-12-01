"""Compare INT8 quantization settings on the already-trained fp32 ONNX model, scored on VALIDATION images only."""
import argparse, itertools, json, os
from .data import Data, loader
from .onnx_tools import ort_logits, quantize_int8, session, size_mb

VARIANTS = {
    "se_convs_fp32": dict(op_types=["Conv", "Gemm"], exclude_se=True),
    "se_and_depthwise_fp32": dict(op_types=["Conv", "Gemm"], exclude_se=True, exclude_depthwise=True),
    "only_first_third_convs": dict(op_types=["Conv", "Gemm"], conv_range=(0.0, 0.34)),
    "only_middle_third_convs": dict(op_types=["Conv", "Gemm"], conv_range=(0.34, 0.67)),
    "only_last_third_convs": dict(op_types=["Conv", "Gemm"], conv_range=(0.67, 1.0)),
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
