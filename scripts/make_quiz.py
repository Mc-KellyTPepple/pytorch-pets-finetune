"""Pick 12 random test photos (fixed seed, not hand-picked), run the INT8 ONNX model on them, and write
quiz/quiz.json plus small JPEGs. Nothing here is edited by hand: right and wrong answers are whatever the model did."""
import json, os, random, sys
import numpy as np
from PIL import Image
from torchvision import datasets
sys.path.insert(0, "src")
from petsft.data import MEAN, STD
import onnxruntime as ort

SEED, N = 2026, 12
ds = datasets.OxfordIIITPet(root="data", split="test", target_types="category", download=True)
classes = [c.replace("_", " ") for c in ds.classes]
sess = ort.InferenceSession("models/pets_mobilenetv3_int8.onnx", providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0].name
rng = random.Random(SEED)
idx = rng.sample(range(len(ds)), N)
os.makedirs("quiz/img", exist_ok=True)
items = []
for k, i in enumerate(idx):
    img, y = ds[i]
    img = img.convert("RGB")
    w, h = img.size; s = 256 / min(w, h)
    r = img.resize((round(w * s), round(h * s)), Image.BICUBIC)
    l, t = (r.width - 224) // 2, (r.height - 224) // 2
    x = np.asarray(r.crop((l, t, l + 224, t + 224)), dtype=np.float32) / 255.0
    x = ((x - np.array(MEAN, dtype=np.float32)) / np.array(STD, dtype=np.float32)).transpose(2, 0, 1)[None]
    lg = sess.run(None, {inp: x.astype(np.float32)})[0][0]
    p = np.exp(lg - lg.max()); p /= p.sum()
    top = np.argsort(-p)[:3]
    pred = int(top[0])
    wrong = [int(c) for c in np.argsort(-p) if int(c) != y][:3]
    opts = [y] + wrong
    random.Random(SEED + k).shuffle(opts)
    sc = 480 / max(img.size)
    img.resize((round(img.width * sc), round(img.height * sc)), Image.LANCZOS).save(f"quiz/img/p{k+1}.jpg", quality=80)
    items.append({"img": f"p{k+1}.jpg", "truth": classes[y], "options": [classes[o] for o in opts],
                  "model": [{"breed": classes[int(c)], "p": round(float(p[c]), 3)} for c in top], "modelRight": pred == y,
                  "isCat": bool(ds.classes[y][0].isupper())})
json.dump({"seed": SEED, "n": N, "model": "fine-tuned MobileNetV3, INT8 ONNX", "modelRightCount": sum(i["modelRight"] for i in items), "items": items}, open("quiz/quiz.json", "w"), indent=1)
print(json.dumps({"right": sum(i["modelRight"] for i in items)}))
