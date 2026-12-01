import os
import tempfile
import unittest

import numpy as np

try:
    import torch
    from petsft.models import build
    from petsft.onnx_tools import export_fp32, parity, quantize_int8, session
    HAVE = True
except ImportError:           # torch / onnxruntime not installed: these tests run in CI, where they are
    HAVE = False


@unittest.skipUnless(HAVE, "needs torch, onnx and onnxruntime")
class OnnxTests(unittest.TestCase):
    def test_export_matches_pytorch_and_quantizes(self):
        torch.manual_seed(0)
        model = build(37, pretrained=False).eval()            # random weights: this checks the plumbing, not accuracy
        with tempfile.TemporaryDirectory() as d:
            fp32 = os.path.join(d, "m.onnx")
            export_fp32(model, fp32)
            sess = session(fp32)
            x = torch.randn(3, 3, 224, 224)                    # a batch of 3: the batch axis is dynamic
            ref = model(x).detach().numpy()
            got = sess.run(None, {"input": x.numpy()})[0]
            self.assertEqual(got.shape, (3, 37))
            self.assertLess(float(np.abs(ref - got).max()), 1e-3)
            ds = [(torch.randn(3, 224, 224), 0) for _ in range(8)]
            int8 = os.path.join(d, "m8.onnx")
            quantize_int8(fp32, int8, ds, n_calibration=8)
            out8 = session(int8).run(None, {"input": x.numpy()})[0]
            self.assertEqual(out8.shape, (3, 37))
            self.assertLess(os.path.getsize(int8), os.path.getsize(fp32))
            p = parity(model, sess, [(x, None)])
            self.assertEqual(p["top1_agreement"], 1.0)


if __name__ == "__main__":
    unittest.main()
