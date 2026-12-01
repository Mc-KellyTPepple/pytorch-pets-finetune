# pytorch-pets-finetune

Fine-tuning a small image classifier (MobileNetV3-Small, ImageNet weights) on the Oxford-IIIT Pets dataset (37 breeds), then exporting it to ONNX and INT8 and measuring what each step costs. Everything runs on GitHub Actions CPU machines; the numbers below are from one full run (`results/results.json`, 19 minutes of compute).

The point of the project is the measurement discipline more than the accuracy: a held-out test set used once per trained model, honest baselines, several seeds, confidence intervals, and a check that the exported model matches PyTorch.

## Results (test set, 3669 images, never used for any choice)

| Model | Top-1 accuracy |
|---|---|
| Always predict the most common breed | 2.7% (95% CI 2.2%–3.2%) |
| Logistic regression on frozen features (no fine-tuning) | 85.4% (95% CI 84.2%–86.5%) |
| Fine-tuned MobileNetV3-Small, mean of 3 seeds | 84.9% (sd 0.14 points) |
| Fine-tuned, ONNX fp32 (seed chosen on validation) | 85.0% (95% CI 83.8%–86.1%) |
| Fine-tuned, ONNX INT8 | 82.9% (95% CI 81.7%–84.1%) |

Per seed (8 epochs each; best epoch chosen on validation):

| Seed | Best epoch | Validation accuracy | Test accuracy |
|---|---|---|---|
| 0 | 7 | 89.3% | 84.8% (95% CI 83.6%–85.9%) |
| 1 | 5 | 87.4% | 84.7% (95% CI 83.5%–85.9%) |
| 2 | 6 | 89.8% | 85.0% (95% CI 83.8%–86.1%) |

**Fine-tuning did not beat the simple baseline here.** A logistic regression on frozen features reaches 85.4%, which is within the confidence interval of the fine-tuned model (84.9%). With 2,944 training images, 8 epochs and no tuning of the learning rates, the frozen features were already about as good as I could get from changing the network. I kept this result in rather than tuning until fine-tuning won on the test set.

The fine-tuned model is also poorly calibrated: expected calibration error is 18.5% for the fp32 model against 1.9% for the linear probe (training used label smoothing of 0.1, which may be part of the reason; I did not test that). Hardest breeds: American Pit Bull Terrier (46.0%), Staffordshire Bull Terrier (57.3%), Chihuahua (68.0%). The most frequent mistake is American Pit Bull Terrier predicted as American Bulldog (18 images).

## Export and quantization

| | fp32 ONNX | INT8 ONNX |
|---|---|---|
| File size | 6.23 MB | 1.95 MB |
| Top-1 on test | 85.0% | 82.9% |
| Median latency, 1 CPU thread, batch 1 | 1.07 ms | 0.96 ms |

- The fp32 ONNX model matches PyTorch: largest logit difference 3.2e-05, top-1 agreement 100.0% on 256 test images.
- INT8 is **2.1 points less accurate** than fp32 on the test set, about 3.2x smaller, and only slightly faster on this CPU (1.07 ms to 0.96 ms). Latency is measured on a shared GitHub runner, so treat it as indicative; two runs of the same fp32 model gave different timings.
- Quantizing the whole network failed: INT8 accuracy on validation fell from about 90% to about 5%. Narrowing it down with validation-only experiments showed that the earliest convolutions are the sensitive part, and that the rest of the network quantizes cleanly. The pipeline therefore tries three starting points for quantization (20%, 34% and 50% of the way through the convolutions) with two calibration methods, and picks the smallest model whose **validation** accuracy is within one point of fp32. Calibration uses 200 training images spread across all breeds.

Validation results for the search (fp32 validation accuracy 89.8%):

| Setting | Validation accuracy | Size |
|---|---|---|
| minmax@20% | 87.8% | 1.89 MB |
| percentile@20% | 87.6% | 1.89 MB |
| minmax@34% | 89.3% | 1.95 MB |
| percentile@34% | 90.1% | 1.95 MB |
| minmax@50% | 88.5% | 2.20 MB |
| percentile@50% | 89.3% | 2.20 MB |

Chosen: `minmax@34%`. Two settings are within about 0.1 MB of each other in size and `percentile@34%` has the higher validation accuracy (90.1%); the rule picked `minmax@34%` because it was smaller by a few bytes. I did not change the rule after seeing the test result, so the INT8 test number above is the one the rule produced. A tie-break on validation accuracy would likely have given a better INT8 model; that is a fair next improvement.

## What this does not show

- One dataset, one small model, 8 epochs. No learning-rate search, no larger backbone, no longer schedule.
- Three seeds give a rough spread, not a tight estimate.
- The quantization settings were explored on validation images in several trials (see the `quant-experiment` workflow history) before the final pipeline was fixed. The test set was not used for those choices.
- Latency was measured on shared CI hardware and is not a benchmark.

## How it is organised

- `src/petsft/` — data splits, metrics, training, ONNX export and quantization, pipeline.
- Split: the official train+validation part is split 80/20 by breed (seed 123); the official test part is evaluated once per trained model.
- Training: OneCycleLR with AdamW, label smoothing 0.1, light augmentation.
- `tests/` — checks for the metrics and splits (run anywhere) and for the ONNX export (run in CI with PyTorch).
- `.github/workflows/train.yml` — manual run (smoke or full); `quant.yml` — the validation-only quantization experiment.
- `models/` — the exported fp32 and INT8 models from the full run.

## Reproduce

Run the `train` workflow from the Actions tab with "smoke" switched off, or locally: install CPU PyTorch and `requirements.txt`, then `PYTHONPATH=src python -m petsft --data-dir data --out-dir runs/full --epochs 8 --seeds 0 1 2`.

MIT licence.
