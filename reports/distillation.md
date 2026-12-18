# Distilled student vs the ensemble teacher

Written by `make student` (FL-16), MLflow run `d5db76a464564eb29e289e2b58a31293`. Scores are on the later half of validation, which neither model trained on and the ensemble did not fit its meta-model on. The test split is not used here.

| Model | PR-AUC | Recall at 1% FPR | Brier | p50 latency (ms) | p99 latency (ms) |
|---|---|---|---|---|---|
| Teacher (ensemble) | 0.6185 | 52.9% | 0.0177 | 37.39 | 42.69 |
| Student, ONNX Runtime | 0.5129 | 44.9% | 0.0204 | 0.60 | 0.92 |
| Student, PyTorch | same scores | | | 2.15 | 4.46 |

PR-AUC change: **-0.1055**; the student is **62.1x** faster at the median, one transaction at a time on a CPU (200 transactions timed).

- Student: 27,905 parameters, 570 KiB ONNX (opset 18), last 16 transactions at most.
- Teacher: fraudlens-lgbm v1 and gru seeds 42,43,44.
- Distillation: alpha 0.5 on the hard labels, kl soft loss at temperature 2.0; best epoch 6.
- ONNX parity: largest difference 1.2e-07 on 1000 rows (tolerance 1e-04).
