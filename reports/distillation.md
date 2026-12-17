# Distilled student vs the ensemble teacher

Written by `make student` (FL-16), MLflow run `d54d71acb05d4febb2babbccf5c6f89f`. Scores are on the later half of validation, which neither model trained on and the ensemble did not fit its meta-model on. The test split is not used here.

| Model | PR-AUC | Recall at 1% FPR | Brier | p50 latency (ms) | p99 latency (ms) |
|---|---|---|---|---|---|
| Teacher (ensemble) | 0.6170 | 52.9% | 0.0177 | 76.07 | 113.12 |
| Student, ONNX Runtime | 0.5089 | 44.4% | 0.0208 | 2.57 | 7.43 |
| Student, PyTorch | same scores | | | 7.56 | 10.38 |

PR-AUC change: **-0.1081**; the student is **29.6x** faster at the median, one transaction at a time on a CPU (200 transactions timed).

- Student: 27,905 parameters, 570 KiB ONNX (opset 18), last 16 transactions at most.
- Teacher: fraudlens-lgbm v1 and gru seeds 42,43,44.
- Distillation: alpha 0.5 on the hard labels, kl soft loss at temperature 2.0; best epoch 9.
- ONNX parity: largest difference 1.5e-07 on 1000 rows (tolerance 1e-04).
