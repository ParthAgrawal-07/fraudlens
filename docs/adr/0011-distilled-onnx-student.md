# ADR-0011: Distil the ensemble into one small ONNX student

- Status: accepted
- Date: 2026-12-16
- Story: FL-16

## Context

The FL-15 ensemble (ADR-0010) needs, for every transaction, a LightGBM prediction over
encoded features, one forward pass of each sequence checkpoint (three seeds), a logistic
meta-model and a calibrator. On a CPU that is tens of milliseconds per transaction and
pulls LightGBM, PyTorch and MLflow into the serving process. The API (FL-18) should score
in a few milliseconds from one portable artefact. The cost of that speed is accuracy, so
the trade has to be measured, not assumed.

## Decision

1. **Distil, don't simplify by hand.** A small student is trained on the train split with
   `alpha * BCE(hard label) + (1 - alpha) * soft loss`, where the soft target is the
   ensemble's calibrated probability (`gold/ensemble/teacher_<split>.parquet`). Defaults:
   `alpha` 0.5, a temperature-softened BCE (`kl`, Hinton et al. 2015) at `T` 2; `mse` on
   probabilities is the alternative. All three are settings.
2. **Architecture** (`models/student.py`): the FL-11 token embeddings and time-gap
   encoding, a `GRUCell` (32 wide) run over the **last 16** history slots, updating its
   state only on real tokens, then an MLP (64 hidden) over the GRU summary, the current
   token's numeric channels and its categorical embeddings. The current token already holds
   the point-in-time features of FL-7, so "current features" need no second input. About
   18,000 parameters.
3. **The loop is explicit, not `pack_padded_sequence`,** so the graph exports to plain ONNX
   operators. Export uses `torch.onnx.export(dynamo=True)` with **opset 18 pinned**, a
   dynamic batch axis and a fixed sequence length (`history + 1`), and the exported graph
   returns probabilities. `onnx.checker` runs on every export.
4. **Parity is a gate:** ONNX Runtime and PyTorch must agree within **1e-4** on 1,000 rows,
   in a unit test and in every `make student` run (the run fails otherwise). Measured on
   the fixture: about 1e-7.
5. **Fair comparison:** early stopping uses the earlier half of validation, and teacher and
   student are compared on the later half, the rows the ensemble did not fit its
   meta-model on. The test split stays with FL-15's single evaluation.
6. **Latency** is one transaction at a time on a CPU, including gathering the stored history
   for both: the student in ONNX Runtime (one thread) and in PyTorch, and the full teacher.
7. **Serving port:** the tabular `Model` port takes feature columns, which cannot carry a
   history window, so `core/ports` adds `TensorModel` (named arrays in, probabilities out).
   `adapters/onnx_model.py` implements it with ONNX Runtime. The registered
   `fraudlens-student` version holds `student.onnx` and `student.json` (input names, window,
   column order, vocabulary sizes, teacher versions, data version).

## Alternatives considered

| Option | Why not chosen |
|---|---|
| Serve the ensemble as it is | Three runtimes and tens of milliseconds per transaction; the student keeps one artefact. |
| Serve LightGBM alone | It is the strongest single model offline, but needs encoded features and its own runtime, and drops the sequence signal the ensemble adds. |
| An MLP over the current features only | No history; the sequence models showed history carries signal for repeat cards. |
| Quantise or prune the Transformer | More work for less: the Transformer is the weaker sequence model on IEEE-CIS. |
| TorchScript exporter (`dynamo=False`) | Deprecated in current PyTorch; the dynamo exporter works for this graph. |

## Consequences

- One ~0.5 MB ONNX file and ONNX Runtime are all the API needs to score; the unrolled loop
  repeats some weights per step, which is why the file is larger than the parameters alone.
- The student can only be as good as the teacher plus the labels allow; `reports/
  distillation.md` shows the PR-AUC given up and the latency gained on every run, so a bad
  trade is visible before it is served.
- Changing the window (`--history`) or the token layout means a new export; the card
  records both and serving must build inputs to match.
- Teacher scores on train are in-sample for the base models (ADR-0010), so the soft targets
  are sharper on train than they would be on new data; the hard-label term keeps the
  student tied to the truth.
