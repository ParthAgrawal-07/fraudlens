# ADR-0020: Offline ONNX optimization and an INT8 copy behind a quality gate

- Status: proposed
- Date: 2026-12-19
- Story: FL-25 (#25)

## Context

Sprint 6 asks whether v2 can serve faster and smaller than v1 without losing more than
one point of PR-AUC. The served model is the distilled student (ADR-0011): an embedding
layer, a GRU over the last 16 transactions that ONNX export unrolls into one Gemm per
slot, and a small MLP. On the synthetic fixture one row takes about 0.15 ms in ONNX
Runtime, while a whole request takes about 4 ms (Redis, encoding, explanation, HTTP), so
the model is a small share of request latency.

ONNX Runtime already applies all graph optimizations when it creates a session, so
"turning them on" changes nothing by itself. What it does not do by default is save the
optimized graph or pick thread settings for a small shared CPU.

## Decision

`make optimize-onnx` writes `bundle/optimized/`:

- `student.opt.onnx`: the graph after the *extended* offline optimizations. Those fusions
  are portable across CPUs; the *all* level adds layout changes that depend on the
  machine, so the API applies that level itself at load time. The copy must match the
  exported graph to 1e-5 on late validation, or the target fails.
- `student.int8.onnx`: dynamic INT8 quantization of the weights of every supported
  operator, after `quant_pre_process`. Without that step the quantizer copies the two
  shared GRU weight matrices into every unrolled Gemm and the file barely shrinks.
- `manifest.json`: checksums, the checksum of the `student.onnx` it was made from, and
  the INT8 verdict with its numbers.

**INT8 is kept only if its PR-AUC on late validation is less than one point below FP32**
(after the bundle's calibration, so on the probabilities the API returns). The verdict,
parity (max absolute difference), decision changes, recall at 1% FPR and one-row latency
are recorded in the manifest and `reports/quantization.md` either way.

`FRAUDLENS_OPTIMIZATIONS` picks what the API loads (FL-24):

| Names | File | Session |
|---|---|---|
| (none, v1) | `student.onnx` | ONNX Runtime defaults, 1 intra-op thread |
| `onnx_opt` | `student.opt.onnx` | all optimizations, `FRAUDLENS_ONNX_THREADS` intra-op threads, 1 inter-op, sequential, no spinning |
| `int8` (with or without `onnx_opt`) | `student.int8.onnx` | as above |

The API refuses to start when a named optimization cannot be honoured: no manifest, a
manifest made from another `student.onnx` (a rebuilt or promoted bundle), a changed file,
or `int8` that the gate rejected. A silent fallback would make a v2 benchmark measure v1.

## Alternatives

- **Static INT8 with calibration data.** Quantizes activations ahead of time too, so it
  can be faster than dynamic, but needs a representative calibration set per retrain and
  adds a second place where data leakage could creep in. Not worth it while the model is
  under 5% of request time.
- **FP16.** Halves the size, but CPUs without native FP16 run it slower than FP32.
- **Quantize only Gemm and MatMul** (the PR #63 experiment). Leaves the embeddings in
  FP32 and the shared GRU weights duplicated: the file went from 483 KB to 419 KB.

## Consequences

- On the fixture the INT8 copy is about 5 times smaller (483 KB to 96 KB) with PR-AUC
  within the gate, but one row takes about 0.21 ms instead of 0.15 ms: dynamic
  quantization quantizes activations on every call, and for matrices this small that
  costs more than the integer arithmetic saves. INT8 buys size (image, memory, cold
  start download), not speed. The real-data numbers decide whether it stays in v2.
- `make optimize-onnx` must run after every `make bundle` and `make promote`; the API
  refuses stale copies, so forgetting fails loudly at startup instead of serving them.
- The fixture's late validation has two frauds, so its PR-AUC cannot test the gate.
  Only the real-data run can.
