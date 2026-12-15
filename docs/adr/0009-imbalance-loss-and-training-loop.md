# ADR-0009: Loss for imbalanced labels and the sequence training loop

- Status: accepted
- Date: 2026-12-15
- Story: FL-13

## Context

About 3.5% of IEEE-CIS transactions are fraud. The LightGBM model (ADR-0006) handles this
with its own weighting, but the GRU and the Temporal Transformer train with mini-batch
gradient descent, where a plain BCE loss is dominated by easy legitimate rows. The metric
that matters is PR-AUC and recall at 1% FPR on the time-ordered validation split
(ADR-0004), so the loss and the stopping rule both have to serve the ranking of rare
positives. Training must also be reproducible and run on a free notebook GPU.

## Decision

1. **Focal loss is the default** (`gamma` 2, `alpha` 0.25, Lin et al. 2017):
   `alpha_t * (1 - p_t)^gamma * BCE`. It shrinks the loss on rows the model already gets
   right, so the gradient comes from the hard rows, most of which are frauds and
   fraud-like legitimate rows. It is computed in float32 even under mixed precision.
2. **Weighted BCE is the alternative** (`--loss weighted_bce`), with the positive weight
   `sqrt(negatives / positives)` of the training split unless `--pos-weight` sets it.
   The square root sits half-way, on a log scale, between no weighting and fully balanced
   classes, which over-predicts fraud and hurts calibration.
3. **No resampling.** Sequences are drawn from the full training split in shuffled
   batches; we do not over-sample frauds or under-sample legitimate rows.
4. **Training loop:** AdamW (weight decay 0.01), linear warm-up over 5% of steps then
   cosine decay per step, gradient clipping at norm 1, early stopping when validation
   PR-AUC has not improved for 3 epochs, and the best epoch's weights are kept. Mixed
   precision (`autocast` + `GradScaler`) runs on CUDA only.
5. **Seeds:** every run seeds Python, NumPy and PyTorch and asks cuDNN for deterministic
   kernels. CPU runs repeat exactly (a test checks); GPU runs can differ in the last
   digits. Results are reported over three seeds (42, 43, 44) as mean and spread.
6. **Checkpoints** hold only tensors and plain values (`torch.load(weights_only=True)`) and
   everything needed to rebuild the model; each one is logged to MLflow with the run.

## Alternatives considered

| Option | Why not chosen |
|---|---|
| Plain BCE | The model learns "always legitimate" first; slow and noisy on rare positives. |
| Fully balanced weighting (`neg/pos`, about 27) | Large, noisy gradients from few frauds; probabilities badly over-estimated. |
| Over-sampling frauds | Repeats the same few fraud histories many times per epoch and overfits them; shifts the base rate the scores are calibrated to. |
| Under-sampling legitimate rows | Throws away most of the data and many users' histories. |
| SMOTE or other synthetic rows | Interpolating two transaction histories does not make a realistic history. |
| Stopping on validation loss | Loss and PR-AUC can disagree under imbalance; we stop on the metric we report. |

## Consequences

- Focal-loss scores are not calibrated probabilities; the FL-14 comparison reports Brier
  score next to PR-AUC, and a calibration step can be added before serving if needed.
- Early stopping uses the validation split, so validation numbers are slightly optimistic;
  the test split stays untouched until the final model is chosen.
- `gamma`, `alpha` and the positive weight are logged as MLflow parameters, so the two
  losses can be compared run by run.
