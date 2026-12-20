# ADR 0025 · Fresh-data evaluation and the student's recall gap

## Context

The served student trails the ensemble by 8 points of recall at 1% FPR (44.9% vs 52.9%
on late validation) while being about 60 times faster. Every reported number comes from
rows that training, model selection or policy fitting saw in some form, or from the
one-shot test split, so nothing yet says how the model does on data after its training
period, or whether its probabilities stay calibrated there.

## Decision

- **`make eval-fresh FRESH=path`** replays labelled rows (silver columns plus `is_fraud`,
  optionally `labelled_at`) in time order through the real serving stack on a temporary
  Redis prefix: online features, student, calibration and bands, with each label
  recorded at its confirmation time (ADR 0022). The first `WARMUP_DAYS` only build state,
  because the store starts empty and the first payments of each card would otherwise
  look new. The prefix is deleted afterwards.
- **`make eval-fresh FRESH=live`** joins the running API's score log with the labels its
  audit trail recorded (ADR 0024): what production actually returned.
- Both report PR-AUC and recall at 1% FPR with 95% stratified bootstrap intervals, the
  Brier score, the expected calibration error, the reliability curve, and the block and
  review rates against what the policy promised, with a note when there are fewer than
  30 frauds or the rates are more than double the promise.
- **Distillation options** aimed at the recall gap, all off by default so FL-16 is
  reproduced exactly: logit matching (`--soft logit`), a weight on fraud rows in the hard
  loss (`--fraud-weight`), a weight on the teacher's top-ranked rows in the soft loss
  (`--top-weight`, `--top-share`), and a wider student (`--d-model`, `--hidden`).
  **`make student-sweep`** trains each variant into `build/student-sweep` without
  touching the registered student, and compares them on late validation.

## Alternatives

- **A two-stage cascade** (the student decides clear cases, the ensemble scores the
  uncertain band) would recover most of the recall at a fraction of the latency, but the
  API image deliberately carries neither LightGBM nor PyTorch. It needs the teacher in
  ONNX first; this ADR's sweep says first how much distillation alone can recover.
- **Graph features** (cards sharing devices and addresses) target mule rings that no
  single history shows; they change the shared feature module and its Redis scripts and
  need their own skew proof, so they are a separate story.
- **Re-using the test split** for fresh evaluation would spend the one evaluation that
  ADR 0010 reserves.

## Consequences

The sweep picks on late validation, the rows it reports on, so the winner's margin is
slightly optimistic; it must be confirmed with `make eval-fresh` before promotion, never
re-picked on that data. No result here is evidence of better real-world detection until
the real-data runs are made. IEEE-CIS has no labelled rows after its training period, so
fresh replays need a time slice held out from `make splits` or real traffic.
