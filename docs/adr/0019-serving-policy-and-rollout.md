# ADR 0019 · Bind the decision policy to the model that serves it

**Status** Proposed

## Context

Distillation can preserve ranking while shifting probability levels. On the 2,000-row
synthetic fixture the original teacher threshold blocked all 101 legitimate rows in the
later validation half when applied to the student. The teacher itself blocked none.
The same problem applies when replacing a champion with a retrained candidate.

## Decision

Fit a monotone Platt mapping on the exported student's raw logits. Use the later
validation half for the original student and the labelled early-stopping segment for a
retrained candidate. If a small sample produces a degenerate slope, retain the ranking
and fit an intercept with smoothed prevalence. The later retraining holdout stays
separate. Report the observed rates on the policy fit sample in the bundle report.
These rates and the validation benchmark cannot establish performance on future data.

Choose two ordered score boundaries together. For a blocked fraud the benefit equals
its amount. A blocked legitimate payment costs USD 5. Review recovers half the fraud
amount on average and costs USD 1 per reviewed payment. These are configurable assumptions
for a demo. Set them from actual operational costs before deployment. Maximise total
benefit subject to a 3% legitimate block cap and a separate 2% overall review capacity.
Sort once, keep ties together and maintain the best feasible review endpoint with a
sliding maximum. Using no review slots is valid when review would lose money.

The champion and candidate apply their own policies. A failed candidate falls back to
the champion for 30 seconds. The response identifies the champion surrogate used for
the approximate reasons even on treatment. See `candidate_failed`, `explanation_model`
and `fraudlens_candidate_fallbacks_total`.

## Online state and monitoring

Read each snapshot in one Redis transaction. Check the customer history revision and
transaction ID inside the Lua commit after inference. A duplicate returns 409. A stale
snapshot restarts scoring up to twice, then returns 503. Standard window sums and counts
are reduced in Redis for up to 10,000 events. Larger histories and custom multi-source
windows use the client reducer to limit server-side loop time. This implementation needs
one Redis primary because a commit touches multiple keys.

For each entity and the global prior, keep recent label availability times in sorted
sets. Compact older labels into counts at a watermark 30 days before the newest
labelled transaction's event time. Queries earlier than the retained floor fail with
409. A label at the query instant remains invisible. A user's own events must arrive
in order. Transaction IDs are deduplicated for the lifetime of the transaction record
(default 127 days including label delay).

Each API worker buffers at most 1,024 score-log entries. On overflow or sink failure
increment `fraudlens_score_log_dropped_total`. Shutdown waits up to two seconds for
draining. Treat monitoring as best effort. Check for drops before interpreting drift.
For multiple workers `make serve WORKERS=2` creates an empty shared metrics directory.
Other launchers must set `PROMETHEUS_MULTIPROC_DIR` to a fresh shared directory before
starting the workers and clear it between runs.

## Migration and rollback

1. Keep the previous image, bundle, registry version and Redis namespace for rollback.
   Rebuild splits, features, sequences, checkpoints, ensemble and student together.
   Reusing an evaluated test split needs an explicit override and invalidates an
   untouched-test claim. The fixture can run in a fresh local tracking directory.
2. Use a fresh Redis namespace. The defaults are `fraudlens:v2` and
   `fraudlens:v2:scores`. Warm history by chronological replay before switching traffic.
   An old bundle or incompatible candidate fails startup. The bundle checksums detect
   accidental corruption. Only load artifacts and evidence from trusted storage.
3. `make bundle` resolves the champion alias. A single first version can bootstrap
   an empty registry. To stage a specific approved version in an existing registry,
   use `make bundle BUNDLE_FLAGS="--model-version N --output build/staged"`.
   Keep a candidate outside an output directory being replaced.
4. For a candidate, replay strictly after its training cutoff with `--candidate-dir`
   and a fresh Redis database. The A/B report requires complete labelled scores and
   shadows, unique IDs, consistent versions, one arm per hashed customer and at least
   30 fraud-positive customers per arm. A promotion needs a significant positive
   difference and a positive lower bound on a 95% customer bootstrap interval
   (500 draws, recomputing the review quota). Legacy logs are descriptive only.
5. Run one deployment at a time. `make promote` checks the report, candidate lineage,
   version labels and event cutoff, builds and validates the staged bundle, then swaps
   it locally and updates the alias. It restores the old directory on a reported
   alias-write failure. Restart the API without candidate settings. Use
   `uv run python -m fraudlens.training.promote --version N` to restore an archived
   `bundle.vN` and restart again. Filesystem renames and MLflow writes cannot be one
   distributed transaction. After a crash or ambiguous timeout reconcile the alias
   with the local bundle before restarting.

## Verification

Run `make check`, the real Redis integration test, `scripts/smoke_retrain.sh` with a
dedicated disposable Redis database, and `make bench-compare`. The benchmark uses
identical late-validation rows, batches of 1 and 16, and a temporary int8 copy for
MatMul and Gemm weights. It times local data preparation and inference. Measure
end-to-end latency separately with `scripts/load_test.py --enforce`, which checks
failures, achieved throughput and p99.

Update (FL-101): an entry whose write fails is now tried again, and set aside if Redis refuses it;
see [ADR 0041](0041-dead-letters.md). The counter counts only what is lost.
