# ADR-0017: Roll out a retrained student through shadow mode, then an A/B test, then promotion

- Status: proposed
- Date: 2026-12-18
- Story: FL-21 (#21)

## Context

FL-20 tells us when traffic drifts or recall falls. The fix is a retrained student, but a
model that looks better offline can still be worse on live traffic: the offline hold-out is
small, labels arrive late, and an attack can end before the new model is out. Shipping
straight from `make retrain` would put every card on an untested model. The playbook calls
this record ADR-0015; that number is taken (block cap), so it is 0017.

## Decision

1. **Retrain** (`make retrain`). The recent window is the test split plus the replayed
   attack rows, cut by time: the first half (`--labelled-fraction`) counts as labelled, the
   rest is the hold-out. The candidate trains on the champion's training rows (ensemble
   soft targets) plus the labelled recent rows (hard labels), with the champion's
   architecture and **the champion's scaler and vocabularies**, so both models read one
   encoding and the API can score both at almost no cost. It is registered as a new
   `fraudlens-student` version with the MLflow alias `candidate`; the served version gets
   `champion` if nothing has it. The files go to `bundle/candidate/`.
2. **Shadow** (`FRAUDLENS_CANDIDATE_DIR=bundle/candidate`, share 0). The API scores every
   transaction with both models, serves the champion's score and decision, and returns
   and logs the candidate's score as `shadow_probability`. Nothing a customer sees changes.
   Shadow runs until the candidate has been compared on enough labelled frauds to rule out
   a bug (a recall far below the champion's, or scores all near 0 or 1).
3. **A/B** (`FRAUDLENS_AB_TREATMENT_SHARE`, for example 0.1 then 0.5). Cards are assigned
   to an arm by a salted SHA-256 of `user_key`, so a card stays in its arm and the share is
   exact in expectation. Treatment cards get the candidate's score and decision; the
   answer carries `arm` and `model_version`. The explanation surrogate still describes the
   champion; that is acceptable for a test and is redone by `make bundle` on promotion.
4. **Metric and test** (`make ab-analysis`). Recall at a fixed review rate (default 2%:
   each arm flags its top 2% of transactions), compared with a two-proportion z-test
   (pooled), a 95% interval (unpooled) and the minimum detectable effect at power 0.8 for
   the labelled frauds each arm has. The fixed review rate keeps the analysts' workload
   equal, so a model cannot win by flagging more.
5. **Decision rule.** Promote only when the treatment is better and the 95% interval is
   above zero (`--margin` can demand more). Keep the champion when it is significantly
   better. Otherwise the result is inconclusive: keep the test running, and the report
   says how many labelled frauds per arm the observed difference needs.
6. **Promote** (`make promote`): move the `champion` alias to the candidate and rebuild
   `bundle/` from it. Rolling back is moving the alias back and rebuilding.

## Consequences

- Scoring with a candidate costs a second ONNX call (about a millisecond on the student).
- A/B results need many labelled frauds: with recall near 50%, detecting a 5-point gain
  takes about 1,600 frauds per arm. On the fixture the test is always inconclusive.
- CUPED (variance reduction with pre-period behaviour) is not implemented: recall is a
  per-fraud outcome with no natural per-card pre-period, and the sample sizes above come
  from labels, not from variance. Revisit if the test runs on a per-card metric.
- An attack that ends before the label cutoff never reaches the hold-out; `make retrain`
  warns when the attack does not straddle the cutoff.
