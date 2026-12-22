# Drift to retrain: the velocity attack demo (FL-21)

The loop end to end: replay traffic with an injected velocity attack, see drift and the
recall drop, retrain on recent labels, run the candidate in shadow and A/B, and promote.

## Steps

```bash
make bundle
export FRAUDLENS_REDIS_URL=redis://localhost:6379/3
export FRAUDLENS_RATE_LIMIT_PER_MINUTE=0   # in every terminal: the replays exceed the default limit
make serve       # champion only (another terminal)
make replay REPLAY_FLAGS="--scenario velocity_attack --start 600 --attack-minutes 20160"
make drift                                                    # the attack shows as velocity drift
make ab-analysis AB_LOG=build/replay/run.parquet              # recall before and during the attack
make retrain                                                  # bundle/candidate/, reports/retrain.md

# shadow, then A/B: restart the API with the candidate
FRAUDLENS_REDIS_URL=redis://localhost:6379/4 FRAUDLENS_CANDIDATE_DIR=bundle/candidate \
  FRAUDLENS_AB_TREATMENT_SHARE=0.5 make serve                 # share 0 is shadow mode
make replay REPLAY_FLAGS="--scenario velocity_attack --start 600 --attack-minutes 20160 \
  --candidate-dir bundle/candidate --log build/replay/ab.parquet"
make ab-analysis AB_LOG=build/replay/ab.parquet               # verdict per ADR-0017

make promote                                                  # only if the verdict is promote
```

Use separate empty Redis databases for the two replays. The second uses only events
after the candidate cutoff and a separate set of synthetic attack IDs. The attack must run past the label cutoff (`--attack-minutes`), or the
candidate never sees it or is never tested on it; `make retrain` warns when that happens.

See [ADR-0019](adr/0019-serving-policy-and-rollout.md) for the promotion and rollback
checks. A 25-customer attack alone cannot supply 30 distinct fraud customers per arm.

## Historical results before the holdout and promotion changes

Recall at a 2% review rate (each model flags its top 2% of transactions).

### Real data (IEEE-CIS)

To be filled from a run on the full test split.

| | Before the attack | During the attack |
| --- | ---: | ---: |
| Champion | | |
| Candidate, after promotion | | |

A/B verdict: (from `reports/ab/ab_test.md`)

### Fixture (2,000 synthetic rows, a pipeline check only)

Run on 2026-12-18 on the fixture: 216 test transactions plus 300 injected attack
transactions (25 cards, 12 each). The fixture model is trained on a few hundred rows and
blocks almost everything, and attack rows are 300 of the 305 frauds, so a 2% review rate
can catch at most about 3% of them. These numbers show the plumbing works, not that the
model improved.

| | Before the attack (79 rows, 1 fraud) | During the attack (437 rows, 304 frauds) |
| --- | ---: | ---: |
| Champion | 0 of 1 | 7 of 304 (2.3%) |
| Candidate, served to every card | 0 of 1 | 9 of 304 (3.0%) |

`make retrain` hold-out (258 rows, 187 frauds): PR-AUC 0.753 for the champion and 0.932
for the candidate. The A/B replay (about half the cards on each arm) gave a difference of
+2.4 points with a 95% interval of -1.5 to +6.4 and a minimum detectable effect of 4.2
points: **inconclusive**, as expected with about 150 frauds per arm.
