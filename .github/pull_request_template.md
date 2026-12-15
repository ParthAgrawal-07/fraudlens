## Story
FL-N · Title (points). Closes #N.

## Summary
Before: what a reader saw or could do before this change.

After: what they see or can do now.

How: the approach in a few sentences.

## Acceptance criteria and evidence
Every criterion from the issue, each with evidence: a test name, a command and its output, or an MLflow run id.

| Criterion | Evidence |
|---|---|
| ... | `tests/...::test_...` |

## Tests
- [ ] Tests added first where practical, and passing
- [ ] `make check` green locally and in CI
- [ ] No test weakened, no split changed and no metric dropped to make results look better

## MLflow run ids
Runs for any training or evaluation in this story, with the data version (`data/VERSION`) and git sha they logged. Write "None" if the story trains nothing.

## ADR
Link to `docs/adr/NNNN-title.md` if this story made a significant design choice, otherwise "None".

## Notes for the reviewer
Anything that needs your eyes: trade-offs, follow-ups, steps you must run locally.
