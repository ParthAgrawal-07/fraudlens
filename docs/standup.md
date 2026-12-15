# Stand-up log

One line per story when its PR is opened: date, story, what changed, what is next or blocked.

- 2026-12-15 · FL-1 · Scaffold, tooling and CI (PR #29). Next: FL-2 rules and templates.
- 2026-12-15 · FL-2 · CLAUDE.md, requirements, ADR template and ADR-0001, PR and issue templates. Next: FL-3 data.
- 2026-12-15 · FL-3 · `make data` (Kaggle download, pandera, bronze and silver Parquet, data/VERSION), PaySim fallback, 2,000-row synthetic fixture, ADR-0002. Blocked for the real run: needs Parth's Kaggle token locally. Next: FL-4 splits.
- 2026-12-15 · FL-4 · Time splits with 7-day gaps, rolling CV folds, leakage checks, `make splits`, EDA script and charts, ADR-0003. docs/eda.md is from the synthetic fixture for now; the real run needs `make data` locally. Next: FL-5 evaluation.
- 2026-12-15 · FL-5 · Evaluation harness (PR-AUC, recall and precision at 1% FPR, savings, Brier, calibration), MLflow logging, model comparison table, `make eval-dummy`, ADR-0004. Sprint 1 code complete; real-data runs wait on `make data` locally. Next: FL-6 baseline.
