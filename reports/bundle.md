# Serving bundle

Built by `make bundle` for the scoring API (FL-18). MLflow run: `23813841f04248799d43efd47b15ed41`.

| | |
|---|---|
| Model | `fraudlens-student:1` |
| Data version | `7c985bfa01bfe99d9bea9f54d46ed5184339c9834976d93d679bbb0b6a36ede3` |
| History | 16 earlier transactions per user |
| Label delay | 7 days, 0:00:00 |
| Prior strength | 20 |
| Review at | 0.0294 |
| Block at | 0.0294 |

## Explanation surrogate

The reasons come from a ridge regression on the student's logit (ADR-0013). How closely
it follows the student:

| Rows | R² of the logit | Mean absolute probability gap |
|---|---|---|
| Train sample (50,000 rows, fitted) | 0.643 | |
| Validation sample (20,000 rows) | 0.683 | 0.0177 |

The score itself always comes from the student; the surrogate only orders the reasons.

## Files

| File | Bytes |
|---|---|
| `bundle.json` | 1,039 |
| `scaler.json` | 3,601 |
| `student.json` | 1,805 |
| `student.onnx` | 583,185 |
| `surrogate.json` | 11,775 |
| `vocabularies.json` | 3,816 |
