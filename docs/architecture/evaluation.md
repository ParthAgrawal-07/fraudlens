# Evaluation harness (FL-5)

Every model, from the random baseline to the distilled ONNX model, is scored by the same
function with the same threshold rule and costs. Decisions: [ADR-0004](../adr/0004-metrics-and-cost-matrix.md).

```mermaid
flowchart LR
    G[gold/test.parquet] --> M[model.predict_proba]
    M --> E[core/evaluation.evaluate<br/>y, scores, amounts, CostMatrix]
    E --> R[EvalResult<br/>PR-AUC, ROC-AUC, recall and precision at 1% FPR,<br/>savings, Brier, calibration bins]
    R --> L[reporting.log_evaluation<br/>MetricsSink: MLflow]
    R --> T[reporting.append_comparison_row<br/>reports/model_comparison.md]
```

```mermaid
classDiagram
    class EvalResult {
        +n, positives
        +pr_auc, roc_auc
        +recall_at_fpr, precision_at_fpr
        +threshold, fpr_at_threshold
        +expected_savings, savings_share
        +brier
        +calibration: CalibrationBin[]
        +metrics(prefix) dict
    }
    class CostMatrix {
        +false_alarm_cost = 5.0
        +recovered_share = 1.0
    }
    class OperatingPoint {
        +threshold, recall, precision, fpr, flagged
    }
    class CalibrationBin {
        +lower, upper, count, mean_score, fraud_rate
    }
    EvalResult *-- CalibrationBin
    CostMatrix ..> EvalResult : used by evaluate()
    OperatingPoint ..> EvalResult : from operating_point()
```

## Threshold rule

The threshold is the lowest distinct score whose false positive rate is at most the target
(1% by default, `FRAUDLENS_TARGET_FPR`). Rows with equal scores are flagged together or not
at all. If even the top score would break the limit, nothing is flagged and recall is 0.

## Commands

```bash
make eval-dummy          # random scores on gold/test, logs to MLflow, appends a row
make mlflow-ui           # see the run, its metrics and calibration_test.json
```
