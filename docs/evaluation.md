# Evaluation protocol

## Purpose

One fixed evaluation protocol for XGBoost, XGBoost with installment features,
and LSTM. The goal is a fair comparison on the same applicants.

The current comparison uses only saved test prediction CSVs. It does not train
models, add features, change the dashboard, or change the API.

## Split

The data is split with stratification on `TARGET` and a fixed random seed.

- Seed: `42`.
- First split: `70%` train, `30%` holdout.
- Second split: `50/50` of the `30%` holdout.
- Final ratios: `70%` train, `15%` validation, `15%` test.

The same split is used for every model. Saved predictions keep `SK_ID_CURR` so
rows can be aligned by applicant.

## Rules

- The test set is scored only after validation-based model selection. It is not
  used to tune a model or choose a decision threshold.
- Preprocessing is fitted on the training set only, then applied to validation
  and test.
- Each model keeps its saved validation threshold: XGBoost `0.5`; LSTM
  `0.5700000000000001`. Cross-model threshold metrics are therefore not at a
  shared operating point.
- No probability is imputed. The LSTM has no score for `2430` applicants with
  no safe payment history. For all-applicant decision metrics only, those rows
  are counted as negative decisions. All-applicant LSTM rank and Brier metrics
  are `null` because no score exists. The `scored_only_metrics` block reports
  the `43697` scored rows without imputation.
- Class-imbalance weighting means scores are **not calibrated `P(TARGET=1)`**.
  Brier score and reliability tables are diagnostic, not proof of calibration.

## Metrics

| Metric | Definition |
|---|---|
| ROC-AUC | Ranking quality across all thresholds. |
| PR-AUC | Area under the precision-recall curve (`average_precision_score`). |
| Precision | `TP / (TP + FP)` at the saved threshold; `zero_division=0`. |
| Recall | `TP / (TP + FN)` at the saved threshold; `zero_division=0`. |
| F1 | Harmonic mean of precision and recall at the saved threshold. |
| Precision at 50% recall | Maximum precision among evaluated points with recall at least `0.5`. Diagnostic only; this point is not used as a model decision threshold. |
| Recall in top 10% | Positive share captured by the `10%` highest scores. Diagnostic only; no decision threshold is fitted on test. |
| Brier score | Mean squared error between score and observed target. |
| Reliability | Ten equal-width score bins with mean score and observed positive rate. |
| Bootstrap CI | 95% percentile interval from paired resamples of the same applicant indices. |

The existing fields in `evaluation_results.json` (`threshold`, `n_samples`,
`class_counts`, `roc_auc`, `pr_auc`, `precision`, `recall`, `f1`,
`confusion_matrix`, `predicted_positive_rate`, `observed_positive_rate`,
`metric_definitions`, `artifacts`, and `library_versions`) are preserved in the
comparison artifact. New fields are additive.

## Imbalance handling

The XGBoost run uses `scale_pos_weight = n_negative / n_positive`, computed on
the training split only. The LSTM run uses the same class-positive weighting
idea on the training split. These weights improve learning under imbalance but
do not produce calibrated probabilities.

## Confidence intervals

`src/evaluation/evaluate_models.py` calculates paired percentile bootstrap
intervals on the history-only test applicants:

- Population: `43697` applicants with scores from both models.
- Resamples: `1000`.
- Seed: `42`.
- Pairing: identical resampled indices are used for both models.
- Reported intervals: each metric for each model and `XGBoost - LSTM`.
- Significance: reported only when the difference interval excludes zero.

## Results location

Local model artifacts:

| File | Format | Contents |
|---|---|---|
| `models/local_v2/evaluation_results.json` | JSON | XGBoost split protocol, seed, threshold, metrics, artifacts. |
| `models/local_v2/test_predictions.csv` | CSV | `SK_ID_CURR`, `y_true`, `probability`, `prediction`. |
| `models/local_lstm_v1/evaluation_results.json` | JSON | LSTM split protocol, seed, threshold, metrics, artifacts. |
| `models/local_lstm_v1/test_predictions.csv` | CSV | Scored applicants only; same four columns. |

Comparison artifacts:

| File | Format | Contents |
|---|---|---|
| `models/comparison_v1/comparison_results.json` | JSON | Populations, metrics, bootstrap, calibration, sanity checks, limitations. |
| `models/comparison_v1/plots/roc_history.png` | PNG | ROC curves on history-only applicants. |
| `models/comparison_v1/plots/precision_recall_history.png` | PNG | Precision-recall curves on history-only applicants. |
| `models/comparison_v1/plots/reliability_history.png` | PNG | Ten-bin reliability curves on history-only applicants. |

These files are under ignored `models/`; they are generated locally and are not
committed.

## LSTM leakage rule

For each application, build the sequence only from installment and payment data
available before the application date. Do not use later payments, the
application outcome, or test labels.

## Comparison populations

| Population | Definition | XGBoost rows | LSTM rows |
|---|---|---:|---:|
| All test applicants | All XGBoost test applicants. Missing LSTM decisions counted as negative. | `46127` | `43697` scored, `2430` missing |
| History only | Applicant IDs present in both saved test prediction files. | `43697` | `43697` |

Label agreement on the `43697` common IDs is exact: `0` mismatches. The LSTM
IDs are a strict subset of the XGBoost IDs: `0` LSTM IDs outside XGBoost and
`2430` XGBoost IDs outside LSTM.

## Saved-threshold metrics

### All test applicants

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Precision at 50% recall | Recall top 10% | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | `0.7560700206065816` | `0.23680797485855454` | `0.19301075268817205` | `0.5784103114930182` | `0.2894383230314432` | `0.2162005338284786` | `0.3259935553168636` | `0.15710412641530389` |
| LSTM | null | null | `0.15519156024430872` | `0.30021482277121375` | `0.20461200585651537` | null | null | null |

The LSTM all-applicant decision rows include `2430` no-prediction applicants as
negative decisions. On the `43697` scored rows only, LSTM precision, recall,
F1, ROC-AUC, PR-AUC, precision at 50% recall, recall top 10%, and Brier are
`0.15519156024430872`, `0.3113338902812587`, `0.20713293191292265`,
`0.6308185563894777`, `0.14899537034000274`, `0.12169562571834223`,
`0.21386800334168754`, and `0.2281398090597669`.

### History-only applicants

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Precision at 50% recall | Recall top 10% | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | `0.7523325579306178` | `0.23630779222833792` | `0.19260897613123215` | `0.582010582010582` | `0.28943359645478467` | `0.21551724137931033` | `0.32247284878863824` | `0.16025312525660404` |
| LSTM | `0.6308185563894777` | `0.14899537034000274` | `0.15519156024430872` | `0.3113338902812587` | `0.20713293191292265` | `0.12169562571834223` | `0.21386800334168754` | `0.2281398090597669` |

## Paired bootstrap: history-only applicants

Each cell is point estimate `[95% CI low, 95% CI high]`. Differences are
`XGBoost - LSTM`.

| Metric | XGBoost | LSTM | Difference | Significant |
|---|---:|---:|---:|---|
| ROC-AUC | `0.752333 [0.743712, 0.760650]` | `0.630819 [0.620949, 0.641026]` | `0.121514 [0.109700, 0.132590]` | yes |
| PR-AUC | `0.236308 [0.223983, 0.249263]` | `0.148995 [0.140049, 0.159467]` | `0.087312 [0.073221, 0.101161]` | yes |
| Precision | `0.192609 [0.184970, 0.200093]` | `0.155192 [0.146463, 0.164896]` | `0.037417 [0.028781, 0.045679]` | yes |
| Recall | `0.582011 [0.565027, 0.598468]` | `0.311334 [0.296797, 0.326892]` | `0.270677 [0.250401, 0.289902]` | yes |
| F1 | `0.289434 [0.279084, 0.299297]` | `0.207133 [0.196432, 0.218266]` | `0.082301 [0.070607, 0.093458]` | yes |
| Precision at 50% recall | `0.215517 [0.202891, 0.226958]` | `0.121696 [0.114229, 0.128415]` | `0.093822 [0.082374, 0.104479]` | yes |
| Recall top 10% | `0.322473 [0.306799, 0.335136]` | `0.213868 [0.201203, 0.227276]` | `0.108605 [0.090144, 0.125000]` | yes |
| Brier score | `0.160253 [0.158449, 0.161927]` | `0.228140 [0.227117, 0.229139]` | `-0.067887 [-0.069715, -0.066064]` | yes |

All eight interval results used `1000` valid resamples. Lower Brier is better;
the negative difference means XGBoost had lower Brier score. Significance here
means only that the bootstrap interval excludes zero.

## Calibration

The full ten-bin reliability tables are in
`models/comparison_v1/comparison_results.json`. On history-only applicants,
XGBoost Brier is `0.16025312525660404` and LSTM Brier is
`0.2281398090597669`. Both models use class-imbalance weighting, so their
scores are not calibrated probabilities. The reliability curves and Brier
scores are diagnostics only; no recalibration model was fitted.

## Sanity checks

All eight checks passed in the generated artifact:

| Check | Exact result |
|---|---|
| Source hashes and row counts | XGBoost SHA256 `fcc0e959...`, `46127` rows; LSTM SHA256 `94a3e89b...`, `43697` rows; both match saved evaluation artifacts. |
| Threshold mapping | XGBoost `0.5`; LSTM `0.5700000000000001`; saved `prediction` columns match these thresholds exactly; shared seed `42`. |
| Label equality on common IDs | `43697` common IDs, `0` mismatches. |
| Strict subset | `46127` XGBoost IDs, `43697` LSTM IDs, `2430` XGBoost-only IDs, `0` LSTM-only IDs. |
| Metric definitions | All required fields present. |
| Bootstrap CI validity | `1000` resamples, seed `42`, all model and difference intervals are ordered and valid. |
| Graph files exist | ROC, precision-recall, and reliability PNGs exist and are non-empty. |
| No model retrained | Model artifact hashes match saved evaluation records; comparison script does not invoke training. |

## Honest limitations

- XGBoost uses application-form features; LSTM uses installment payment
  sequences. This comparison differs in both data and model type, so it cannot
  isolate whether a gap comes from the model type or the input data.
- Thresholds differ and come from each model's validation step; threshold
  metrics are not operating-point matched.
- Class-imbalance-weighted scores are not calibrated probabilities.
- All-applicant LSTM rank metrics are unavailable because `2430` applicants
  have no score.
- Bootstrap intervals quantify sampling uncertainty on this test set, not
  future drift, causal model quality, or deployment performance.

## Future work

1. Train XGBoost on aggregated installment features and compare on the same
   history-only applicants.
2. Train a combined model that uses application-form features and installment
   histories.
3. Calibrate both models on validation data before treating scores as
   probabilities.

## Commands

```powershell
.venv\Scripts\python.exe src\evaluation\evaluate_models.py
.venv\Scripts\python.exe -m pytest tests/unit/test_evaluation_comparison.py -q -p no:cacheprovider
.venv\Scripts\python.exe -m ruff check src tests
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```
