# LSTM sequence design — Phase 3 step 1

**Repository:** `CreditRisk`
**Branch:** `feat/lstm-data-analysis`
**Scope:** local data analysis and sequence design only. No model training, no
AWS calls, no applicant values printed.

## 1. File check

`data/raw/installments_payments.csv` exists at the project-relative path required
by the Home Credit Default Risk dataset. No data was fabricated or copied.

The CSV was read only with `usecols` and explicit chunking
(`chunksize=500000`) using `int32`/`float32` dtypes by
`src/training/analyze_installments.py`.

Peak memory for that real read:

| Measure | Value |
|---|---:|
| Python `tracemalloc` current heap at end | `203.04 MB` |
| Python `tracemalloc` peak heap | `223.80 MB` |
| Windows process peak working set | `579.39 MB` |

## 2. Identifiers, dates, and amounts

Columns present, in file order:

1. `SK_ID_PREV`
2. `SK_ID_CURR`
3. `NUM_INSTALMENT_VERSION`
4. `NUM_INSTALMENT_NUMBER`
5. `DAYS_INSTALMENT`
6. `DAYS_ENTRY_PAYMENT`
7. `AMT_INSTALMENT`
8. `AMT_PAYMENT`

`SK_ID_CURR` is the applicant ID and links to `application_train.csv`.
`SK_ID_PREV` is the previous-credit ID; it identifies the source credit but is
not a model feature. In the real file there are `997,752` distinct
`SK_ID_PREV` values.

`DAYS_INSTALMENT` is the scheduled installment date relative to the application
date; negative means before the application. `DAYS_ENTRY_PAYMENT` is the actual
payment date on the same relative scale. `AMT_INSTALMENT` is the scheduled
amount and `AMT_PAYMENT` is the amount actually paid.

## 3. Real counts

| Check | Result |
|---|---:|
| Installment rows | `13,605,401` |
| Distinct applicants in installments | `339,587` |
| Applicants in `application_train.csv` | `307,511` |
| Installment applicants linked to `application_train.csv` | `291,643` |
| Installment applicants not in `application_train.csv` | `47,944` |
| Application applicants with any installment history | `291,643` |
| Application applicants without any installment history | `15,868` |
| Share with history | `94.83985938714388%` |
| Share without history | `5.1601406128561254%` |

History length per applicant, in raw rows:

| Population | n | min | median | p90 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|
| All installment applicants | `339,587` | `1` | `25.0` | `99.0` | `188.0` | `372` |
| Application applicants with history | `291,643` | `1` | `25.0` | `98.0` | `187.0` | `372` |

Percentiles use NumPy linear interpolation.

Missing values per column:

| Column | Missing rows |
|---|---:|
| `SK_ID_PREV` | `0` |
| `SK_ID_CURR` | `0` |
| `NUM_INSTALMENT_VERSION` | `0` |
| `NUM_INSTALMENT_NUMBER` | `0` |
| `DAYS_INSTALMENT` | `0` |
| `DAYS_ENTRY_PAYMENT` | `2,905` |
| `AMT_INSTALMENT` | `0` |
| `AMT_PAYMENT` | `2,905` |

## 4. Leakage audit

| Check | Rows |
|---|---:|
| `DAYS_INSTALMENT > 0` | `0` |
| `DAYS_ENTRY_PAYMENT > 0` | `0` |
| `DAYS_INSTALMENT > 0 OR DAYS_ENTRY_PAYMENT > 0` | `0` |
| `DAYS_ENTRY_PAYMENT` missing | `2,905` |
| Safe rows | `13,602,496` |
| Excluded rows | `2,905` |
| Safe rows with `AMT_INSTALMENT <= 0` | `245` |
| All rows with `AMT_INSTALMENT == 0` | `290` |
| All rows with `AMT_INSTALMENT <= 0` | `290` |

Safe rows are exactly rows where `DAYS_INSTALMENT <= 0`,
`DAYS_ENTRY_PAYMENT <= 0`, and `DAYS_ENTRY_PAYMENT` is present. These are the
only rows used for sequence features. Rows with a missing actual payment date
are excluded because the data cannot prove when the payment occurred. There are
no rows with a positive scheduled or actual date in this file, but the rule is
kept for future files.

After applying the safe-row rule:

| Check | Result |
|---|---:|
| Application applicants with safe history | `291,635` |
| Application applicants without safe history | `15,876` |
| Share with safe history | `94.83725785419058%` |
| Share without safe history | `5.162742145809418%` |
| Safe-history length min / median / p90 / p99 / max | `1 / 25.0 / 98.0 / 187.0 / 372` |

Safe-history length coverage:

| Max length | Applicants fully covered | Share of applicants with safe history |
|---:|---:|---:|
| `24` | `144,351` | `49.49714540435819%` |
| `48` | `215,044` | `73.73737720095325%` |
| `64` | `238,107` | `81.6455500882953%` |
| `100` | `263,712` | `90.42536046770793%` |
| `188` | `288,858` | `99.04778233065304%` |

## 5. No-history policy

Recommendation: policy **(a)**.

For an application with no safe repayment history, the LSTM path returns
`status: "no_prediction"`, `probability: null`, and a message such as
`"Insufficient repayment history for sequence prediction."` The platform may
then fall back to the existing XGBoost baseline for that applicant. This uses
the status values already defined in `docs/prediction_schema.md`
(`available`, `no_prediction`, `invalid`, `unavailable`, `model_unavailable`)
and does not rename any existing field. The fallback is a platform decision;
the LSTM itself does not fabricate a sequence or probability.

This is justified by `15,876 / 307,511 = 5.162742145809418%` of application
applicants having no safe history. A hard `no_prediction` without fallback
would remove a measurable minority of applicants from scoring; a fabricated
zero-history sequence would invent behavior not present in the data.

## 6. Sequence design proposal

Group by `SK_ID_CURR`. Use `SK_ID_PREV` only to disambiguate source credits and
tie-break equal dates; do not feed either ID to the model.

Sorting rule, per applicant:

1. `DAYS_INSTALMENT` ascending, so the most negative scheduled date is oldest
   and values closest to zero are newest;
2. `NUM_INSTALMENT_NUMBER` ascending;
3. `NUM_INSTALMENT_VERSION` ascending;
4. `SK_ID_PREV` ascending.

Then keep the **most recent 64 steps**. This maximum is provisional but
evidence-based: the median safe history is `25`, p90 is `98`, p99 is `187`, and
max is `372`; `64` fully covers `238,107` applicants (`81.65%` of safe-history
applicants) while keeping the CPU/RAM cost lower than a 100-step or 188-step
LSTM on an Intel i3 with no GPU. Longer histories are truncated to their last
64 steps, not sampled from the whole history.

Per-step internal feature channels:

| Channel | Definition | Safe handling |
|---|---|---|
| `scheduled_day_days` | `DAYS_INSTALMENT` | Already non-positive in safe rows; scale using training statistics only. |
| `installment_number` | `NUM_INSTALMENT_NUMBER` | Scale using training statistics only. |
| `installment_version` | `NUM_INSTALMENT_VERSION` | Scale using training statistics only. |
| `payment_delay_days` | `DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT` | Positive means paid later than scheduled because these are negative day offsets. Missing entry dates are excluded upstream. |
| `payment_ratio` | `AMT_PAYMENT / AMT_INSTALMENT` | If `AMT_INSTALMENT <= 0`, set the ratio to `0` and set the nonpositive flag; `245` safe rows are affected. |
| `nonpositive_scheduled_amount_flag` | `1` when `AMT_INSTALMENT <= 0`, else `0` | Keeps the zero-amount condition explicit instead of hiding it. |

These are internal tensor channels, not API fields. No existing field is
renamed. `TARGET` is never a sequence feature. No preprocessing statistic is
fit on validation or test applicants.

Padding and masking:

- Left-pad every applicant to length `64` so the final timestep is always the
  most recent real payment.
- Padding values are `0`.
- Provide a boolean/int mask of length `64`: `1` for real steps and `0` for
  padding; the LSTM must consume the mask so padded zeros are not treated as
  observed payments.
- Applicants with zero safe steps use the no-history policy above; they are not
  converted into all-masked sequences.

## 7. Split reuse

`src/training/train_xgboost.py` builds the split with
`sklearn.model_selection.train_test_split`:

1. first split: `test_size=0.30`, `stratify=TARGET`, `random_state=42`;
2. second split: `test_size=0.5` on the 30% holdout,
   `stratify=y_holdout`, `random_state=42`;
3. final ratios: `70%` train, `15%` validation, `15%` test.

The LSTM must rebuild the same applicant sets from `application_train.csv`
using the same code path and seed, then cross-check ID sets against
`models/local_v2/validation_predictions.csv` and
`models/local_v2/test_predictions.csv`. Those files contain `SK_ID_CURR`, so no
new identifier mapping is needed.

Verified local split evidence:

| Split | Rows | Positive class |
|---|---:|---:|
| Train | `215,257` | `17,377` |
| Validation | `46,127` | `3,724` |
| Test | `46,127` | `3,724` |

Validation/test ID overlap is `0`. The test set is touched only for final
evaluation, as required by `docs/evaluation.md`.

## 8. Reproduce

```powershell
.venv\Scripts\python.exe src\training\analyze_installments.py --chunksize 500000
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/unit/test_analyze_installments.py
```

Temporary helpers and generated big outputs are not committed.

## 9. Decisions and uncertainty

Decisions:

- Use only safe rows with both dates non-positive and a known payment date.
- Exclude `SK_ID_CURR` and `SK_ID_PREV` as model features.
- Use a 64-step most-recent sequence with left padding and masks.
- Use no-history / XGBoost fallback, not a fabricated sequence.
- Reuse the exact XGBoost applicant split and verify it against saved
  prediction CSVs.

Uncertainty:

- `64` steps is a design choice, not a trained or benchmarked optimum. The
  real compute time on this Intel i3 machine is not proven until a training
  benchmark exists.
- Payment delay and payment ratio are plausible behavior features, but their
  predictive value is not proven until LSTM training/evaluation is performed.
- No causal claim is made about the `raw/date=` or installment patterns; this
  report only documents observed counts and proposed modeling rules.

## 10. Implementation — Phase 3 step 2

Implementation branch: `feat/lstm-model`. No full training was run in this step.

### Dependencies

CPU PyTorch was installed in the project `.venv` from the official CPU index
`https://download.pytorch.org/whl/cpu`. The exact installed version is
`torch==2.15.0+cpu` on Python `3.13.5`; `torch.cuda.is_available()` is `False`.
The training-only pin is in `requirements-train.txt`. Torch is not added to
`requirements.txt`, `requirements-dev.txt`, `requirements.fastapi.txt`,
`requirements.streamlit.txt`, `pyproject.toml`, or any API/Docker requirements.

### Sequence builder

`src/training/sequence_builder.py` reads `installments_payments.csv` in
`500000`-row chunks with `int32`/`float32` dtypes and the eight required
columns. It filters to safe rows before building any tensor: both
`DAYS_INSTALMENT` and `DAYS_ENTRY_PAYMENT` must be present and non-positive.

Only applicants supplied by the caller are processed. For each applicant, a
bounded heap keeps the 64 largest sort keys, where the key is
`(DAYS_INSTALMENT, NUM_INSTALMENT_NUMBER, NUM_INSTALMENT_VERSION, SK_ID_PREV)`.
The kept rows are sorted ascending by that key, so the final tensor position is
the most recent safe payment. Older rows beyond 64 are dropped.

The tensor channels are exactly:

1. `scheduled_day_days` = `DAYS_INSTALMENT`
2. `installment_number` = `NUM_INSTALMENT_NUMBER`
3. `installment_version` = `NUM_INSTALMENT_VERSION`
4. `payment_delay_days` = `DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT`
5. `payment_ratio` = `AMT_PAYMENT / AMT_INSTALMENT`
6. `nonpositive_scheduled_amount_flag` = `1` when `AMT_INSTALMENT <= 0`, else `0`

When `AMT_INSTALMENT <= 0`, `AMT_INSTALMENT` is missing, or `AMT_PAYMENT` is
missing, `payment_ratio` is set to `0` and the nonpositive flag is set when the
scheduled amount is non-positive. `SK_ID_CURR` and `SK_ID_PREV` are not model
features.

The builder returns `float32` arrays with shapes `[n_applicants_with_history,
64, 6]` and `[n_applicants_with_history, 64]`, the applicant IDs in the same
order as the sequences, and a separate `no_history_ids` list. No all-zero
sequence is fabricated for an applicant with no safe rows.

### Scaling and clipping rule

Scaling is fitted on TRAIN applicants only. To keep RAM bounded, the scaler fit
uses a deterministic reservoir sample of at most `500000` train rows from the
bounded train buffers. For each feature, the scaler stores the 1st and 99th
percentiles of that train sample, then the mean and standard deviation of the
train values after raw clipping. A zero standard deviation is replaced by `1`.

Transform applies, per feature:

1. clip raw value to the train-only `[p01, p99]` interval;
2. subtract the train-only mean and divide by the train-only standard deviation;
3. clip the scaled value to `[-5.0, 5.0]`.

`scaler.json` stores `feature_names`, `source_split`, `clip_quantiles`,
`scaled_clip_limit`, `fitted_applicant_count`, `population_row_count`,
`sample_row_count`, and per-feature `clip_min`, `clip_max`, `mean`, and `std`.
Validation and test rows are transformed with this saved train-only scaler and
never contribute to its parameters.

### Split and leakage

`train_xgboost.py` now exposes `split_application_data()`, and both XGBoost and
LSTM call that function. It keeps the exact seed `42`, first `70/30`, then
`50/50` of the holdout, stratified on `TARGET`. Tests compare synthetic IDs to
the original `train_test_split` logic and compare real validation/test IDs to
`models/local_v2/validation_predictions.csv` and
`models/local_v2/test_predictions.csv` when those local artifacts exist.

Leakage tests cover positive `DAYS_*` rows and train-only scaler fitting.

### Model and training rule

`src/training/train_lstm.py` implements a small `MaskedLSTM`:

- `input_size=6`, `hidden_size=64`, `num_layers=1`;
- `pack_padded_sequence` with left-padding removed before the LSTM;
- masked last valid timestep head with `Dropout(p=0.2)` and one linear output;
- sigmoid output is `P(TARGET=1)`;
- `BCEWithLogitsLoss(pos_weight=neg/pos computed on TRAIN ONLY)`;
- AdamW with learning rate `0.001`;
- fixed Python, NumPy, and Torch seeds from `--seed` (default `42`).

Early stopping uses validation PR-AUC because the positive class is imbalanced;
patience defaults to `2`. The decision threshold is selected after training by
maximizing F1 on validation predictions only. Test probabilities are produced
once after the threshold is fixed; test labels never choose the model or
threshold.

Artifacts go to `models/local_lstm_v1/`: `lstm_model.pt`, `scaler.json`,
`evaluation_results.json`, `model_metadata.json`, `training_metadata.json`,
`validation_predictions.csv`, and `test_predictions.csv`. The metrics object
uses the same keys as the XGBoost artifact: `threshold`, `n_samples`,
`class_counts`, `roc_auc`, `pr_auc`, `precision`, `recall`, `f1`,
`confusion_matrix`, `predicted_positive_rate`, and `observed_positive_rate`.
Both prediction CSVs use `SK_ID_CURR,y_true,probability,prediction`.

### Smoke proof

Command:

```powershell
.venv\Scripts\python.exe -u src\training\train_lstm.py --max-applicants 5000 --epochs 2 --batch-size 128
```

Real smoke results:

| Check | Value |
|---|---:|
| torch | `2.15.0+cpu` |
| train tensor / mask | `[4750, 64, 6]` / `[4750, 64]` |
| validation tensor / mask | `[4708, 64, 6]` / `[4708, 64]` |
| test tensor / mask | `[4722, 64, 6]` / `[4722, 64]` |
| no-history train / validation / test | `250` / `292` / `278` |
| epoch 1 mean loss | `1.2631999975756596` |
| epoch 1 first/last batch loss | `1.2952816486358643` / `0.6794263124465942` |
| epoch 1 duration | `12.342598099960014 s` |
| epoch 2 mean loss | `1.2444039536149878` |
| epoch 2 first/last batch loss | `1.1272859573364258` / `0.6115766763687134` |
| epoch 2 duration | `9.359350400045514 s` |
| selected validation threshold | `0.49` |
| validation ROC-AUC / PR-AUC / F1 | `0.5568323213327258` / `0.10568711266101154` / `0.16924564796905223` |
| test ROC-AUC / PR-AUC / F1 | `0.5727538648253758` / `0.11490777810947406` / `0.17391304347826086` |
| Python tracemalloc current / peak | `107.70 MB` / `116.81 MB` |
| Windows process peak working set | `587.57 MB` |
| total elapsed | `134.67520199995488 s` |

The mean loss decreased from `1.2631999975756596` to `1.2444039536149878`,
and within each epoch the last batch loss was lower than the first. This is a
small smoke proof, not evidence of full-training quality.

### Full-training estimate

The smoke run used 38 train batches per epoch (4750 sequences, batch size 128).
A full train split with safe history is approximately `291635 * 0.70 = 204145`
applicants, or about 1595 batches per epoch, roughly 42 times the smoke batches.
Using the observed mean epoch time of about `10.85 s`, a full epoch is estimated
at about `7.6 min`, and 10 epochs at about `76 min`, excluding much longer full
CSV scans and sequence assembly. This is an estimate only; full training was not
run and is not proven on this i3. Because this machine is CPU-only with limited
RAM, full training should be run on SageMaker Processing CPU, like the XGBoost
baseline, rather than locally. This estimate was superseded by the actual local
full run in section 11.

## 11. Full local training — Phase 3 step 3

Implementation branch: `feat/lstm-model`. One run only; no tuning and no AWS
calls. The run used the current model defaults with `--epochs 12 --patience 3`,
seed `42`, batch size `128`, learning rate `0.001`, and no `--max-applicants`.

### Cache, checkpoint, and resume setup

Built tensors are cached in ignored `models/local_lstm_v1/cache/`. The manifest
fingerprints the source CSV sizes/mtimes, split-ID digest, sequence length,
features, chunksize, and seed. Re-running with the same inputs loads the cache
instead of rebuilding. `--rebuild-cache` forces assembly again.

A checkpoint is written after every epoch to ignored
`models/local_lstm_v1/checkpoint.pt`. It stores model and optimizer states,
best weights, best epoch, best validation PR-AUC, epoch history, and RNG states.
A stopped run can continue with:

```powershell
.venv\Scripts\python.exe -u src\training\train_lstm.py --epochs 12 --patience 3 --resume
```

The background launch used:

```powershell
$root = 'C:\Users\SINORFI\Desktop\CreditRisk'
$logs = Join-Path $root 'models\local_lstm_v1\logs'
$proc = Start-Process -FilePath (Join-Path $root '.venv\Scripts\python.exe') -ArgumentList @('-u','src\training\train_lstm.py','--epochs','12','--patience','3') -WorkingDirectory $root -RedirectStandardOutput (Join-Path $logs 'train_lstm_full_stdout.log') -RedirectStandardError (Join-Path $logs 'train_lstm_full_stderr.log') -PassThru
$proc.Id | Set-Content -LiteralPath (Join-Path $logs 'train_lstm_full.pid')
```

Live log:

```powershell
Get-Content -LiteralPath 'C:\Users\SINORFI\Desktop\CreditRisk\models\local_lstm_v1\logs\train_lstm_full.log' -Wait
```

Process check:

```powershell
Get-Process -Id (Get-Content -LiteralPath 'C:\Users\SINORFI\Desktop\CreditRisk\models\local_lstm_v1\logs\train_lstm_full.pid')
```

### Full sequence assembly

| Split | Requested applicants | With safe history | No safe history | Tensor shape |
|---|---:|---:|---:|---|
| Train | `215,257` | `204,220` | `11,037` | `[204220, 64, 6]` |
| Validation | `46,127` | `43,718` | `2,409` | `[43718, 64, 6]` |
| Test | `46,127` | `43,697` | `2,430` | `[43697, 64, 6]` |
| Total | `307,511` | `291,635` | `15,876` | — |

Assembly used chunked reading with `chunksize=500000`. The manifest records
`13,605,401` scanned rows per split pass, `0` future rows excluded, `2,905`
missing-entry rows excluded, and `13,602,496` safe rows in the full file.

| Assembly measure | Value |
|---|---:|
| Seconds | `13293.268332700245` |
| Python tracemalloc peak | `2753.62 MB` |
| Windows peak working set | `3485.79 MB` |
| Full script elapsed seconds | `16687.079808600247` |

### Epoch curve

All `12` epochs ran; early stopping did not fire. Best validation PR-AUC was at
the last epoch, so the saved weights are from epoch `12`.

| Epoch | Train loss | Validation loss | Validation ROC-AUC | Validation PR-AUC | Seconds |
|---:|---:|---:|---:|---:|---:|
| 1 | `1.243413` | `1.238222` | `0.613798` | `0.127936` | `282.72` |
| 2 | `1.232666` | `1.227145` | `0.623676` | `0.133295` | `275.23` |
| 3 | `1.229826` | `1.225328` | `0.627686` | `0.138671` | `280.20` |
| 4 | `1.227585` | `1.223097` | `0.629233` | `0.140077` | `283.13` |
| 5 | `1.226576` | `1.226985` | `0.626682` | `0.138239` | `275.06` |
| 6 | `1.226294` | `1.225195` | `0.627565` | `0.140543` | `276.26` |
| 7 | `1.224626` | `1.223569` | `0.629991` | `0.139800` | `285.73` |
| 8 | `1.222033` | `1.223205` | `0.631607` | `0.138216` | `279.50` |
| 9 | `1.221108` | `1.218525` | `0.635120` | `0.142279` | `285.31` |
| 10 | `1.221193` | `1.218220` | `0.637181` | `0.142666` | `277.55` |
| 11 | `1.219144` | `1.220328` | `0.635062` | `0.142704` | `279.77` |
| 12 | `1.217516` | `1.216213` | `0.639109` | `0.143612` | `274.55` |

Train loss and validation loss both trend down. Validation ROC-AUC and PR-AUC
also trend up, with small dips around epochs `5` and `7`-`8`; the best
validation PR-AUC and ROC-AUC occur at epoch `12`. This curve does not show clear
overfitting up to epoch `12`, but the gains are small and more epochs were not
tested.

### Final metrics

The threshold was selected only from validation F1: `0.5700000000000001`.
`models/local_v2` used threshold `0.5`. No threshold or hyperparameter was
selected from test data.

| Model / population | n | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| LSTM validation, with history | `43,718` | `0.6391092749181642` | `0.14361193273564926` | `0.15532503457814661` | `0.3143017072488105` | `0.20790521151531982` |
| LSTM test, with history | `43,697` | `0.6308185563894777` | `0.14899537034000274` | `0.15519156024430872` | `0.3113338902812587` | `0.20713293191292265` |
| XGBoost test, all split applicants | `46,127` | `0.7560700206065816` | `0.23680797485855454` | `0.19301075268817205` | `0.5784103114930182` | `0.2894383230314432` |
| XGBoost test, same history-restricted IDs | `43,697` | `0.7523325579306178` | `0.23630779222833792` | `0.19260897613123215` | `0.582010582010582` | `0.28943359645478467` |
| LSTM test, same history-restricted IDs | `43,697` | `0.6308185563894777` | `0.14899537034000274` | `0.15519156024430872` | `0.3113338902812587` | `0.20713293191292265` |

The `XGBoost test, all split applicants` row and the LSTM test row are from the
same 70/15/15 split but not the same scored rows: XGBoost also scores the
`2,430` no-history applicants, while this LSTM does not emit predictions for
them. The history-restricted rows use the exact same `43,697` applicant IDs for
both models.

The LSTM is worse than XGBoost on all five reported metrics in both comparisons.
No claim of LSTM superiority is made.

### Artifact verification

Final artifacts are in ignored `models/local_lstm_v1/`: `lstm_model.pt`,
`scaler.json`, `evaluation_results.json`, `model_metadata.json`,
`training_metadata.json`, `validation_predictions.csv`, `test_predictions.csv`,
`checkpoint.pt`, `cache/`, and `logs/`.

`model_metadata.json` was checked against `docs/model_contract.md` conventions:
`model_name`, `model_version`, `model_hash`, `weights_sha256`, target name
`TARGET`, positive class `1`, and `probability_semantics = "P(TARGET=1)"`.
Verified SHA-256:
`92add3f45daf31c34a3660fda800001578a79d9b48823ddc603705c90935c105` in the
weights file, `model_metadata.json`, and `evaluation_results.json`.

### Not proven

- No hyperparameter search was performed, so `64` steps, `hidden_size=64`,
  `learning_rate=0.001`, batch size `128`, and patience `3` are not optimal.
- The predictor/API does not yet load this LSTM or implement the no-history
  fallback.
- No AWS or SageMaker run was performed.
- The full split comparison is not row-identical because the LSTM does not
  score applicants without safe history.
