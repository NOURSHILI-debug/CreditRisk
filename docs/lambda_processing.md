# Lambda Parquet processing

## Purpose

`src/lambda_processing/handler.py` converts `raw/date=*/*.json` schema-v1 application
events into one-row Parquet objects under `processed/date=<date>/<event_id>.parquet`.
It ignores every other S3 key, including `raw/application_train.csv`, `raw/`, and
non-S3 test events.

Validation is reused from `src/ingestion/event_validator.py`; the Lambda package must
not copy or rewrite those rules.

## Managed layer and local versions

The deployed layer is the AWS SDK for pandas managed layer:

```text
arn:aws:lambda:us-east-1:336392948345:layer:AWSSDKPandas-Python313:17
```

It was confirmed with:

```powershell
aws ssm get-parameter --name '/aws/service/aws-sdk-pandas/3.18.0/py3.13/x86_64/layer-arn' --region us-east-1 --query 'Parameter.Value' --output text
aws lambda get-layer-version-by-arn --arn 'arn:aws:lambda:us-east-1:336392948345:layer:AWSSDKPandas-Python313:17' --region us-east-1 --query 'Description' --output text
```

Layer description: `AWS SDK for pandas Lambda Layer - 3.18.0 (Python 3.13)`.

The layer package was inspected from its published Lambda artifact. The installed
versions are:

| Package | Version |
|---|---|
| pandas | `3.1.0` |
| pyarrow | `24.0.0` |
| numpy | `2.5.4` |

`requirements-dev.txt` pins `pandas==3.1.0` and `pyarrow==24.0.0` so local tests match
the managed layer.

## Explicit Parquet schema

The schema is declared in code and comes from `docs/event_schema.md` plus the types in
`docs/data_dictionary.md`. Pandas inference is not used. Every row is written with
`pyarrow.Table.from_pylist(..., schema=PARQUET_SCHEMA)`, so missing optional fields are
null with their declared type.

| Column | Parquet type |
|---|---|
| `event_id` | `string` |
| `event_timestamp` | `string` |
| `schema_version` | `string` |
| `SK_ID_CURR` | `int64` |
| `NAME_CONTRACT_TYPE` | `string` |
| `NAME_INCOME_TYPE` | `string` |
| `NAME_EDUCATION_TYPE` | `string` |
| `NAME_FAMILY_STATUS` | `string` |
| `NAME_HOUSING_TYPE` | `string` |
| `AMT_INCOME_TOTAL` | `float64` |
| `AMT_CREDIT` | `float64` |
| `AMT_ANNUITY` | `float64` |
| `AMT_GOODS_PRICE` | `float64` |
| `DAYS_BIRTH` | `int64` |
| `DAYS_EMPLOYED` | `int64` |
| `CNT_CHILDREN` | `int64` |
| `CNT_FAM_MEMBERS` | `float64` |

`TARGET` is not part of the schema and validation rejects any event containing it.

## Payload hash and idempotency

The SHA-256 digest of the canonical JSON payload is stored in **Parquet file metadata**
under key `payload_sha256`. Canonical JSON uses sorted keys, compact separators, and
UTF-8 without NaN values.

Parquet file metadata was chosen instead of S3 object metadata because it travels with
the object when files are copied or downloaded, and it is written atomically with the
Parquet body. Conflict detection reads that metadata from the existing object:

- same `event_id` and same digest: skip, write nothing;
- same `event_id` and different digest: reject with `duplicate_conflict`.

Rejected objects use `rejected/date=<date>/lambda-<event_id>-<digest-prefix>.json`. The
`lambda-` prefix prevents collision with consumer rejections, and the digest suffix
prevents Lambda rejections from overwriting each other. The rejection body includes the
reason and error details.

## Runtime settings

| Setting | Value | Reason |
|---|---|---|
| Runtime | `python3.13` | Matches the managed layer ARN. |
| Architecture | `x86_64` | Matches the managed layer ARN. |
| Timeout | `60` seconds | One S3 GET, validation, Parquet write, and S3 PUT should complete well below this; long enough to avoid false failures. |
| Memory | `512` MB | AWS SDK for pandas docs warn that less than 512 MB may be insufficient for layer workloads. |
| Role | `arn:aws:iam::<account>:role/LabRole` | Built from live STS account id; no IAM resources are created. |

## Windows PowerShell tooling

Build the zip into the git-ignored `aws/lambda/build/` folder:

```powershell
.\aws\lambda\build.ps1
```

Deploy or update the function with explicit timeout and memory:

```powershell
.\aws\lambda\deploy.ps1
```

If allowed, add the S3 invoke permission and configure the trigger with prefix
`raw/date=` and suffix `.json`:

```powershell
.\aws\lambda\configure_trigger.ps1
```

If S3 notification or `lambda add-permission` is denied, use manual invocation:

```powershell
.\aws\lambda\invoke.ps1 -All
.\aws\lambda\invoke.ps1 -Key 'raw/date=2026-11-11/<event-id>.json'
```

Before any AWS command in this repository, print the Lab credit estimate first. All
commands above are read/write AWS actions; state the estimate immediately before running
them.

## Local checks

```powershell
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```

Real validation must prove:

- `40` processed objects under `processed/date=2026-11-11/`;
- no `TARGET` column in any output schema;
- total rows across the 40 Parquet objects is `40`;
- all 40 schemas are identical;
- rerunning `-All` writes nothing new.
