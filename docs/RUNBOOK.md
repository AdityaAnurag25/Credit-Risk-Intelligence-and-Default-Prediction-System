# Runbook

Copy-pasteable commands to reproduce this project locally, with the output to expect. All numbers below are
from champion v5 (`models/champion_metadata.json`).

## 1. Install

```bash
uv sync                      # or: make install
uv run nbstripout --install
uv run pre-commit install
```

Python 3.11 is pinned in `.python-version`; uv installs it if needed. Download the LendingClub CSV
(Kaggle `adarshsng/lending-club-loan-data-csv`) to `data/raw/loan.csv` before training, `make figures` or
`make load-db`.

Full-data jobs (`make train`, `make figures`, `make load-db`) peak at about 2.6 GB of RAM. On a machine
with little headroom, run them one at a time and cap them, e.g.
`systemd-run --user --scope -p MemoryMax=3900M -p MemorySwapMax=0 make train`.

## 2. Train

```bash
make train                       # XGBoost; registers and exports the champion
make train MODEL=logistic        # comparison models: logged to MLflow only
make train MODEL=random_forest
```

`make train` loads the mature vintages, splits them by `issue_d`, fits the preprocessing on the training
rows, trains, evaluates on test, calibrates on validation, logs everything to MLflow (`mlflow.db`,
`mlruns/`) and writes the serving encoders to `outputs/models/`. For XGBoost it also registers the
calibrated model as `credit_risk_pd_model@champion` and **overwrites** `models/champion.joblib`,
`models/champion_metadata.json` and the encoders in `models/`. It takes a little over 2 minutes. The v5
run's log, abridged:

```
INFO Vintage boundaries — train: 2007-06-01 to 2015-05-01 | val: 2015-05-01 to 2015-10-01 | test: 2015-10-01 to 2016-01-01
INFO Metrics: {'roc_auc': 0.712991796836059, 'ks_statistic': 0.30906826271671534, 'gini_coefficient': 0.4259835936721179, ...}
INFO Brier score — raw: 0.1950 | isotonic-calibrated: 0.1164
INFO Score PSI (train vs test): 0.0439
INFO Registered credit_risk_pd_model v5 as 'champion'
```

The version number increments with each XGBoost run registered in your local store.

## 3. Serve

```bash
make serve
```

Starts the API on <http://localhost:8000>. At startup it loads the model from `models/champion.joblib`,
the serving encoders from `outputs/models/`, and the version from the MLflow registry alias `champion`.

**Fresh clone:** `outputs/models/` and the MLflow store are not committed, so `make serve` stops at startup
with `FileNotFoundError: .../outputs/models/category_vocab.json`, and with only the encoders present, with
`MlflowException: Registered Model with name=credit_risk_pd_model not found`. Run `make train` (with
`data/raw/loan.csv` in place) once before `make serve`. The Streamlit dashboard does not need this; it runs
from the committed `models/` files alone (`uv run streamlit run streamlit_app.py`).

## 4. Score a request

```bash
curl http://localhost:8000/health
```

```json
{"status":"ok","model_version":"5"}
```

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{
    "loan_amnt": 15000, "term": "36 months", "int_rate": 13.5, "installment": 450.0,
    "grade": "B", "sub_grade": "B3", "emp_length": "5 years", "home_ownership": "RENT",
    "annual_inc": 65000, "verification_status": "Verified", "purpose": "debt_consolidation",
    "dti": 18.5, "delinq_2yrs": 0, "earliest_cr_line": "Jan-2010", "inq_last_6mths": 1,
    "open_acc": 8, "pub_rec": 0, "revol_bal": 12000, "revol_util": 45.0, "total_acc": 20,
    "initial_list_status": "w", "application_type": "Individual"
  }'
```

Response from champion v5 (formatted):

```json
{
  "pd": 0.10189740359783173,
  "risk_band": "Medium",
  "decision": "Approve",
  "top_reasons": [
    {"feature": "sub_grade", "value": "B3", "direction": "decreases_risk", "magnitude": 0.2558036744594574},
    {"feature": "grade", "value": "B", "direction": "decreases_risk", "magnitude": 0.0739867091178894},
    {"feature": "annual_inc", "value": 65000.0, "direction": "decreases_risk", "magnitude": 0.06516166031360626},
    {"feature": "home_ownership", "value": "RENT", "direction": "increases_risk", "magnitude": 0.06372684240341187},
    {"feature": "total_bc_limit", "value": 13700.0, "direction": "decreases_risk", "magnitude": 0.051587771624326706}
  ]
}
```

A PD of 0.102 lands in the "Medium" band (0.10 to 0.15, a relative quintile band) and is approved because
it is below the absolute 0.20 approve cut-off. `total_bc_limit` is not part of the request; its value is the
training median used as the serving default.

A malformed request returns `422` with per-field errors:

```bash
curl -X POST http://localhost:8000/score -H "Content-Type: application/json" -d '{"loan_amnt": -5}'
```

## 5. Docker and Compose

```bash
make docker-build    # credit-risk-api:latest, about 2.8 GB
make docker-run      # API on :8000
```

The image contains only `src/` and its dependencies. `make docker-run` mounts `mlflow.db` (read-only),
`mlruns/` (read-write, at the same absolute path as on the host, because `mlflow.db` records artifact
locations as absolute paths) and `outputs/models/` (read-only), and the container loads the registered
`champion` model. So it needs the same local `make train` outputs as `make serve`. `/health` and `/score`
return the same JSON as in section 4.

To run the API together with PostgreSQL:

```bash
make compose-up                      # api on :8000, postgres on :5432
POSTGRES_PORT=5433 make compose-up   # if 5432 is already taken on the host
make compose-down
```

Use the make targets rather than `docker compose up` directly: `compose-up` sets the `PROJECT_ROOT`, `UID`
and `GID` variables the compose file relies on.

## 6. PostgreSQL warehouse

```bash
cp .env.example .env     # CREDIT_RISK_DATABASE_URL; change the port to 5433 if you used POSTGRES_PORT=5433
make compose-up          # Postgres applies sql/schema.sql on first start
make load-db             # needs data/raw/loan.csv
```

`make load-db` scores the modelling window with the committed champion and replaces the contents of
`fact_loans`. Expected row counts by split: train 489,785, val 104,954, test 104,955. The named queries in
`sql/risk_analysis_queries.sql` and `sql/portfolio_monitoring_queries.sql` run against it; notebook 07 runs
three of them. To query by hand:

```bash
docker compose exec postgres psql -U credit_risk -d credit_risk -c "select split, count(*) from fact_loans group by 1"
```

## 7. Figures

```bash
make figures
```

Redraws `docs/figures/calibration_xgboost.png`, `shap_summary.png` and `shap_bar.png` from the committed
champion on rebuilt model matrices (needs `data/raw/loan.csv`).

## 8. Tests and lint

```bash
make test      # full pytest suite, including the docs guard tests
make lint      # ruff check
uv run ruff format --check .
```

The PostgreSQL integration tests are skipped unless `CREDIT_RISK_DATABASE_URL` is set in the environment
(a `.env` file is not enough); they work in a throwaway schema and never touch `fact_loans`.

## 9. Other targets

```bash
make evaluate MODEL_PATH=outputs/models/xgboost_<timestamp>.pkl   # re-evaluate a saved model
make explain MODEL_PATH=outputs/models/xgboost_<timestamp>.pkl    # SHAP plots for a saved model
make export-champion                                               # re-export the MLflow champion to models/
make monitor                                                       # Evidently drift report
make mlflow-ui                                                     # http://localhost:5000
```

If the MLflow UI runs out of memory with its default 4 workers, start it with one:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000 --workers 1
```

## 10. Recording the API demo

A 60 to 90 second screen recording. [peek](https://github.com/phw/peek) records a window region straight to
GIF; [asciinema](https://asciinema.org/) (`asciinema rec demo.cast`) gives a terminal-only cast.

Before recording, open the MLflow UI in a browser tab (`compose-up` does not start it):

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000 --workers 1
```

Then record, in order:

```bash
make compose-up          # or: POSTGRES_PORT=5433 make compose-up
curl http://localhost:8000/health
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{
    "loan_amnt": 15000, "term": "36 months", "int_rate": 13.5, "installment": 450.0,
    "grade": "B", "sub_grade": "B3", "emp_length": "5 years", "home_ownership": "RENT",
    "annual_inc": 65000, "verification_status": "Verified", "purpose": "debt_consolidation",
    "dti": 18.5, "delinq_2yrs": 0, "earliest_cr_line": "Jan-2010", "inq_last_6mths": 1,
    "open_acc": 8, "pub_rec": 0, "revol_bal": 12000, "revol_util": 45.0, "total_acc": 20,
    "initial_list_status": "w", "application_type": "Individual"
  }'
```

- Open <http://localhost:8000/docs> and expand `POST /score` to show the `LoanApplication` schema.
- Switch to the MLflow tab and open run `xgboost_20261201T165710Z` to show its metrics and parameters.

Clean up off camera:

```bash
make compose-down
```
