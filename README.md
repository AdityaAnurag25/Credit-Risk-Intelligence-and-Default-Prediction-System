# Credit Risk Intelligence & Default Prediction System

[![CI](https://github.com/AdityaAnurag25/Credit-Risk-Intelligence-and-Default-Prediction-System/actions/workflows/ci.yml/badge.svg)](https://github.com/AdityaAnurag25/Credit-Risk-Intelligence-and-Default-Prediction-System/actions/workflows/ci.yml)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://credit-risk-intelligence-and-default-prediction-system-ifci7wa.streamlit.app/)

**Live dashboard:** <https://credit-risk-intelligence-and-default-prediction-system-ifci7wa.streamlit.app/>

## Overview

A probability-of-default (PD) model for LendingClub consumer loans, packaged the way a lender would run it:
a time-validated, calibrated XGBoost champion; a FastAPI scoring service that returns a PD, a risk band, a
lending decision and adverse-action-style reasons; a Streamlit dashboard; MLflow tracking and registry; a
PostgreSQL reporting warehouse; Evidently drift monitoring; and CI. All pipeline logic lives in
`src/credit_risk/`; the notebooks in `notebooks/` are narrated drivers over that same code.

## Problem framing

Estimate, at application time, the probability that a loan will be charged off rather than fully paid.
Only information available before issuance may be used, and the model is validated the way it would be
deployed: trained on older vintages and tested on later ones.

- **Target:** `Charged Off` = 1, `Fully Paid` = 0. Loans still current or otherwise unresolved are excluded.
- **Unit:** one loan application (individual applications only).
- **Outputs:** a calibrated PD, a risk band, and an Approve / Manual Review / Reject decision.

## Dataset

[LendingClub Loan Data](https://www.kaggle.com/datasets/adarshsng/lending-club-loan-data-csv) (Kaggle,
`adarshsng/lending-club-loan-data-csv`): 145 columns, loans issued 2007-06 to 2018-12. Download it and place
the CSV at `data/raw/loan.csv`. Raw and processed data are gitignored. This export has no FICO columns.

After the label-maturity filter, the modelling window holds **699,694** resolved loans.

## Setup

Python **3.11** is pinned in `.python-version` (CI and the Docker image also use 3.11). Install
[uv](https://docs.astral.sh/uv/), then:

```bash
uv sync                      # same as `make install`
uv run nbstripout --install  # once per clone: strip notebook outputs on commit
uv run pre-commit install    # once per clone: ruff, ruff-format, end-of-file, whitespace, large files, nbstripout
make test
```

## Usage

| Target | What it does |
|---|---|
| `make install` | `uv sync`: create `.venv` from `uv.lock` |
| `make lint` | `ruff check .` |
| `make format` | `ruff format .` |
| `make test` | Run the pytest suite |
| `make train` | Train on `data/raw/loan.csv` (`MODEL=xgboost` default, or `logistic` / `random_forest`) and log to MLflow; XGBoost is registered as `champion` and exported to `models/` |
| `make evaluate` | Re-evaluate a saved model on the rebuilt test split (`MODEL_PATH=outputs/models/<file>.pkl`) |
| `make explain` | SHAP global and local explanations for a saved model (`MODEL_PATH=...`) |
| `make export-champion` | Re-export the MLflow `champion` model and its serving encoders to `models/` |
| `make figures` | Redraw `docs/figures/*.png` from the committed champion (needs `data/raw/loan.csv`) |
| `make load-db` | Score the modelling window with the committed champion and load it into PostgreSQL |
| `make mlflow-ui` | MLflow UI on <http://localhost:5000> |
| `make serve` | FastAPI service on <http://localhost:8000> |
| `make monitor` | Evidently drift report to `outputs/monitoring/drift_report.html` |
| `make docker-build` | Build the `credit-risk-api:latest` image |
| `make docker-run` | Run the image with the local MLflow store mounted |
| `make compose-up` | Start the API and PostgreSQL with Docker Compose |
| `make compose-down` | Stop the Compose stack |
| `make clean` | Remove caches |

Step-by-step commands and expected outputs: [docs/RUNBOOK.md](docs/RUNBOOK.md).

## Model performance

Champion **v5**: XGBoost with isotonic calibration (`models/champion_metadata.json`, MLflow run
`xgboost_20261201T165710Z`, registered as `credit_risk_pd_model` v5).

| Metric (test split) | Value |
|---|---|
| ROC-AUC | 0.713 |
| KS statistic | 0.309 |
| Gini coefficient | 0.426 |
| Brier score, raw → isotonic-calibrated | 0.1950 → 0.1164 |
| Brier score of always predicting the training base rate (14.9%) | 0.1258 |

AUC, KS and Gini are computed on the raw XGBoost score; isotonic calibration is monotonic but creates ties,
so the calibrated PD's AUC is 0.7127. Per-vintage AUC of the calibrated PD on the four test months ranges
from 0.706 (2015-10) to 0.717 (2016-01).

**Model comparison** (same 699,694 loans, split and 77 features; test split):

| Model | ROC-AUC | KS | Gini | Brier raw → calibrated |
|---|---|---|---|---|
| Logistic Regression (`class_weight="balanced"`) | 0.704 | 0.295 | 0.408 | 0.1962 → 0.1172 |
| Random Forest (`class_weight="balanced"`, depth 10) | 0.704 | 0.296 | 0.408 | 0.1931 → 0.1173 |
| **XGBoost** (`scale_pos_weight`, champion v5) | **0.713** | **0.309** | **0.426** | **0.1950 → 0.1164** |

The Logistic Regression and Random Forest runs are `logistic_20261201T144100Z` and
`random_forest_20261201T144556Z` in the local MLflow store.

**Evaluation window.** A chronological 70 / 15 / 15 split on `issue_d` over the 699,694 mature loans:

| Split | Issue months | Rows | Default rate |
|---|---|---|---|
| Train | 2007-06 to 2015-05 | 489,785 | 14.9% |
| Validation (calibration, policy) | 2015-05 to 2015-10 | 104,954 | 14.7% |
| Test | 2015-10 to 2016-01 | 104,955 | 14.8% |

The split is positional, so each boundary month is shared by two splits. Validation and test contain only
36-month loans (see label maturity below).

**Figures** (drawn from the committed champion by `make figures`):
[calibration curve](docs/figures/calibration_xgboost.png) ·
[SHAP summary](docs/figures/shap_summary.png) ·
[SHAP importance](docs/figures/shap_bar.png)

## Modelling notes

**Leakage.** `src/credit_risk/data/leakage.py` lists 40 post-issuance columns (payments, recoveries,
outstanding principal, last-payment and last-credit-pull dates, hardship, settlement, `pymnt_plan`, and
`funded_amnt` / `funded_amnt_inv`); 38 of them are present in this export (`last_fico_range_high` / `_low`
are not). They are dropped before feature engineering. Three hardship-program fields lack the `hardship_`
prefix and are listed explicitly: `deferral_term`, `payment_plan_start_date` and
`orig_projected_additional_accrued_interest`.

Four more columns are excluded by design, not for leakage:

| Column | Reason |
|---|---|
| `desc` | Free text; would only become arbitrary integer codes, and is not collected at serving time |
| `title` | Free text; same reason |
| `zip_code` | Geographic proxy for protected characteristics (fair lending) |
| `addr_state` | Geographic proxy for protected characteristics (fair lending) |

**Label maturity, term-aware.** Only resolved loans carry a label, and in recent vintages most loans are still
open, so the resolved subset over-represents early defaults and early prepayments. The training window keeps a
vintage only while at least 90% of its loans are resolved, which happens at different dates for each term:
36-month loans issued up to **2016-01**, 60-month loans up to **2014-01** (`settings.maturity_cutoffs`,
analysis in notebook 01).

**Features.** Application-time loan, borrower and bureau fields plus 12 engineered features (income-to-loan,
utilisation / DTI / inquiry buckets, employment stability, credit-history length, delinquency risk, loan-size
quartile, balance- and instalment-to-income, a credit-exposure score). The champion uses **77** features.
28 later-introduced bureau and co-applicant columns were entirely missing in the training vintages and 3 were
constant (`policy_code`, `application_type`, `disbursement_method`); all 31 are dropped.

**Train-only preprocessing and train/serve parity.** The split happens before anything is fitted:
loan-size quartile edges (7,125 / 11,400 / 18,000), median fills and category vocabularies are learned from
the training rows only (`ModelMatrixPreprocessor`) and exported as `models/category_vocab.json`,
`feature_defaults.json` and `loan_size_bins.json`. The API and dashboard encode with the same function, and
`tests/api/test_train_serve_parity.py` checks that a record encoded by the training path and by the serving
path comes out identical.

**Class imbalance.** About 15% of loans default. XGBoost uses `scale_pos_weight` = 5.71 (the training
negative/positive ratio); Logistic Regression and Random Forest use `class_weight="balanced"`. No resampling.

**Calibration.** Isotonic regression fitted on the validation split (`CalibratedClassifierCV` with
`FrozenEstimator`) and scored on test: Brier 0.1950 → 0.1164, against 0.1258 for a constant base-rate
forecast. MLflow also logs score PSI (train vs test 0.044) and PSI for the top features.

## Decision policy

Set in `src/credit_risk/config.py` and applied by `src/credit_risk/policy.py`, shared by the API, the
dashboard and batch scoring.

- **Decisions are absolute PD cut-offs:** Approve if PD < 0.20, Reject if PD ≥ 0.35, otherwise Manual Review.
  0.35 is the validation cut-off above which the segment defaults at about 40%, rounded down.
- **Risk bands are relative:** the edges 0.07 / 0.10 / 0.15 / 0.22 are rounded quintiles of the validation
  PD, so each band holds roughly a fifth of the book (24 / 15 / 17 / 20 / 24% on validation).

The two answer different questions (where an applicant ranks vs. whether the PD is acceptable), so they need
not line up: a PD of 0.10 sits in the middle quintile, "Medium", and is still well below the 0.20 approve
cut-off, so it is approved. All Very Low, Low and Medium loans are approved; High splits between Approve
and Manual Review; Very High splits between Manual Review and Reject.

**Decisions on the test split** (104,955 loans):

| Decision | PD range | Loans | Share | Default rate | Mean PD |
|---|---|---|---|---|---|
| Approve | < 0.20 | 82,270 | 78.4% | 10.6% | 10.2% |
| Manual Review | 0.20 to 0.35 | 19,732 | 18.8% | 27.7% | 26.4% |
| Reject | ≥ 0.35 | 2,953 | 2.8% | 43.3% | 40.2% |

**Risk bands on the test split:**

| Band | PD range | Loans | Share | Default rate | Mean PD |
|---|---|---|---|---|---|
| Very Low | < 0.07 | 27,048 | 25.8% | 4.4% | 4.3% |
| Low | 0.07 to 0.10 | 16,817 | 16.0% | 9.1% | 8.8% |
| Medium | 0.10 to 0.15 | 18,029 | 17.2% | 13.1% | 12.1% |
| High | 0.15 to 0.22 | 20,648 | 19.7% | 18.0% | 17.4% |
| Very High | ≥ 0.22 | 22,413 | 21.4% | 29.8% | 28.3% |

Source: notebook 06's test-split scores (`outputs/predictions/risk_scores.csv`).

## Deployment

| Target | How | What it needs |
|---|---|---|
| Streamlit dashboard | Streamlit Community Cloud, entrypoint `streamlit_app.py` | Only the committed `models/` files. Select **Python 3.11** in the app's advanced settings. Dependencies come from `requirements.txt`, exported from `uv.lock` (regeneration command at the top of the file). |
| API, local | `make serve` | A local `make train` run first (see below) |
| API, Docker | `make docker-build`, then `make docker-run` or `make compose-up` | The same local training outputs, mounted into the container |

**API.** `GET /health` returns the status and the champion's registry version; `POST /score` takes a
`LoanApplication` and returns `{pd, risk_band, decision, top_reasons}`, where the reasons are the five
largest SHAP contributions. Interactive docs at <http://localhost:8000/docs>.

**What the API needs before it starts.** At startup it reads the serving encoders from `outputs/models/`
and the champion's version from the MLflow registry (`mlflow.db`, alias `champion`); it loads the model
itself from `models/champion.joblib` when that file exists. `outputs/models/` and the MLflow store are not
committed, so in a fresh clone `make serve` fails until `make train` (XGBoost, needs `data/raw/loan.csv`)
has run. That run also overwrites `models/champion.joblib` and `models/champion_metadata.json` with the new
model. The Docker image contains only `src/` and its dependencies; `make docker-run` and `make compose-up`
mount `mlflow.db`, `mlruns/` and `outputs/models/`, and the container loads the registered `champion` model.

## Portfolio warehouse

`make load-db` scores every loan in the modelling window with the committed champion and loads it into the
PostgreSQL table `fact_loans` (`sql/schema.sql`): 699,694 rows, labelled `train` / `val` / `test`, with
application-time fields, the calibrated PD, risk band and decision.

```bash
cp .env.example .env               # sets CREDIT_RISK_DATABASE_URL
make compose-up                    # Postgres applies sql/schema.sql on first start
make load-db                       # needs data/raw/loan.csv
```

If port 5432 is already taken, start Compose with `POSTGRES_PORT=5433 make compose-up` and change the
port in `CREDIT_RISK_DATABASE_URL` to 5433.

| File | Query | Question it answers |
|---|---|---|
| `sql/risk_analysis_queries.sql` | `default_rate_by_vintage_and_term` | How the realised default rate and mean PD move across issue years, per term |
| | `calibration_by_grade` | Whether mean PD matches the default rate within each grade on test |
| | `decision_policy_summary_test` | Share and default rate of each decision tier on test |
| | `band_monotonicity_test` | Whether the default rate rises with every risk band on test |
| | `default_rate_by_purpose_and_home_ownership` | Riskiest purposes and housing situations, and whether PD ranks them the same way |
| | `riskiest_and_safest_segments` | Highest- and lowest-default sub-grade × purpose segments (≥ 500 loans) |
| `sql/portfolio_monitoring_queries.sql` | `exposure_by_risk_band` | Loan count, exposure and interest rate per risk band |
| | `dti_segmentation` | Whether default rate and PD rise with debt-to-income |
| | `pd_vs_default_by_band` | Whether PD matches the realised default rate within each band |

Notebook `07_portfolio_warehouse.ipynb` builds the scored frame, loads it and runs three of these queries.

## Screenshots

| Dashboard | Swagger UI | Swagger response | MLflow UI |
|---|---|---|---|
| ![Dashboard](docs/screenshots/dashboard-overview.png) | ![Swagger UI](docs/screenshots/api-swagger.png) | ![Swagger response](docs/screenshots/api-swagger-response.png) | ![MLflow UI](docs/screenshots/mlflow-ui.png) |

All four were captured against champion v5; see [docs/screenshots/README.md](docs/screenshots/README.md) for
how each was taken.

## Project structure

```
.
├── .github/workflows/     # ci.yml (lint, format, tests, smoke training, docker build), drift.yml (weekly)
├── .streamlit/            # Streamlit config; secrets template
├── data/                  # raw/ and processed/ (gitignored)
├── docs/
│   ├── RUNBOOK.md         # reproduction commands and expected outputs
│   ├── figures/           # calibration curve, SHAP plots
│   └── screenshots/       # dashboard, Swagger UI, MLflow UI
├── models/                # committed champion: champion.joblib, metadata, serving encoders
├── notebooks/             # 01 audit, 02 cleaning, 03 EDA, 04 features, 05 training, 06 evaluation, 07 warehouse
├── outputs/               # reference/current drift snapshots (committed); models, figures, predictions (gitignored)
├── reports/               # project_summary.md
├── scripts/               # train, evaluate, explain, export_champion, make_figures, load_warehouse, monitor, smoke_train
├── sql/                   # schema.sql, risk analysis and portfolio monitoring queries
├── src/credit_risk/
│   ├── api/               # FastAPI app, request/response schemas, serving feature row
│   ├── dashboard/         # Streamlit app
│   ├── data/              # loading, cleaning, audit, leakage list, label maturity
│   ├── features/          # feature engineering
│   ├── models/            # preprocessing, training, calibration, evaluation, SHAP, decision tables
│   ├── monitoring/        # Evidently drift report
│   ├── validation/        # KS, Gini, PSI, lift; time-based split
│   ├── config.py          # settings (pydantic-settings, CREDIT_RISK_ env prefix)
│   ├── policy.py          # risk bands and decisions
│   └── warehouse.py       # scored-loan frame and PostgreSQL loader
├── tests/                 # pytest suite, mirrors src/ (+ docs guard tests)
├── Dockerfile             # multi-stage: uv builder, slim runtime
├── docker-compose.yml     # api + postgres
├── Makefile
├── pyproject.toml / uv.lock
├── requirements.txt       # uv export for Streamlit Community Cloud
└── streamlit_app.py       # Streamlit entrypoint
```

## Tech stack

From `pyproject.toml`, versions as locked for Python 3.11:

| Area | Libraries |
|---|---|
| Data and modelling | pandas 2.3, numpy 2.4, scikit-learn 1.9, xgboost 3.2, shap 0.51 |
| Tracking and monitoring | mlflow 3.14, evidently 0.7 |
| Serving | fastapi 0.139, uvicorn 0.51, pydantic 2.13, pydantic-settings 2.14, streamlit 1.59 |
| Storage | sqlalchemy 2.0, psycopg2-binary 2.9, PostgreSQL 16 (Docker) |
| Other | joblib, matplotlib, python-dotenv |
| Development | ruff, mypy, pytest, pytest-cov, httpx, pre-commit, nbstripout, jupyterlab, seaborn |

## Known limitations

- No out-of-time test for 60-month loans: their latest mature vintage (2014-01) falls in the training split.
- Joint applications are unsupported; the API rejects them.
- 28 later-introduced bureau and co-applicant features were all-missing in training and were dropped.
- The test window is short (2015-10 to 2016-01) and holds only 36-month loans.
- The split boundaries are positional, so each boundary month is shared between two splits.
- Post-2016 vintages are excluded because their labels are immature; fixed-horizon labels are future work.
- The decision thresholds are not profit-optimised.
- Fairness is not audited beyond excluding `zip_code` and `addr_state`.
- Isotonic calibration can output a PD of exactly 0 or 1.
- The warehouse `loan_id` is the CSV row number, not a LendingClub identifier.
- The band edges were rounded from the previous champion's quintiles; on validation the bands hold
  24 / 15 / 17 / 20 / 24% of loans.

## License

[MIT](LICENSE) © 2026 Aditya Anurag
