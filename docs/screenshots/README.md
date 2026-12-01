# Screenshots

Referenced from the main [README](../../README.md). All four show champion **model version 5**
(XGBoost + isotonic calibration, MLflow run `xgboost_20261201T165710Z`, registered as
`credit_risk_pd_model` v5, trained under Python 3.11 with xgboost 3.2.0). They were captured with
headless Chrome at a 1400x900 viewport, device scale 1, using the default dashboard inputs / the
sample request from [RUNBOOK.md](../RUNBOOK.md#4-score-a-request).

| File | Command | What it shows |
| --- | --- | --- |
| `dashboard-overview.png` | `uv run streamlit run streamlit_app.py --server.headless true` | Sidebar champion metadata (metrics, decision thresholds, risk band edges) plus a scored application (PD, risk band, decision, top reasons) |
| `api-swagger.png` | `make serve`, then `http://localhost:8000/docs` | `POST /score` expanded with the `LoanApplication` request schema |
| `api-swagger-response.png` | same as above, "Try it out" + Execute | The 200 response for the sample request |
| `mlflow-ui.png` | `make mlflow-ui`, then the champion run's Overview tab | Run metrics and parameters (page zoomed to 75%, cropped to the left column) |

The dashboard and the API return the same result for the same inputs: PD 10.2%, risk band
"Medium", decision "Approve" (approve below 0.20, reject at or above 0.35; band edges
0.07 / 0.10 / 0.15 / 0.22).

The figures in [`docs/figures/`](../figures/) (calibration curve, SHAP summary and bar plots) are
drawn from the same committed champion with `make figures`.
