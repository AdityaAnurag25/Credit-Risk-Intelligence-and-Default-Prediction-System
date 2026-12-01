# Screenshots

Referenced from the main [README](../../README.md). All four show champion **model version 4**
(XGBoost + isotonic calibration, MLflow run `xgboost_20261201T143752Z`, registered as
`credit_risk_pd_model` v4). They were captured with headless Chrome at a 1400x900 viewport,
device scale 1, using the default dashboard inputs / the sample request from
[RUNBOOK.md](../RUNBOOK.md#4-score-a-request).

| File | Command | What it shows |
| --- | --- | --- |
| `dashboard-overview.png` | `uv run streamlit run streamlit_app.py --server.headless true` | Sidebar champion metadata plus a scored application (PD, risk band, decision, top reasons) |
| `api-swagger.png` | `make serve`, then `http://localhost:8000/docs` | `POST /score` expanded with the `LoanApplication` request schema |
| `api-swagger-response.png` | same as above, "Try it out" + Execute | The 200 response for the sample request |
| `mlflow-ui.png` | `make mlflow-ui`, then the champion run's Overview tab | Run metrics and parameters (page zoomed to 75%, cropped to the left column) |

The dashboard and the API return the same PD (10.4%) for the same inputs.

On a Python 3.14 environment MLflow 3.14's UI server fails to start
(`ImportError: cannot import name 'Traversable' from 'importlib.abc'`), so `mlflow-ui.png` was taken with
the same MLflow version under Python 3.12, against the same tracking store:

```bash
uvx --python 3.12 --from mlflow==3.14.0 mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```
