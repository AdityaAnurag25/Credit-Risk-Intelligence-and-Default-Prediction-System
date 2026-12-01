from pathlib import Path

import pandas as pd
import pyarrow as pa
import pytest
from streamlit.testing.v1 import AppTest

from credit_risk.config import settings
from credit_risk.dashboard.app import format_reasons_for_display
from credit_risk.models.train import run_training

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic_lending.csv"
APP_PATH = Path(__file__).resolve().parents[2] / "streamlit_app.py"


@pytest.fixture
def champion_env(tmp_path, monkeypatch):
    """Train a real (tiny) champion into an isolated models_dir/mlflow store.

    Exercises the exact code path `make train` uses in production — including
    `export_champion_artifact` and `export_serving_encoders` — rather than
    hand-crafting joblib/json fixtures that could drift from what training
    actually produces.
    """
    monkeypatch.setattr(settings, "models_dir", tmp_path / "models")
    monkeypatch.setattr(settings, "outputs_dir", tmp_path / "outputs")
    monkeypatch.setattr(
        settings, "category_vocab_path", tmp_path / "outputs" / "models" / "category_vocab.json"
    )
    monkeypatch.setattr(
        settings,
        "feature_defaults_path",
        tmp_path / "outputs" / "models" / "feature_defaults.json",
    )
    monkeypatch.setattr(
        settings, "loan_size_bins_path", tmp_path / "outputs" / "models" / "loan_size_bins.json"
    )
    monkeypatch.setattr(settings, "mlflow_tracking_uri", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setattr(settings, "mlflow_experiment_name", "test_dashboard_experiment")
    monkeypatch.setattr(settings, "mlflow_registered_model_name", "test_dashboard_model")

    run_training(
        model_name="xgboost",
        data_path=str(FIXTURE_PATH),
        train_frac=0.7,
        val_frac=0.15,
        apply_maturity_filter=False,
    )


def test_dashboard_shows_error_when_no_champion_model(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "models_dir", tmp_path / "models")

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()

    assert not at.exception
    assert any("No champion model found" in error.value for error in at.error)


def test_dashboard_scores_an_application_end_to_end(champion_env):
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()

    assert not at.exception
    assert not at.error

    at.button[0].click().run()

    assert not at.exception
    metric_labels = [metric.label for metric in at.metric]
    assert "Probability of default" in metric_labels
    assert "Risk band" in metric_labels
    assert "Decision" in metric_labels
    reasons_table = at.dataframe[0].value
    assert all(isinstance(value, str) for value in reasons_table["value"])


def test_format_reasons_for_display_casts_mixed_values_to_str():
    reasons = pd.DataFrame(
        {
            "feature": ["sub_grade", "total_bc_limit"],
            "value": [3.0, 15000.0],
            "shap_value": [-0.26, -0.03],
            "direction": ["decreases_risk", "decreases_risk"],
            "magnitude": [0.26, 0.03],
        }
    )

    display = format_reasons_for_display(reasons, {"sub_grade": "B3", "loan_amnt": 15000})

    assert list(display.columns) == ["feature", "value", "direction", "magnitude"]
    assert list(display["value"]) == ["B3", "15000.0"]
    # Mixed str/float in one column is what made pyarrow raise ArrowTypeError
    # inside st.dataframe; the cast column must serialise cleanly.
    table = pa.Table.from_pandas(display)
    assert table.schema.field("value").type == pa.string()
