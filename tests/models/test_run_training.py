import json
from pathlib import Path

import mlflow
import pytest

from credit_risk.config import settings
from credit_risk.data import clean_and_label, filter_mature_vintages, load_raw_data
from credit_risk.models.train import run_training

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic_lending.csv"
FIXTURE_CUTOFFS = {"36 months": "2016-12", "60 months": "2016-06"}


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "models_dir", tmp_path / "models")
    monkeypatch.setattr(settings, "outputs_dir", tmp_path / "outputs")
    monkeypatch.setattr(
        settings, "category_vocab_path", tmp_path / "outputs" / "models" / "category_vocab.json"
    )
    monkeypatch.setattr(
        settings, "feature_defaults_path", tmp_path / "outputs" / "models" / "feature_defaults.json"
    )
    monkeypatch.setattr(
        settings, "loan_size_bins_path", tmp_path / "outputs" / "models" / "loan_size_bins.json"
    )
    monkeypatch.setattr(settings, "mlflow_tracking_uri", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setattr(settings, "mlflow_experiment_name", "test_run_training")
    monkeypatch.setattr(settings, "mlflow_registered_model_name", "test_run_training_model")
    monkeypatch.setattr(settings, "maturity_cutoffs", FIXTURE_CUTOFFS)


def _last_run_params() -> dict[str, str]:
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    runs = mlflow.search_runs(
        experiment_names=[settings.mlflow_experiment_name],
        order_by=["start_time DESC"],
        max_results=1,
        output_format="list",
    )
    return runs[0].data.params


def _resolved_rows() -> int:
    return len(clean_and_label(load_raw_data(FIXTURE_PATH)))


def test_run_training_without_maturity_filter(isolated_settings):
    metrics = run_training("logistic", str(FIXTURE_PATH), apply_maturity_filter=False)

    assert 0 <= metrics["roc_auc"] <= 1
    params = _last_run_params()
    assert params["maturity_filter_applied"] == "False"
    assert int(params["n_rows"]) == _resolved_rows()
    assert not any(key.startswith("maturity_cutoff_") for key in params)
    edges = [float(params[f"loan_size_edge_{i}"]) for i in (1, 2, 3)]
    assert edges == json.loads(settings.loan_size_bins_path.read_text())
    assert params["n_dropped_all_missing"] == "0"


def test_run_training_with_maturity_filter_logs_cutoffs_and_shrinks_rows(isolated_settings):
    expected_rows = len(
        filter_mature_vintages(clean_and_label(load_raw_data(FIXTURE_PATH)), FIXTURE_CUTOFFS)
    )

    run_training("logistic", str(FIXTURE_PATH), apply_maturity_filter=True)

    params = _last_run_params()
    assert params["maturity_filter_applied"] == "True"
    assert params["maturity_cutoff_36_months"] == "2016-12"
    assert params["maturity_cutoff_60_months"] == "2016-06"
    n_rows = int(params["n_rows"])
    assert n_rows == expected_rows
    assert n_rows < _resolved_rows()
    assert int(params["n_train"]) + int(params["n_val"]) + int(params["n_test"]) == n_rows
    assert params["test_end"] <= "2016-12-01"
