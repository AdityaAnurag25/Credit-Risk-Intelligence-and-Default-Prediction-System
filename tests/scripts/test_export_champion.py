import importlib.util
import json
from pathlib import Path

import mlflow
import pytest

from credit_risk.config import settings
from credit_risk.models.train import run_training

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "synthetic_lending.csv"
FIXTURE_CUTOFFS = {"36 months": "2016-12", "60 months": "2016-06"}


def _load_export_script():
    spec = importlib.util.spec_from_file_location(
        "export_champion", REPO_ROOT / "scripts" / "export_champion.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


export_champion = _load_export_script()


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    outputs_models = tmp_path / "outputs" / "models"
    monkeypatch.setattr(settings, "models_dir", tmp_path / "models")
    monkeypatch.setattr(settings, "outputs_dir", tmp_path / "outputs")
    monkeypatch.setattr(settings, "category_vocab_path", outputs_models / "category_vocab.json")
    monkeypatch.setattr(settings, "feature_defaults_path", outputs_models / "feature_defaults.json")
    monkeypatch.setattr(settings, "loan_size_bins_path", outputs_models / "loan_size_bins.json")
    monkeypatch.setattr(settings, "mlflow_tracking_uri", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setattr(settings, "mlflow_experiment_name", "test_export_champion")
    monkeypatch.setattr(settings, "mlflow_registered_model_name", "test_export_champion_model")
    monkeypatch.setattr(settings, "maturity_cutoffs", FIXTURE_CUTOFFS)


def test_maturity_cutoffs_from_params_maps_param_names_back_to_terms():
    params = {
        "maturity_cutoff_60_months": "2014-01",
        "maturity_cutoff_36_months": "2016-01",
        "n_train": "100",
    }

    assert export_champion.maturity_cutoffs_from_params(params) == {
        "36 months": "2016-01",
        "60 months": "2014-01",
    }


def test_maturity_cutoffs_from_params_is_none_for_runs_without_them():
    assert export_champion.maturity_cutoffs_from_params({"n_train": "100"}) is None


def _export_after_removing_local_artifacts() -> dict:
    metadata_path = settings.models_dir / "champion_metadata.json"
    metadata_path.unlink()
    (settings.models_dir / "champion.joblib").unlink()

    export_champion.main()

    return json.loads(metadata_path.read_text())


def test_export_writes_cutoffs_from_the_champion_run(isolated_settings):
    run_training("xgboost", str(FIXTURE_PATH), apply_maturity_filter=True)

    metadata = _export_after_removing_local_artifacts()

    assert metadata["maturity_cutoffs"] == FIXTURE_CUTOFFS
    assert metadata["model_version"] == "1"
    assert (settings.models_dir / "champion.joblib").exists()
    for name in ("category_vocab.json", "feature_defaults.json", "loan_size_bins.json"):
        assert (settings.models_dir / name).exists()


def test_export_still_works_for_runs_without_cutoff_params(isolated_settings):
    run_training("xgboost", str(FIXTURE_PATH), apply_maturity_filter=False)
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    run_id = (
        mlflow.MlflowClient()
        .get_model_version_by_alias(settings.mlflow_registered_model_name, "champion")
        .run_id
    )
    assert not any(k.startswith("maturity_cutoff_") for k in mlflow.get_run(run_id).data.params)

    metadata = _export_after_removing_local_artifacts()

    assert "maturity_cutoffs" not in metadata
    assert metadata["feature_names"]


def test_exported_metadata_json_ends_with_a_newline(isolated_settings):
    run_training("xgboost", str(FIXTURE_PATH), apply_maturity_filter=True)

    _export_after_removing_local_artifacts()

    text = (settings.models_dir / "champion_metadata.json").read_text()
    assert text.endswith("}\n")
