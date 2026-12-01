from pathlib import Path

import pandas as pd
import pytest

from credit_risk.config import settings
from credit_risk.models.train import run_training
from credit_risk.warehouse import build_scored_loans

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic_lending.csv"


@pytest.fixture(scope="module")
def tiny_champion_dir(tmp_path_factory) -> Path:
    """Train a real (tiny) champion on the synthetic fixture into an isolated models_dir."""
    tmp_path = tmp_path_factory.mktemp("warehouse")
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(settings, "models_dir", tmp_path / "models")
        monkeypatch.setattr(settings, "outputs_dir", tmp_path / "outputs")
        for name in ("category_vocab", "feature_defaults", "loan_size_bins"):
            monkeypatch.setattr(
                settings, f"{name}_path", tmp_path / "outputs" / "models" / f"{name}.json"
            )
        monkeypatch.setattr(settings, "mlflow_tracking_uri", f"sqlite:///{tmp_path / 'mlflow.db'}")
        monkeypatch.setattr(settings, "mlflow_experiment_name", "test_warehouse_experiment")
        monkeypatch.setattr(settings, "mlflow_registered_model_name", "test_warehouse_model")
        run_training(
            model_name="xgboost",
            data_path=str(FIXTURE_PATH),
            train_frac=0.7,
            val_frac=0.15,
            apply_maturity_filter=False,
        )
    return tmp_path / "models"


@pytest.fixture(scope="module")
def scored_loans(tiny_champion_dir) -> pd.DataFrame:
    return build_scored_loans(FIXTURE_PATH, models_dir=tiny_champion_dir)
