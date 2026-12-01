import json
from pathlib import Path

import pandas as pd
import pytest

from credit_risk.config import settings
from credit_risk.data import load_training_frame
from credit_risk.features import compute_loan_size_edges
from credit_risk.models.train import (
    build_model_matrices,
    export_serving_encoders,
    write_serving_encoders,
)

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic_lending.csv"


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return load_training_frame(FIXTURE_PATH, cutoffs=None)


def test_loan_size_edges_come_from_train_rows_only(frame):
    matrices = build_model_matrices(frame)

    train_amounts = frame.loc[matrices.split.train_index, "loan_amnt"]
    assert matrices.loan_size_edges == compute_loan_size_edges(train_amounts)


def test_changing_holdout_rows_never_changes_the_fit(frame):
    baseline = build_model_matrices(frame)

    altered = frame.copy()
    holdout = baseline.split.val_index.append(baseline.split.test_index)
    altered.loc[holdout, "loan_amnt"] = 1_000_000.0
    altered.loc[holdout, "purpose"] = "never_seen_in_train"
    altered.loc[holdout, "dti"] = float("nan")
    changed = build_model_matrices(altered)

    assert changed.loan_size_edges == baseline.loan_size_edges
    assert changed.preprocessor.to_dict() == baseline.preprocessor.to_dict()
    pd.testing.assert_frame_equal(changed.X_train, baseline.X_train)
    assert (changed.X_test["purpose"] == -1).all()
    assert (changed.X_test["loan_size_bucket"] == changed.X_test["loan_size_bucket"].iloc[0]).all()


def test_matrices_cover_every_row_once_and_are_fully_numeric(frame):
    matrices = build_model_matrices(frame)

    n = len(matrices.X_train) + len(matrices.X_val) + len(matrices.X_test)
    assert n == matrices.n_rows == len(frame)
    for X in (matrices.X_train, matrices.X_val, matrices.X_test):
        assert list(X.columns) == matrices.preprocessor.feature_names_
        assert X.notna().all().all()
        assert all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes)


@pytest.fixture
def isolated_encoder_paths(tmp_path, monkeypatch):
    outputs = tmp_path / "outputs" / "models"
    monkeypatch.setattr(settings, "models_dir", tmp_path / "models")
    monkeypatch.setattr(settings, "category_vocab_path", outputs / "category_vocab.json")
    monkeypatch.setattr(settings, "feature_defaults_path", outputs / "feature_defaults.json")
    monkeypatch.setattr(settings, "loan_size_bins_path", outputs / "loan_size_bins.json")
    return tmp_path


def test_serving_encoders_are_written_and_copied_to_models_dir(frame, isolated_encoder_paths):
    matrices = build_model_matrices(frame)

    write_serving_encoders(matrices.preprocessor, matrices.X_train, matrices.loan_size_edges)
    export_serving_encoders()

    models_dir = isolated_encoder_paths / "models"
    vocab = json.loads((models_dir / "category_vocab.json").read_text())
    defaults = json.loads((models_dir / "feature_defaults.json").read_text())
    edges = json.loads((models_dir / "loan_size_bins.json").read_text())

    assert vocab == matrices.preprocessor.classes_
    assert {"emp_length", "purpose", "loan_size_bucket", "dti_bucket"} <= set(vocab)
    assert set(defaults) == set(matrices.X_train.columns)
    assert all(value == value for value in defaults.values())  # no NaN
    assert edges == matrices.loan_size_edges


def test_serving_encoder_json_files_end_with_a_newline(frame, isolated_encoder_paths):
    matrices = build_model_matrices(frame)

    write_serving_encoders(matrices.preprocessor, matrices.X_train, matrices.loan_size_edges)
    export_serving_encoders()

    for name in ("category_vocab.json", "feature_defaults.json", "loan_size_bins.json"):
        text = (isolated_encoder_paths / "models" / name).read_text()
        assert text.endswith("}\n") or text.endswith("]\n"), name
