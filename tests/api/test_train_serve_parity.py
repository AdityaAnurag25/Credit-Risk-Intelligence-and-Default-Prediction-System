"""Train/serve parity: the API must encode an application exactly as training did.

Each raw record goes through the training path (load -> split -> features ->
model matrix) and, separately, through the serving path (`build_feature_row`),
and every column derivable from application fields must come out identical.
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from credit_risk.api.features import build_feature_row
from credit_risk.api.schemas import LoanApplication
from credit_risk.data import load_training_frame
from credit_risk.models.preprocess import UNKNOWN_CATEGORY
from credit_risk.models.train import build_model_matrices

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic_lending.csv"

APPLICATION_FIELDS: list[str] = list(LoanApplication.model_fields)
ENGINEERED_FEATURES: list[str] = [
    "income_to_loan_ratio",
    "revol_util_bucket",
    "dti_bucket",
    "emp_length_clean",
    "employment_stability",
    "credit_history_years",
    "inquiry_risk_bucket",
    "delinquency_risk",
    "loan_size_bucket",
    "revol_bal_to_income",
    "installment_to_income",
    "credit_exposure_score",
]
COMPARED_COLUMNS: list[str] = APPLICATION_FIELDS + ENGINEERED_FEATURES

UNSEEN_PURPOSE = "wedding"


def _raw_records() -> pd.DataFrame:
    """Fixture rows plus constructed edge cases, as a raw (pre-cleaning) frame."""
    df = pd.read_csv(FIXTURE_PATH)
    rng = np.random.default_rng(0)
    n = len(df)
    # LoanApplication requires these; the shared fixture doesn't carry them.
    df["open_acc"] = rng.integers(1, 30, n)
    df["pub_rec"] = rng.integers(0, 3, n)
    df["total_acc"] = df["open_acc"] + rng.integers(0, 20, n)
    df["mths_since_last_delinq"] = np.where(rng.random(n) < 0.5, np.nan, rng.integers(1, 80, n))
    df["mths_since_last_record"] = np.where(rng.random(n) < 0.8, np.nan, rng.integers(1, 120, n))
    # The API accepts individual applications only, as in the real training data,
    # where application_type is therefore constant and dropped from the model.
    df["application_type"] = "Individual"

    template = df.iloc[0].to_dict() | {"issue_d": "Jun-2016", "loan_status": "Fully Paid"}
    constructed: list[dict] = [
        template | {"revol_util": 0.0},
        template | {"dti": 0.0},
        template | {"revol_util": 0.0, "dti": 0.0},
        template | {"emp_length": np.nan},
        template | {"mths_since_last_delinq": np.nan, "mths_since_last_record": np.nan},
    ]
    for edge in df["loan_amnt"].quantile([0.25, 0.5, 0.75]):
        for offset in (-0.01, 0.0, 0.01):
            constructed.append(template | {"loan_amnt": round(edge + offset, 2)})
    # The latest vintage lands in the test split, so this value is never seen in train.
    constructed.append(template | {"purpose": UNSEEN_PURPOSE, "issue_d": "Dec-2017"})
    return pd.concat([df, pd.DataFrame(constructed)], ignore_index=True)


def _training_path(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return the training-pipeline matrix for every row, plus the serving artifacts.

    The artifacts are built exactly as `write_serving_encoders` builds the JSON files.
    """
    matrices = build_model_matrices(df)
    X = pd.concat([matrices.X_train, matrices.X_val, matrices.X_test])
    artifacts = {
        "feature_names": list(X.columns),
        "category_vocab": matrices.preprocessor.classes_,
        "feature_defaults": matrices.X_train.median().to_dict(),
        "loan_size_edges": matrices.loan_size_edges,
    }
    return X, artifacts


def _serving_path(raw: pd.DataFrame, artifacts: dict) -> pd.DataFrame:
    rows = []
    for index, record in raw.iterrows():
        fields = {
            name: (None if pd.isna(record[name]) else record[name]) for name in APPLICATION_FIELDS
        }
        application = LoanApplication(**fields)
        as_of = datetime.strptime(record["issue_d"], "%b-%Y")
        row = build_feature_row(application, as_of=as_of, **artifacts)
        rows.append(row.set_axis([index]))
    return pd.concat(rows)


def _mismatches(trained: pd.DataFrame, served: pd.DataFrame) -> dict[str, int]:
    report = {}
    for column in COMPARED_COLUMNS:
        if column not in trained.columns:
            continue
        left = trained[column].to_numpy(dtype=float)
        right = served[column].to_numpy(dtype=float)
        equal = np.isclose(left, right, equal_nan=True)
        if not equal.all():
            report[column] = int((~equal).sum())
    return report


@pytest.fixture(scope="module")
def parity_frames(tmp_path_factory) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    raw = _raw_records()
    path = tmp_path_factory.mktemp("parity") / "loans.csv"
    raw.to_csv(path, index=False)

    df = load_training_frame(path, cutoffs=None)
    raw = raw.loc[df.index]
    trained, artifacts = _training_path(df)
    served = _serving_path(raw, artifacts)
    return trained.loc[served.index], served, artifacts


def test_every_application_column_is_in_the_model_matrix(parity_frames):
    trained, _, _ = parity_frames
    # earliest_cr_line is a raw date (replaced by credit_history_years);
    # application_type is constant in train, so it is dropped as uninformative.
    expected = set(COMPARED_COLUMNS) - {"earliest_cr_line", "application_type"}
    assert expected <= set(trained.columns)
    assert "application_type" not in trained.columns


def test_out_of_bin_dti_serves_as_unknown_code_not_minus_one(parity_frames):
    _, _, artifacts = parity_frames
    vocab = artifacts["category_vocab"]
    template = _raw_records().iloc[0]
    fields = {
        name: (None if pd.isna(template[name]) else template[name]) for name in APPLICATION_FIELDS
    }
    application = LoanApplication(**(fields | {"dti": 150.0}))

    row = build_feature_row(application, as_of=datetime(2016, 6, 1), **artifacts)

    assert row.at[0, "dti_bucket"] == vocab["dti_bucket"].index(UNKNOWN_CATEGORY)
    assert row.at[0, "dti_bucket"] != -1


def test_unseen_category_encodes_as_minus_one_in_both_paths(parity_frames):
    trained, served, _ = parity_frames
    unseen = trained.index[-1]

    assert trained.at[unseen, "purpose"] == -1
    assert served.at[unseen, "purpose"] == -1


def test_serving_encodes_exactly_like_training(parity_frames):
    trained, served, _ = parity_frames

    mismatches = _mismatches(trained, served)

    assert not mismatches, f"columns differing between training and serving: {mismatches}"
