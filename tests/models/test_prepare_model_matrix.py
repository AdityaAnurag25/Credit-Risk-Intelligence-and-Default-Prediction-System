from pathlib import Path

import pandas as pd
import pytest

from credit_risk.config import settings
from credit_risk.data import clean_and_label, drop_leaky_columns, load_raw_data
from credit_risk.features import build_features
from credit_risk.models.train import DROP_COLUMNS, prepare_model_matrix

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic_lending.csv"

EXCLUDED_BY_DESIGN = ("desc", "title", "zip_code", "addr_state")


def _model_matrix(df: pd.DataFrame) -> pd.DataFrame:
    df = clean_and_label(df)
    df = drop_leaky_columns(df)
    df = build_features(df)
    X, _ = prepare_model_matrix(df, target_column=settings.target_column)
    return X


def test_excluded_by_design_columns_are_in_drop_list():
    assert set(EXCLUDED_BY_DESIGN) <= set(DROP_COLUMNS)


def test_prepare_model_matrix_drops_free_text_and_geographic_columns():
    df = load_raw_data(FIXTURE_PATH)
    # The synthetic fixture doesn't carry these columns, so add them here
    # rather than widening the shared fixture.
    df["desc"] = "Borrower added on 01/01/15 > consolidating credit cards"
    df["title"] = "Debt consolidation"
    df["zip_code"] = "945xx"
    df["addr_state"] = "CA"

    X = _model_matrix(df)

    assert not set(EXCLUDED_BY_DESIGN) & set(X.columns)
    assert "loan_amnt" in X.columns


@pytest.mark.parametrize("column", EXCLUDED_BY_DESIGN)
def test_fixture_without_excluded_columns_still_builds_a_matrix(column):
    df = load_raw_data(FIXTURE_PATH)
    assert column not in df.columns

    X = _model_matrix(df)

    assert column not in X.columns
    assert len(X) > 0
