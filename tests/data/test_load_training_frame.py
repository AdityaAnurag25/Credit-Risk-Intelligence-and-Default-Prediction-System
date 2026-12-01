import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from credit_risk.data import (
    LEAKY_COLUMNS,
    NEVER_READ_COLUMNS,
    clean_and_label,
    drop_leaky_columns,
    filter_mature_vintages,
    load_raw_data,
    load_training_frame,
)
from credit_risk.models.train import DROP_COLUMNS

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic_lending.csv"
FIXTURE_CUTOFFS = {"36 months": "2016-12", "60 months": "2016-06"}


def _old_chain(path: Path) -> pd.DataFrame:
    return drop_leaky_columns(clean_and_label(load_raw_data(path)))


def test_matches_old_chain_without_cutoffs():
    expected = _old_chain(FIXTURE_PATH)

    result = load_training_frame(FIXTURE_PATH, chunksize=50)

    pd.testing.assert_frame_equal(result, expected)


def test_matches_old_chain_followed_by_filter_with_cutoffs():
    expected = filter_mature_vintages(_old_chain(FIXTURE_PATH), FIXTURE_CUTOFFS)

    result = load_training_frame(FIXTURE_PATH, cutoffs=FIXTURE_CUTOFFS, chunksize=50)

    pd.testing.assert_frame_equal(result, expected)
    assert 0 < len(result) < len(_old_chain(FIXTURE_PATH))


def test_logs_row_counts_by_term(caplog):
    with caplog.at_level(logging.INFO, logger="credit_risk.data.load"):
        load_training_frame(FIXTURE_PATH, cutoffs=FIXTURE_CUTOFFS, chunksize=50)

    assert "Read 500 raw rows" in caplog.text
    assert "Maturity filter" in caplog.text
    assert "'36 months'" in caplog.text


def test_skips_leaky_and_never_read_columns(tmp_path):
    df = load_raw_data(FIXTURE_PATH)
    for col in NEVER_READ_COLUMNS:
        df[col] = "x"
    df["total_pymnt"] = 1.0
    path = tmp_path / "loan.csv"
    df.to_csv(path, index=False)

    expected = _old_chain(path).drop(columns=list(NEVER_READ_COLUMNS))
    result = load_training_frame(path, chunksize=50)

    pd.testing.assert_frame_equal(result, expected)
    assert not (set(NEVER_READ_COLUMNS) | set(LEAKY_COLUMNS)) & set(result.columns)


def test_explicit_usecols_are_respected():
    usecols = ["loan_status", "term", "issue_d", "loan_amnt"]

    result = load_training_frame(FIXTURE_PATH, chunksize=50, usecols=usecols)

    # pandas returns usecols in file order, not in the order given.
    assert set(result.columns) == {*usecols, "target_default"}


@pytest.mark.parametrize("chunksize", [7, 50, 1000])
def test_dtypes_match_whole_file_read_when_chunks_disagree(tmp_path, chunksize):
    # Columns whose per-chunk inferred dtype differs from the whole-file dtype: empty
    # then text, int then missing, numeric then text.
    n = 120
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "loan_status": rng.choice(["Fully Paid", "Charged Off", "Current"], size=n),
            "term": rng.choice([" 36 months", " 60 months"], size=n),
            "issue_d": rng.choice(["Jan-2015", "Jun-2016"], size=n),
            "empty_then_text": [None] * 100 + ["Joint"] * 20,
            "int_then_missing": list(range(100)) + [None] * 20,
            "numeric_then_text": ["1.50"] * 100 + ["n/a"] * 20,
        }
    )
    path = tmp_path / "loan.csv"
    df.to_csv(path, index=False)

    result = load_training_frame(path, chunksize=chunksize)

    pd.testing.assert_frame_equal(result, _old_chain(path))


def test_never_read_columns_are_dropped_from_model_matrix_anyway():
    assert set(NEVER_READ_COLUMNS) <= set(DROP_COLUMNS)
