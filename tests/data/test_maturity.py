import logging

import pandas as pd

from credit_risk.data import filter_mature_vintages

CUTOFFS = {"36 months": "2016-01", "60 months": "2014-01"}


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "term": [
                "36 months",
                "36 months",
                "36 months",
                "60 months",
                "60 months",
                "60 months",
                "84 months",
            ],
            "issue_d": [
                "Dec-2015",
                "Jan-2016",
                "Feb-2016",
                "Dec-2013",
                "Jan-2014",
                "Feb-2014",
                "Jan-2010",
            ],
            "loan_amnt": [1000.0, 2000.0, 3000.0, 4000.0, 5000.0, 6000.0, 7000.0],
            "target_default": [0, 1, 0, 1, 0, 1, 0],
        },
        index=[10, 11, 12, 13, 14, 15, 16],
    )


def test_keeps_boundary_month_and_drops_month_after():
    result = filter_mature_vintages(_frame(), CUTOFFS)

    kept = list(zip(result["term"], result["issue_d"], strict=True))
    assert ("36 months", "Jan-2016") in kept
    assert ("36 months", "Feb-2016") not in kept
    assert ("60 months", "Jan-2014") in kept
    assert ("60 months", "Feb-2014") not in kept


def test_applies_a_different_cutoff_per_term():
    result = filter_mature_vintages(_frame(), CUTOFFS)

    assert list(result.index) == [10, 11, 13, 14]
    # Feb-2014 is fine for a 36-month loan, only not for a 60-month one.
    df = pd.DataFrame({"term": ["36 months", "60 months"], "issue_d": ["Feb-2014", "Feb-2014"]})
    assert list(filter_mature_vintages(df, CUTOFFS)["term"]) == ["36 months"]


def test_drops_and_logs_unknown_term(caplog):
    with caplog.at_level(logging.WARNING, logger="credit_risk.data.maturity"):
        result = filter_mature_vintages(_frame(), CUTOFFS)

    assert "84 months" not in set(result["term"])
    assert "Dropping 1 row(s)" in caplog.text
    assert "84 months" in caplog.text


def test_does_not_mutate_input():
    df = _frame()
    before = df.copy(deep=True)

    filter_mature_vintages(df, CUTOFFS)

    pd.testing.assert_frame_equal(df, before)


def test_keeps_dtypes_and_values_unchanged():
    df = _frame()

    result = filter_mature_vintages(df, CUTOFFS)

    pd.testing.assert_series_equal(result.dtypes, df.dtypes)
    assert result["issue_d"].tolist() == ["Dec-2015", "Jan-2016", "Dec-2013", "Jan-2014"]
    pd.testing.assert_frame_equal(result, df.loc[result.index])


def test_supports_custom_column_names():
    df = pd.DataFrame({"loan_term": ["36 months", "36 months"], "issued": ["Jan-2016", "Mar-2016"]})

    result = filter_mature_vintages(df, CUTOFFS, term_column="loan_term", date_column="issued")

    assert result["issued"].tolist() == ["Jan-2016"]
