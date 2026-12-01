import logging

import pandas as pd
import pytest

from credit_risk.data import aggregate_label_maturity, label_maturity_by_vintage, last_mature_month


def _write(tmp_path, rows):
    path = tmp_path / "loans.csv"
    frame = pd.DataFrame(rows, columns=["loan_status", "issue_d", "term", "loan_amnt"])
    frame.to_csv(path, index=False)
    return path


@pytest.fixture
def loans_csv(tmp_path):
    rows = [
        ("Fully Paid", "Jan-2016", " 36 months", 1),
        ("Charged Off", "Jan-2016", "36 months", 1),
        ("Charged Off", "Jan-2016", "36 months", 1),
        ("Current", "Jan-2016", "36 months", 1),
        ("Fully Paid", "Feb-2016", "36 months", 1),
        ("Current", "Feb-2016", "36 months", 1),
        ("Late (31-120 days)", "Feb-2016", "36 months", 1),
        ("Does not meet the credit policy. Status:Fully Paid", "Mar-2016", "36 months", 1),
        ("Fully Paid", "Jan-2016", "60 months", 1),
        ("Default", "Apr-2016", "60 months", 1),
        ("Fully Paid", "not a date", "60 months", 1),
    ]
    return _write(tmp_path, rows)


def test_counts_loans_resolved_and_charge_offs_per_month_and_term(loans_csv, caplog):
    with caplog.at_level(logging.WARNING):
        table = label_maturity_by_vintage(loans_csv, chunksize=4)

    jan_36 = table.loc[(pd.Period("2016-01", "M"), "36 months")]
    assert jan_36[["n_loans", "n_resolved", "n_charged_off"]].tolist() == [4, 3, 2]
    assert jan_36["resolved_share"] == pytest.approx(0.75)
    assert jan_36["default_rate"] == pytest.approx(2 / 3)

    feb_36 = table.loc[(pd.Period("2016-02", "M"), "36 months")]
    assert feb_36["n_resolved"] == 1
    assert feb_36["default_rate"] == 0

    # Statuses clean_and_label does not label count as unresolved.
    mar_36 = table.loc[(pd.Period("2016-03", "M"), "36 months")]
    assert mar_36["n_resolved"] == 0
    assert pd.isna(mar_36["default_rate"])

    assert table["n_loans"].sum() == 10
    assert "Skipped 1 row" in caplog.text
    assert table.index.is_monotonic_increasing


def test_aggregate_pools_counts_before_recomputing_rates(loans_csv):
    monthly = label_maturity_by_vintage(loans_csv)

    quarterly = aggregate_label_maturity(monthly, freq="Q")

    q1_36 = quarterly.loc[(pd.Period("2016Q1", "Q"), "36 months")]
    assert q1_36[["n_loans", "n_resolved", "n_charged_off"]].tolist() == [8, 4, 2]
    assert q1_36["resolved_share"] == pytest.approx(0.5)
    assert q1_36["default_rate"] == pytest.approx(0.5)
    assert quarterly["n_loans"].sum() == monthly["n_loans"].sum()


def test_last_mature_month_scans_back_from_the_latest_vintage(tmp_path):
    rows = []
    # 36 months: an early dip, then fully resolved, then a young unresolved vintage.
    rows += [("Current", "Jan-2010", "36 months", 1)] * 2
    rows += [("Fully Paid", "Jan-2015", "36 months", 1)] * 4
    rows += [("Fully Paid", "Feb-2015", "36 months", 1)] * 3
    rows += [("Current", "Feb-2015", "36 months", 1)]
    rows += [("Current", "Mar-2015", "36 months", 1)] * 4
    # 60 months: never resolved.
    rows += [("Current", "Jan-2014", "60 months", 1)]
    table = label_maturity_by_vintage(_write(tmp_path, rows))

    assert last_mature_month(table, min_resolved_share=0.95) == {"36 months": "2015-01"}
    assert last_mature_month(table, min_resolved_share=0.75) == {"36 months": "2015-02"}
