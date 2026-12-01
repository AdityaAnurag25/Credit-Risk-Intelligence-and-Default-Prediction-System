import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, text

from credit_risk.data import load_training_frame
from credit_risk.data.leakage import LEAKY_COLUMNS, NEVER_READ_COLUMNS
from credit_risk.models.train import build_model_matrices
from credit_risk.policy import (
    DECISION_ORDER,
    RISK_BAND_LABELS,
    assign_bands,
    assign_decisions,
    decision,
    risk_band,
)
from credit_risk.warehouse import (
    SCHEMA_PATH,
    SCORED_LOAN_COLUMNS,
    SPLITS,
    SQL_DIR,
    load_scored_loans,
    read_sql_queries,
)

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic_lending.csv"
QUERY_FILES = ("portfolio_monitoring_queries.sql", "risk_analysis_queries.sql")
_SCHEMA_COLUMN = re.compile(
    r"^\s+([a-z_0-9]+)\s+(BIGINT|DATE|TEXT|NUMERIC|DOUBLE PRECISION|SMALLINT)\b", re.MULTILINE
)


def schema_columns() -> list[str]:
    """Column names of the CREATE TABLE in sql/schema.sql, in order."""
    return [match.group(1) for match in _SCHEMA_COLUMN.finditer(SCHEMA_PATH.read_text())]


def test_scored_loans_have_exactly_the_schema_columns(scored_loans):
    assert list(scored_loans.columns) == list(SCORED_LOAN_COLUMNS)
    assert schema_columns() == list(SCORED_LOAN_COLUMNS)


def test_scored_loans_hold_no_leaky_or_excluded_columns(scored_loans):
    excluded = set(LEAKY_COLUMNS) | set(NEVER_READ_COLUMNS) | {"loan_status"}
    assert excluded.isdisjoint(scored_loans.columns)
    assert {"desc", "title", "zip_code", "addr_state", "funded_amnt"}.isdisjoint(schema_columns())


def test_one_row_per_loan_with_valid_values(scored_loans, tiny_champion_dir):
    assert len(scored_loans) == 500
    assert scored_loans["loan_id"].is_unique
    assert set(scored_loans["split"]) <= set(SPLITS)
    assert set(scored_loans["decision"]) <= set(DECISION_ORDER)
    assert set(scored_loans["risk_band"]) <= set(RISK_BAND_LABELS)
    assert set(scored_loans["target_default"]) <= {0, 1}
    assert scored_loans["pd"].between(0, 1).all()
    metadata = json.loads((tiny_champion_dir / "champion_metadata.json").read_text())
    assert (scored_loans["model_version"] == metadata["model_version"]).all()


def test_splits_are_chronological_70_15_15(scored_loans):
    counts = scored_loans["split"].value_counts()
    assert (counts["train"], counts["val"], counts["test"]) == (350, 75, 75)
    dates = scored_loans.groupby("split")["issue_d"].agg(["min", "max"])
    assert dates.loc["train", "max"] <= dates.loc["val", "min"]
    assert dates.loc["val", "max"] <= dates.loc["test", "min"]


def test_policy_columns_agree_with_the_policy_functions(scored_loans):
    probability = scored_loans["pd"]
    assert (scored_loans["risk_band"] == assign_bands(probability).astype(str)).all()
    assert (scored_loans["decision"] == assign_decisions(probability)).all()
    for row in scored_loans.sample(20, random_state=0).itertuples():
        assert row.risk_band == risk_band(row.pd)
        assert row.decision == decision(row.pd)


def test_pd_is_the_calibrated_champion_score_of_each_row(scored_loans, tiny_champion_dir):
    champion = joblib.load(tiny_champion_dir / "champion.joblib")
    matrices = build_model_matrices(load_training_frame(FIXTURE_PATH))
    by_id = scored_loans.set_index("loan_id")
    for X in (matrices.X_train, matrices.X_test):
        expected = champion.predict_proba(X)[:, 1]
        assert by_id.loc[X.index, "pd"].to_numpy() == pytest.approx(expected)


def _sqlite_engine(tmp_path, columns=SCORED_LOAN_COLUMNS):
    engine = create_engine(f"sqlite:///{tmp_path / 'warehouse.db'}")
    with engine.begin() as conn:
        conn.execute(text(f"CREATE TABLE fact_loans ({', '.join(columns)})"))
    return engine


def test_load_truncates_then_appends_into_the_existing_table(scored_loans, tmp_path):
    engine = _sqlite_engine(tmp_path)
    assert load_scored_loans(scored_loans, engine, chunksize=100) == len(scored_loans)
    load_scored_loans(scored_loans.head(10), engine)
    loaded = pd.read_sql("SELECT * FROM fact_loans", engine)
    assert len(loaded) == 10
    assert list(loaded.columns) == list(SCORED_LOAN_COLUMNS)


def test_load_refuses_a_missing_table(scored_loans, tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'empty.db'}")
    with pytest.raises(RuntimeError, match="schema.sql"):
        load_scored_loans(scored_loans, engine)


def test_load_refuses_a_table_with_other_columns(scored_loans, tmp_path):
    engine = _sqlite_engine(tmp_path, columns=[*SCORED_LOAN_COLUMNS[:-1], "funded_amnt"])
    with pytest.raises(RuntimeError, match="differ"):
        load_scored_loans(scored_loans, engine)


@pytest.mark.parametrize("filename", QUERY_FILES)
def test_every_query_is_named_and_states_its_business_question(filename):
    queries = read_sql_queries(SQL_DIR / filename)
    assert len(queries) >= 3
    for name, sql in queries.items():
        assert "-- Business question:" in sql, name
        assert "fact_loans" in sql, name
        assert not sql.rstrip().endswith(";"), name


def test_query_names_are_unique_across_files():
    names = [name for f in QUERY_FILES for name in read_sql_queries(SQL_DIR / f)]
    assert len(names) == len(set(names))
    assert np.all([re.fullmatch(r"[a-z_0-9]+", name) for name in names])
