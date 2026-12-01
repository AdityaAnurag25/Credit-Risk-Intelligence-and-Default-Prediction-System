"""Load the warehouse into a real PostgreSQL and run every query against it.

Skipped unless CREDIT_RISK_DATABASE_URL is set. Works in a throwaway schema, so it
never touches the fact_loans table that `make load-db` fills.
"""

import os
import uuid

import pandas as pd
import pytest
from sqlalchemy import create_engine, text

from credit_risk.warehouse import SCHEMA_PATH, SQL_DIR, load_scored_loans, read_sql_queries

DATABASE_URL = os.environ.get("CREDIT_RISK_DATABASE_URL")
QUERY_FILES = ("portfolio_monitoring_queries.sql", "risk_analysis_queries.sql")
# Needs segments of at least 500 loans, which the 500-row fixture can't fill.
MAY_BE_EMPTY = {"riskiest_and_safest_segments"}

pytestmark = pytest.mark.skipif(
    not DATABASE_URL, reason="CREDIT_RISK_DATABASE_URL not set; no PostgreSQL to test against"
)


@pytest.fixture
def warehouse_engine():
    schema = f"test_warehouse_{uuid.uuid4().hex[:8]}"
    admin = create_engine(DATABASE_URL)
    with admin.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA "{schema}"'))
    engine = create_engine(DATABASE_URL, connect_args={"options": f"-csearch_path={schema}"})
    try:
        with engine.begin() as conn:
            conn.exec_driver_sql(SCHEMA_PATH.read_text())
            # Idempotent: applying it a second time is a no-op.
            conn.exec_driver_sql(SCHEMA_PATH.read_text())
        yield engine
    finally:
        engine.dispose()
        with admin.begin() as conn:
            conn.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        admin.dispose()


def test_load_and_run_every_query(scored_loans, warehouse_engine):
    assert load_scored_loans(scored_loans, warehouse_engine, chunksize=128) == len(scored_loans)
    load_scored_loans(scored_loans, warehouse_engine)

    loaded = pd.read_sql("SELECT * FROM fact_loans ORDER BY loan_id", warehouse_engine)
    assert len(loaded) == len(scored_loans)
    assert loaded["pd"].to_numpy() == pytest.approx(scored_loans["pd"].to_numpy())
    assert loaded["emp_length"].isna().sum() == scored_loans["emp_length"].isna().sum()

    for filename in QUERY_FILES:
        for name, sql in read_sql_queries(SQL_DIR / filename).items():
            result = pd.read_sql(text(sql), warehouse_engine)
            assert len(result.columns) > 0, name
            if name not in MAY_BE_EMPTY:
                assert len(result) > 0, name
