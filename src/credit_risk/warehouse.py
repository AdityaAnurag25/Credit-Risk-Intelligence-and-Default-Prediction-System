"""PostgreSQL reporting warehouse: one scored row per loan in the modelled window.

`build_scored_loans` rebuilds the champion's training data (same maturity cutoffs and
time-based split), scores every loan with the committed champion and attaches the
risk band and decision from `credit_risk.policy`. `load_scored_loans` writes that
frame into the `fact_loans` table defined by `sql/schema.sql`, which stays the single
source of truth for the table: this module never creates or alters it.
"""

import csv
import io
import json
import logging
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

from credit_risk.config import settings
from credit_risk.data import load_training_frame
from credit_risk.features import build_features
from credit_risk.models.preprocess import normalise_missing
from credit_risk.models.train import build_model_matrices
from credit_risk.policy import assign_bands, assign_decisions

logger = logging.getLogger(__name__)

TABLE_NAME = "fact_loans"
SQL_DIR = settings.project_root / "sql"
SCHEMA_PATH = SQL_DIR / "schema.sql"
SPLITS: tuple[str, ...] = ("train", "val", "test")

# Application-time columns copied unchanged from the cleaned loan data.
LOAN_COLUMNS: tuple[str, ...] = (
    "term",
    "grade",
    "sub_grade",
    "loan_amnt",
    "int_rate",
    "installment",
    "annual_inc",
    "dti",
    "revol_util",
    "emp_length",
    "home_ownership",
    "purpose",
    "verification_status",
)
# Engineered features kept for reporting (ratios and buckets, not model codes).
ENGINEERED_COLUMNS: tuple[str, ...] = (
    "income_to_loan_ratio",
    "installment_to_income",
    "revol_bal_to_income",
    "credit_history_years",
    "credit_exposure_score",
    "dti_bucket",
    "revol_util_bucket",
    "loan_size_bucket",
    "employment_stability",
)
# Raw inputs `build_features` needs to compute ENGINEERED_COLUMNS.
_FEATURE_INPUTS: tuple[str, ...] = (
    "earliest_cr_line",
    "inq_last_6mths",
    "delinq_2yrs",
    "revol_bal",
)
SCORED_LOAN_COLUMNS: tuple[str, ...] = (
    "loan_id",
    "issue_d",
    *LOAN_COLUMNS,
    *ENGINEERED_COLUMNS,
    "target_default",
    "pd",
    "risk_band",
    "decision",
    "split",
    "model_version",
)


def _load_champion(models_dir: Path) -> tuple[Any, dict[str, Any]]:
    model = joblib.load(models_dir / "champion.joblib")
    metadata = json.loads((models_dir / "champion_metadata.json").read_text())
    return model, metadata


def build_scored_loans(
    data_path: str | Path | None = None,
    models_dir: Path | None = None,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
) -> pd.DataFrame:
    """Score every loan in the champion's modelled window with the committed champion.

    Rebuilds the champion's training rows exactly as training did: `load_training_frame`
    with the maturity cutoffs recorded in the champion metadata, then
    `build_model_matrices` with the same time-based split. Every row is scored with
    the calibrated champion, and its risk band and decision come from
    `credit_risk.policy`.

    Args:
        data_path: Raw loan CSV. Defaults to `settings.raw_data_path`.
        models_dir: Directory holding `champion.joblib` and `champion_metadata.json`.
            Defaults to `settings.models_dir`.
        train_frac: Fraction of rows, by issue date, in the train split.
        val_frac: Fraction of rows in the validation split.

    Returns:
        One row per loan with exactly `SCORED_LOAN_COLUMNS`, ordered by `loan_id` (the
        row position in the raw CSV). Missing values are NaN/None.

    Raises:
        RuntimeError: If the rebuilt model matrix does not match the champion's
            feature names.
    """
    data_path = settings.raw_data_path if data_path is None else data_path
    models_dir = settings.models_dir if models_dir is None else models_dir
    model, metadata = _load_champion(models_dir)
    cutoffs = metadata.get("maturity_cutoffs")
    logger.info(
        "Scoring %s with champion v%s (maturity cutoffs: %s)",
        data_path,
        metadata["model_version"],
        cutoffs,
    )

    df = load_training_frame(data_path, cutoffs=cutoffs)
    report_inputs = [
        settings.issue_date_column,
        *LOAN_COLUMNS,
        *_FEATURE_INPUTS,
        settings.target_column,
    ]
    report = df[report_inputs].copy()

    matrices = build_model_matrices(df, train_frac=train_frac, val_frac=val_frac)
    del df
    if list(matrices.X_test.columns) != metadata["feature_names"]:
        raise RuntimeError("rebuilt matrix columns differ from the champion's feature names")

    probability = pd.Series(np.nan, index=report.index, dtype=float)
    split = pd.Series(None, index=report.index, dtype=object)
    for name, X in (
        ("train", matrices.X_train),
        ("val", matrices.X_val),
        ("test", matrices.X_test),
    ):
        probability.loc[X.index] = model.predict_proba(X)[:, 1]
        split.loc[X.index] = name
    loan_size_edges = matrices.loan_size_edges
    del matrices

    featured = build_features(report, loan_size_edges=loan_size_edges)
    scored = pd.DataFrame(index=report.index)
    scored["loan_id"] = report.index.astype("int64")
    scored["issue_d"] = featured[settings.issue_date_column].dt.date
    for column in (*LOAN_COLUMNS, *ENGINEERED_COLUMNS):
        scored[column] = normalise_missing(featured[column])
    scored["target_default"] = report[settings.target_column].astype("int64")
    scored["pd"] = probability
    scored["risk_band"] = assign_bands(probability).astype(str)
    scored["decision"] = assign_decisions(probability)
    scored["split"] = split
    scored["model_version"] = str(metadata["model_version"])

    scored = scored.sort_values("loan_id").reset_index(drop=True)
    logger.info("Scored %d loans: %s", len(scored), scored["split"].value_counts().to_dict())
    return scored[list(SCORED_LOAN_COLUMNS)]


def _copy_rows(table: Any, conn: Any, keys: list[str], data_iter: Iterable[Any]) -> None:
    """`DataFrame.to_sql` insert method that streams each chunk through PostgreSQL COPY."""
    buffer = io.StringIO()
    csv.writer(buffer).writerows(data_iter)
    buffer.seek(0)
    columns = ", ".join(f'"{key}"' for key in keys)
    target = f'"{table.schema}"."{table.name}"' if table.schema else f'"{table.name}"'
    with conn.connection.cursor() as cursor:
        cursor.copy_expert(f"COPY {target} ({columns}) FROM STDIN WITH (FORMAT csv)", buffer)


def load_scored_loans(
    df: pd.DataFrame,
    engine: Engine,
    table: str = TABLE_NAME,
    chunksize: int = 50_000,
) -> int:
    """Replace the rows of the warehouse table with `df`, in one transaction.

    The table must already exist (created by `sql/schema.sql`) with exactly the
    columns of `df`. It is truncated, then `df` is appended in chunks, so the schema's
    types, keys and indexes are never touched. On PostgreSQL the chunks go through
    COPY; other databases use multi-row INSERTs. If anything fails, the transaction
    rolls back and the previous rows stay in place.

    Args:
        df: Output of `build_scored_loans`.
        engine: SQLAlchemy engine for the warehouse.
        table: Table name.
        chunksize: Rows written per chunk.

    Returns:
        The number of rows loaded.

    Raises:
        RuntimeError: If the table is missing or its columns differ from `df`'s.
    """
    with engine.begin() as conn:
        inspector = inspect(conn)
        if not inspector.has_table(table):
            raise RuntimeError(f"table {table!r} does not exist; apply sql/schema.sql first")
        table_columns = {column["name"] for column in inspector.get_columns(table)}
        if table_columns != set(df.columns):
            raise RuntimeError(
                f"columns of {table!r} differ from the frame: "
                f"missing in table {sorted(set(df.columns) - table_columns)}, "
                f"missing in frame {sorted(table_columns - set(df.columns))}"
            )
        method = _copy_rows if conn.dialect.name == "postgresql" else "multi"
        conn.execute(
            text(
                f'DELETE FROM "{table}"'
                if conn.dialect.name == "sqlite"
                else f'TRUNCATE TABLE "{table}"'
            )
        )
        df.to_sql(table, conn, if_exists="append", index=False, chunksize=chunksize, method=method)
    logger.info("Loaded %d rows into %s", len(df), table)
    return len(df)


_QUERY_HEADER = re.compile(r"^--\s*name:\s*(\S+)\s*$", re.MULTILINE)


def read_sql_queries(path: str | Path) -> dict[str, str]:
    """Split a .sql file into named queries.

    Each query starts with a `-- name: <query_name>` line, followed by its comment
    header and the statement itself.

    Args:
        path: Path to the .sql file.

    Returns:
        Mapping of query name to SQL text (comments included, trailing `;` removed),
        in file order.

    Raises:
        ValueError: If the file has no named query or a name repeats.
    """
    content = Path(path).read_text()
    headers = list(_QUERY_HEADER.finditer(content))
    if not headers:
        raise ValueError(f"no '-- name:' query headers in {path}")
    queries: dict[str, str] = {}
    for header, following in zip(headers, [*headers[1:], None], strict=True):
        end = following.start() if following is not None else len(content)
        name = header.group(1)
        if name in queries:
            raise ValueError(f"query name {name!r} repeats in {path}")
        queries[name] = content[header.start() : end].strip().rstrip(";").strip()
    return queries
