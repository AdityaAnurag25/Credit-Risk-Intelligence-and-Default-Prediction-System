import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from credit_risk.api.schemas import LoanApplication
from credit_risk.config import settings
from credit_risk.features import build_features
from credit_risk.models.preprocess import (
    encode_categories,
    normalise_missing,
    to_numeric_feature,
)


def load_category_vocab(path: Path | None = None) -> dict[str, list[str]]:
    """Load the training vocabulary of every categorical column, written by `run_training`."""
    path = path or settings.category_vocab_path
    return json.loads(path.read_text())


def load_feature_defaults(path: Path | None = None) -> dict[str, float]:
    """Load the per-column training-median defaults snapshot written by `run_training`."""
    path = path or settings.feature_defaults_path
    return json.loads(path.read_text())


def load_loan_size_edges(path: Path | None = None) -> list[float]:
    """Load the three training-quartile loan-size cut points written by `run_training`."""
    path = path or settings.loan_size_bins_path
    edges = [float(edge) for edge in json.loads(path.read_text())]
    if len(edges) != 3:
        raise ValueError(f"{path} must hold exactly 3 loan size edges, got {edges}")
    return edges


def build_feature_row(
    application: LoanApplication,
    feature_names: list[str],
    category_vocab: dict[str, list[str]],
    feature_defaults: dict[str, float],
    loan_size_edges: list[float],
    as_of: datetime | None = None,
) -> pd.DataFrame:
    """Convert one `LoanApplication` into a single-row feature matrix ready for
    `model.predict_proba`, aligned to the model's exact training-time columns.

    Every column derivable from the application (its fields plus the engineered
    features) is encoded with the same rule as `ModelMatrixPreprocessor` uses in
    training: categoricals become their position in the training vocabulary, with a
    missing value treated as "unknown" and a value unseen in training as -1; numerics
    that are missing fall back to their training median. `loan_size_bucket` is cut
    at the training quartiles in `loan_size_edges`.

    Model columns the request doesn't cover at all (bureau-report detail,
    joint-applicant fields — see `LoanApplication`'s docstring) are filled with their
    per-column training median from `feature_defaults`, in the encoded space.

    Args:
        application: The incoming loan application.
        feature_names: The model's expected input columns, in order
            (`model.feature_names_in_`).
        category_vocab: Training vocabulary of every categorical column, from
            `load_category_vocab()`.
        feature_defaults: Per-column training median, from `load_feature_defaults()`.
        loan_size_edges: Training loan-size cut points, from `load_loan_size_edges()`.
        as_of: The application date used as `issue_d` for `credit_history_years`.
            Defaults to now, since scoring happens at decision time.

    Returns:
        A one-row DataFrame with columns `feature_names`, fully numeric.
    """
    payload = application.model_dump()
    payload["issue_d"] = (as_of or datetime.now(UTC)).strftime("%b-%Y")

    engineered = build_features(pd.DataFrame([payload]), loan_size_edges=loan_size_edges)

    values: dict[str, float] = {}
    for column in feature_names:
        if column not in engineered.columns:
            values[column] = feature_defaults.get(column, 0.0)
        elif column in category_vocab:
            values[column] = float(encode_categories(engineered[column], category_vocab[column])[0])
        else:
            value = to_numeric_feature(normalise_missing(engineered[column])).iloc[0]
            values[column] = feature_defaults.get(column, 0.0) if pd.isna(value) else float(value)

    return pd.DataFrame([values], columns=feature_names)
