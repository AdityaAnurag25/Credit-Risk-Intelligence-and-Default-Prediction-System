from collections.abc import Sequence

import numpy as np
import pandas as pd

# Label vocabularies for the pd.cut/pd.qcut bucket columns below. The integer code
# each label gets in the model matrix is learned from the training rows by
# ModelMatrixPreprocessor and persisted in category_vocab.json, not derived from
# these lists, because a label that never occurs in training has no code.
REVOL_UTIL_BUCKET_LABELS: list[str] = ["low", "moderate", "high", "very_high"]
DTI_BUCKET_LABELS: list[str] = ["low_dti", "moderate_dti", "high_dti", "very_high_dti"]
EMPLOYMENT_STABILITY_LABELS: list[str] = ["new", "short_term", "medium_term", "long_term"]
INQUIRY_RISK_BUCKET_LABELS: list[str] = [
    "low_inquiry",
    "moderate_inquiry",
    "high_inquiry",
    "very_high_inquiry",
]
DELINQUENCY_RISK_LABELS: list[str] = [
    "no_delinquency",
    "low_delinquency",
    "moderate_delinquency",
    "high_delinquency",
]
LOAN_SIZE_BUCKET_LABELS: list[str] = ["small", "medium", "large", "very_large"]


def add_income_to_loan_ratio(df: pd.DataFrame, *, copy: bool = True) -> pd.DataFrame:
    df = df.copy() if copy else df
    df["income_to_loan_ratio"] = df["annual_inc"] / df["loan_amnt"]
    return df


def add_revol_util_bucket(df: pd.DataFrame, *, copy: bool = True) -> pd.DataFrame:
    df = df.copy() if copy else df
    df["revol_util_bucket"] = pd.cut(
        df["revol_util"],
        bins=[0, 30, 60, 90, 150],
        labels=REVOL_UTIL_BUCKET_LABELS,
        include_lowest=True,
    )
    return df


def add_dti_bucket(df: pd.DataFrame, *, copy: bool = True) -> pd.DataFrame:
    df = df.copy() if copy else df
    df["dti_bucket"] = pd.cut(
        df["dti"],
        bins=[0, 10, 20, 30, 100],
        labels=DTI_BUCKET_LABELS,
        include_lowest=True,
    )
    return df


def add_employment_stability(df: pd.DataFrame, *, copy: bool = True) -> pd.DataFrame:
    df = df.copy() if copy else df

    df["emp_length_clean"] = df["emp_length"].astype(str).str.extract(r"(\d+)")
    df["emp_length_clean"] = pd.to_numeric(df["emp_length_clean"], errors="coerce")
    df["emp_length_clean"] = df["emp_length_clean"].fillna(0)

    df["employment_stability"] = pd.cut(
        df["emp_length_clean"],
        bins=[-1, 1, 5, 10, 50],
        labels=EMPLOYMENT_STABILITY_LABELS,
    )
    return df


def add_credit_history_years(df: pd.DataFrame, *, copy: bool = True) -> pd.DataFrame:
    df = df.copy() if copy else df

    df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    df["earliest_cr_line"] = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y", errors="coerce")

    df["credit_history_years"] = (df["issue_d"] - df["earliest_cr_line"]).dt.days / 365
    return df


def add_inquiry_risk_bucket(df: pd.DataFrame, *, copy: bool = True) -> pd.DataFrame:
    df = df.copy() if copy else df
    df["inquiry_risk_bucket"] = pd.cut(
        df["inq_last_6mths"],
        bins=[-1, 1, 3, 6, 100],
        labels=INQUIRY_RISK_BUCKET_LABELS,
    )
    return df


def add_delinquency_risk(df: pd.DataFrame, *, copy: bool = True) -> pd.DataFrame:
    df = df.copy() if copy else df
    df["delinquency_risk"] = pd.cut(
        df["delinq_2yrs"],
        bins=[-1, 0, 2, 5, 100],
        labels=DELINQUENCY_RISK_LABELS,
    )
    return df


def compute_loan_size_edges(loan_amnt_train: pd.Series) -> list[float]:
    """Compute the three interior loan-size cut points from training rows.

    Args:
        loan_amnt_train: `loan_amnt` of the training rows only.

    Returns:
        The 25th, 50th and 75th percentiles, strictly increasing.

    Raises:
        ValueError: If the quartiles are not distinct, so four buckets can't be formed.
    """
    edges = [float(q) for q in loan_amnt_train.quantile([0.25, 0.5, 0.75])]
    if any(np.isnan(edges)) or not edges[0] < edges[1] < edges[2]:
        raise ValueError(f"loan_amnt quartiles are not strictly increasing: {edges}")
    return edges


def add_loan_size_bucket(
    df: pd.DataFrame, loan_size_edges: Sequence[float] | None = None, *, copy: bool = True
) -> pd.DataFrame:
    """Bucket `loan_amnt` into quartile-based size bands.

    Args:
        df: Frame with a `loan_amnt` column.
        loan_size_edges: The three interior cut points from `compute_loan_size_edges`
            on the training rows. When given, every frame (including a single
            scoring row) is bucketed against the same training quartiles. When
            omitted, quartiles of `df` itself are used, which is only meaningful
            for exploratory work on a whole dataset.
        copy: Work on a copy of `df` (the default) rather than adding the column
            to `df` itself.

    Returns:
        `df` (a copy unless `copy=False`) with a categorical `loan_size_bucket` column.
    """
    df = df.copy() if copy else df
    if loan_size_edges is None:
        df["loan_size_bucket"] = pd.qcut(df["loan_amnt"], q=4, labels=LOAN_SIZE_BUCKET_LABELS)
        return df
    if len(loan_size_edges) != 3:
        raise ValueError(f"expected 3 loan size edges, got {list(loan_size_edges)}")
    df["loan_size_bucket"] = pd.cut(
        df["loan_amnt"],
        bins=[-np.inf, *loan_size_edges, np.inf],
        labels=LOAN_SIZE_BUCKET_LABELS,
    )
    return df


def add_revol_bal_to_income(df: pd.DataFrame, *, copy: bool = True) -> pd.DataFrame:
    df = df.copy() if copy else df
    df["revol_bal_to_income"] = df["revol_bal"] / df["annual_inc"]
    return df


def add_installment_to_income(df: pd.DataFrame, *, copy: bool = True) -> pd.DataFrame:
    df = df.copy() if copy else df
    df["installment_to_income"] = (df["installment"] * 12) / df["annual_inc"]
    return df


def add_credit_exposure_score(df: pd.DataFrame, *, copy: bool = True) -> pd.DataFrame:
    df = df.copy() if copy else df
    df["credit_exposure_score"] = (
        df["revol_util"].fillna(0) + df["dti"].fillna(0) + df["inq_last_6mths"].fillna(0)
    )
    return df


FEATURE_STEPS = (
    add_income_to_loan_ratio,
    add_revol_util_bucket,
    add_dti_bucket,
    add_employment_stability,
    add_credit_history_years,
    add_inquiry_risk_bucket,
    add_delinquency_risk,
    add_loan_size_bucket,
    add_revol_bal_to_income,
    add_installment_to_income,
    add_credit_exposure_score,
)


def build_features(
    df: pd.DataFrame, loan_size_edges: Sequence[float] | None = None
) -> pd.DataFrame:
    """Add every engineered feature to a copy of `df`.

    Args:
        df: Cleaned loan rows.
        loan_size_edges: Training-set loan-size cut points, passed to
            `add_loan_size_bucket`. Required for training and serving so both use
            the same buckets; omit only for exploratory notebooks.

    Returns:
        A new frame with the engineered columns added. `df` itself is not modified.
    """
    # One shallow copy instead of a deep copy per step: every step only assigns whole
    # columns, which replaces the column in this frame without writing into the
    # arrays it shares with `df`. On the full dataset this saves about one frame's
    # worth of peak memory per step.
    out = df.copy(deep=False)
    for step in FEATURE_STEPS:
        if step is add_loan_size_bucket:
            out = step(out, loan_size_edges, copy=False)
        else:
            out = step(out, copy=False)
    return out
