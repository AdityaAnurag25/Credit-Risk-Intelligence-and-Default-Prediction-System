"""Train-only preprocessing that turns engineered features into a numeric model matrix.

`ModelMatrixPreprocessor` learns every statistic (numeric medians, category
vocabularies, which columns are usable at all) from the training rows only, then
applies them unchanged to validation, test and serving data. The encoding rule it
uses for categories, `encode_categories`, is shared with the serving API so the two
can never drift apart.
"""

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

UNKNOWN_CATEGORY = "unknown"
# clean_and_label() stringifies every object column, which turns a missing value into
# the literal text "nan". It is treated as missing, never as a category of its own.
STRINGIFIED_MISSING = "nan"

# Columns removed from the model matrix after feature engineering. Started as a
# copy of the original training notebook's drop list but now deliberately
# diverges from it. The leakage entries below largely duplicate
# credit_risk.data.leakage.LEAKY_COLUMNS, which runs earlier in the pipeline and
# is the authoritative leakage list; keeping them here is a harmless safety net
# for callers that skip drop_leaky_columns(). The other groups are not leakage:
# they are excluded because they are identifiers, superseded raw dates, or not
# appropriate as model inputs.
DROP_COLUMNS: tuple[str, ...] = (
    # Target leakage / post-loan servicing
    "loan_status",
    "last_pymnt_d",
    "last_pymnt_amnt",
    "next_pymnt_d",
    "last_credit_pull_d",
    # Recovery / collection leakage
    "recoveries",
    "collection_recovery_fee",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "total_pymnt",
    "total_pymnt_inv",
    "out_prncp",
    "out_prncp_inv",
    # Settlement leakage
    "debt_settlement_flag",
    "debt_settlement_flag_date",
    "settlement_status",
    "settlement_date",
    "settlement_amount",
    "settlement_percentage",
    "settlement_term",
    # Identifiers / metadata
    "id",
    "member_id",
    "url",
    # High-cardinality noisy text
    "emp_title",
    # Excluded by design (not leakage): free text and fair-lending proxies, not
    # collectable at serving time. `desc`/`title` are free text that would only
    # become arbitrary integer codes; `zip_code`/`addr_state` are geographic
    # proxies for protected characteristics.
    "desc",
    "title",
    "zip_code",
    "addr_state",
    # Raw date columns
    "issue_d",
    "earliest_cr_line",
)


def normalise_missing(series: pd.Series) -> pd.Series:
    """Return `series` with every form of missing value as NaN.

    Flattens pandas `category` dtype (the pd.cut/pd.qcut bucket columns) to plain
    strings, maps +/-inf to NaN, and maps the literal string "nan" left behind by
    `clean_and_label` to NaN.

    Args:
        series: One raw or engineered feature column.

    Returns:
        A new Series of the same length and index.
    """
    if isinstance(series.dtype, pd.CategoricalDtype):
        series = series.astype(object).where(series.notna(), np.nan)
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return series.replace([np.inf, -np.inf], np.nan)
    return series.where(~series.isin([STRINGIFIED_MISSING, np.inf, -np.inf]), np.nan)


def to_numeric_feature(series: pd.Series) -> pd.Series:
    """Coerce an already-normalised column to float, turning non-numeric junk into NaN."""
    numeric = pd.to_numeric(series, errors="coerce").astype(float)
    return numeric.replace([np.inf, -np.inf], np.nan)


def encode_categories(series: pd.Series, classes: Sequence[str]) -> np.ndarray:
    """Encode a categorical column as positions in the training vocabulary.

    Missing values (including bucket values that fell outside every bin, e.g. a
    debt-to-income ratio above 100) become `UNKNOWN_CATEGORY` first and so get the
    "unknown" code, which every fitted vocabulary contains. Values absent from
    `classes` (strings unseen in training) encode as -1.

    Args:
        series: One categorical feature column, raw or already normalised.
        classes: The sorted training vocabulary for this column.

    Returns:
        An int64 array of codes, aligned with `series`.
    """
    values = normalise_missing(series)
    values = values.where(values.isna(), values.astype(str)).fillna(UNKNOWN_CATEGORY)
    codes = pd.Categorical(values, categories=list(classes)).codes
    return codes.astype(np.int64)


def _is_numeric_column(values: pd.Series) -> bool:
    """Whether a column's non-missing training values are all numbers."""
    if pd.api.types.is_bool_dtype(values):
        return False
    if pd.api.types.is_numeric_dtype(values):
        return True
    try:
        pd.to_numeric(values.dropna())
    except (ValueError, TypeError):
        return False
    return True


class ModelMatrixPreprocessor:
    """Fit-on-train / transform-anywhere encoder for the engineered feature frame.

    Learned attributes (available after `fit`):
        feature_names_: Model input columns, in order.
        numeric_cols_: Columns filled with their training median.
        categorical_cols_: Columns encoded as positions in `classes_`.
        medians_: Training median of each numeric column.
        classes_: Sorted training vocabulary of each categorical column. Always
            contains `UNKNOWN_CATEGORY`, so a missing value at serving time has a
            slot even when every training row was populated.
        dropped_all_missing_: Columns with no non-missing training value, which are
            left out of the model matrix since nothing can be learned from them.
        dropped_constant_: Columns holding a single value across the training rows
            once missing values are filled (for a numeric column: exactly one
            distinct non-missing value, since its missing rows are filled with that
            same value as the median), also left out of the model matrix.
    """

    def __init__(self, drop_columns: Sequence[str] = DROP_COLUMNS) -> None:
        self.drop_columns = tuple(drop_columns)
        self.target_column: str | None = None
        self.feature_names_: list[str] = []
        self.numeric_cols_: list[str] = []
        self.categorical_cols_: list[str] = []
        self.medians_: dict[str, float] = {}
        self.classes_: dict[str, list[str]] = {}
        self.dropped_all_missing_: list[str] = []
        self.dropped_constant_: list[str] = []

    def fit(self, df_train: pd.DataFrame, target_column: str) -> "ModelMatrixPreprocessor":
        """Learn medians, vocabularies and the feature set from training rows only.

        Args:
            df_train: Engineered training rows (output of `build_features`).
            target_column: Name of the label column, excluded from the features.

        Returns:
            `self`, fitted.
        """
        self.target_column = target_column
        self.feature_names_, self.numeric_cols_, self.categorical_cols_ = [], [], []
        self.medians_, self.classes_ = {}, {}
        self.dropped_all_missing_, self.dropped_constant_ = [], []

        skipped = set(self.drop_columns) | {target_column}
        for column in df_train.columns:
            if column in skipped:
                continue
            values = normalise_missing(df_train[column])
            if values.notna().sum() == 0:
                self.dropped_all_missing_.append(column)
                continue

            if _is_numeric_column(values):
                numeric = to_numeric_feature(values)
                if numeric.nunique(dropna=True) <= 1:
                    self.dropped_constant_.append(column)
                    continue
                self.feature_names_.append(column)
                self.numeric_cols_.append(column)
                self.medians_[column] = float(numeric.median())
            else:
                filled = values.where(values.isna(), values.astype(str)).fillna(UNKNOWN_CATEGORY)
                observed = set(filled.unique().tolist())
                if len(observed) <= 1:
                    self.dropped_constant_.append(column)
                    continue
                self.feature_names_.append(column)
                self.categorical_cols_.append(column)
                self.classes_[column] = sorted(observed | {UNKNOWN_CATEGORY})

        logger.info(
            "Dropped %d columns with no non-missing value in train: %s",
            len(self.dropped_all_missing_),
            self.dropped_all_missing_,
        )
        logger.info(
            "Dropped %d columns constant in train: %s",
            len(self.dropped_constant_),
            self.dropped_constant_,
        )
        logger.info(
            "Preprocessor fitted on %d rows: %d numeric and %d categorical features",
            len(df_train),
            len(self.numeric_cols_),
            len(self.categorical_cols_),
        )
        return self

    def transform(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series | None]:
        """Apply the fitted encoding to any rows (train, validation, test).

        Args:
            df: Engineered rows with at least every column in `feature_names_`.

        Returns:
            `(X, y)`: the numeric feature matrix with columns `feature_names_`, and
            the target column if `df` carries it, else None.

        Raises:
            RuntimeError: If called before `fit`.
            KeyError: If `df` is missing any fitted feature column.
        """
        if self.target_column is None:
            raise RuntimeError("ModelMatrixPreprocessor must be fitted before transform")
        missing = [column for column in self.feature_names_ if column not in df.columns]
        if missing:
            raise KeyError(f"Columns missing from the frame to transform: {missing}")

        categorical = set(self.categorical_cols_)
        encoded: dict[str, Any] = {}
        for column in self.feature_names_:
            if column in categorical:
                encoded[column] = encode_categories(df[column], self.classes_[column])
            else:
                numeric = to_numeric_feature(normalise_missing(df[column]))
                encoded[column] = numeric.fillna(self.medians_[column]).to_numpy()

        X = pd.DataFrame(encoded, index=df.index, columns=self.feature_names_)
        y = df[self.target_column] if self.target_column in df.columns else None
        return X, y

    def to_dict(self) -> dict[str, Any]:
        """Serialise the fitted state to a JSON-compatible dict."""
        return {
            "target_column": self.target_column,
            "drop_columns": list(self.drop_columns),
            "feature_names": list(self.feature_names_),
            "numeric_cols": list(self.numeric_cols_),
            "categorical_cols": list(self.categorical_cols_),
            "medians": dict(self.medians_),
            "classes": {column: list(values) for column, values in self.classes_.items()},
            "dropped_all_missing": list(self.dropped_all_missing_),
            "dropped_constant": list(self.dropped_constant_),
        }

    @classmethod
    def from_dict(cls, state: dict[str, Any]) -> "ModelMatrixPreprocessor":
        """Rebuild a fitted preprocessor from `to_dict()` output."""
        preprocessor = cls(drop_columns=state["drop_columns"])
        preprocessor.target_column = state["target_column"]
        preprocessor.feature_names_ = list(state["feature_names"])
        preprocessor.numeric_cols_ = list(state["numeric_cols"])
        preprocessor.categorical_cols_ = list(state["categorical_cols"])
        preprocessor.medians_ = {k: float(v) for k, v in state["medians"].items()}
        preprocessor.classes_ = {k: list(v) for k, v in state["classes"].items()}
        preprocessor.dropped_all_missing_ = list(state["dropped_all_missing"])
        # Absent from states serialised before constant columns were tracked.
        preprocessor.dropped_constant_ = list(state.get("dropped_constant", []))
        return preprocessor
