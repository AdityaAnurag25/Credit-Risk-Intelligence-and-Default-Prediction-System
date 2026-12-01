import logging
from pathlib import Path

import numpy as np
import pandas as pd

from credit_risk.data.load import _infer_whole_file_dtypes

logger = logging.getLogger(__name__)


def generate_audit_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column dtype, missing count/percent and distinct-value count of a frame.

    Args:
        df: Any frame, typically the raw loan data.

    Returns:
        One row per column of `df`, in column order.
    """
    return pd.DataFrame(
        {
            "column": df.columns,
            "dtype": df.dtypes.values,
            "missing_count": df.isnull().sum().values,
            "missing_percent": (df.isnull().sum().values / len(df)) * 100,
            "unique_values": [df[col].nunique() for col in df.columns],
        }
    )


def audit_csv_in_chunks(path: str | Path, chunksize: int = 100_000) -> pd.DataFrame:
    """Column audit of a CSV too large to load at once, with exact counts.

    Produces the same table as `generate_audit_table(pd.read_csv(path, low_memory=False))`
    while holding only one chunk of rows plus the distinct values seen so far in
    memory. The file is read twice: a first pass pins every column whose inferred
    dtype varies between chunks to the dtype a whole-file read would give, so values
    are parsed (and counted as distinct) exactly as a single read would parse them.
    Distinct numeric values are kept as sorted NumPy arrays and distinct text values
    as Python sets, so both missing and distinct counts are exact, not estimates.

    Args:
        path: Path to the CSV file.
        chunksize: Number of rows parsed per chunk.

    Returns:
        One row per CSV column, in header order, with columns `column`, `dtype`
        (as a string), `missing_count`, `missing_percent` and `unique_values`.
    """
    columns = list(pd.read_csv(path, nrows=0).columns)
    dtype_overrides = _infer_whole_file_dtypes(path, columns, chunksize)
    if dtype_overrides:
        logger.info("Pinning dtypes that vary between chunks: %s", dtype_overrides)

    n_rows = 0
    missing = pd.Series(0, index=columns, dtype="int64")
    dtypes: dict[str, str] = {}
    numeric_values: dict[str, np.ndarray] = {}
    text_values: dict[str, set] = {}

    reader = pd.read_csv(path, dtype=dtype_overrides, chunksize=chunksize, low_memory=False)
    for chunk in reader:
        n_rows += len(chunk)
        missing = missing.add(chunk.isna().sum(), fill_value=0).astype("int64")
        for col in columns:
            series = chunk[col]
            dtypes.setdefault(col, str(series.dtype))
            values = series.dropna()
            if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
                # Native dtype, so large integers are never rounded through float64.
                array = values.to_numpy()
                seen = numeric_values.get(col)
                merged = array if seen is None else np.concatenate([seen, array])
                numeric_values[col] = np.unique(merged)
            else:
                text_values.setdefault(col, set()).update(values.unique().tolist())

    unique_counts = [
        len(numeric_values[col]) if col in numeric_values else len(text_values.get(col, ()))
        for col in columns
    ]
    missing_counts = missing.loc[columns].to_numpy()
    return pd.DataFrame(
        {
            "column": columns,
            "dtype": [dtypes.get(col, "object") for col in columns],
            "missing_count": missing_counts,
            "missing_percent": missing_counts / n_rows * 100 if n_rows else np.nan,
            "unique_values": unique_counts,
        }
    )
