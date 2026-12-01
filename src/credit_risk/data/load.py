import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

from credit_risk.data.clean import clean_and_label
from credit_risk.data.leakage import LEAKY_COLUMNS, NEVER_READ_COLUMNS, drop_leaky_columns
from credit_risk.data.maturity import filter_mature_vintages

logger = logging.getLogger(__name__)

TERM_COLUMN = "term"


def load_raw_data(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def _default_usecols(path: str | Path) -> list[str]:
    header = pd.read_csv(path, nrows=0).columns
    skipped = set(LEAKY_COLUMNS) | set(NEVER_READ_COLUMNS)
    return [col for col in header if col not in skipped]


def _merge_chunk_dtypes(dtypes: set[str]) -> str:
    """Return the dtype a single whole-file read would infer from per-chunk dtypes.

    An all-empty chunk is inferred as float64, which is why a float64 chunk next to
    an object chunk still resolves to object.
    """
    if len(dtypes) == 1:
        return next(iter(dtypes))
    if dtypes <= {"int64", "float64"}:
        return "float64"
    return "object"


def _infer_whole_file_dtypes(
    path: str | Path, usecols: Sequence[str], chunksize: int
) -> dict[str, str]:
    """Pre-scan the CSV so every chunk of the real read gets the same dtypes.

    Chunked reads infer dtypes per chunk, so a column can come back float64 in one
    chunk (e.g. all empty) and object in another, which would make the concatenated
    frame differ from a single `pd.read_csv(path, low_memory=False)`. Only columns
    whose inferred dtype varies between chunks are returned.
    """
    seen: dict[str, set[str]] = {col: set() for col in usecols}
    reader = pd.read_csv(path, usecols=usecols, chunksize=chunksize, low_memory=False)
    for chunk in reader:
        for col, dtype in chunk.dtypes.items():
            seen[col].add(str(dtype))
    return {col: _merge_chunk_dtypes(dtypes) for col, dtypes in seen.items() if len(dtypes) > 1}


def load_training_frame(
    path: str | Path,
    cutoffs: Mapping[str, str] | None = None,
    chunksize: int = 200_000,
    usecols: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load, clean, label and leakage-filter the raw loan CSV chunk by chunk.

    Equivalent to `load_raw_data -> clean_and_label -> drop_leaky_columns` (followed
    by `filter_mature_vintages` when `cutoffs` is given), but only one raw chunk is in
    memory at a time and unused columns are never parsed. With the default `usecols`,
    the result simply lacks the `LEAKY_COLUMNS` and `NEVER_READ_COLUMNS`.

    Args:
        path: Path to the raw loan CSV.
        cutoffs: Optional mapping of term to last included issue month ("YYYY-MM").
            When given, only mature vintages are kept; see `filter_mature_vintages`.
        chunksize: Number of raw rows parsed per chunk.
        usecols: Columns to read. Defaults to every header column except
            `LEAKY_COLUMNS` and `NEVER_READ_COLUMNS`.

    Returns:
        The cleaned, labelled frame, indexed by row position in the raw file.
    """
    columns = list(usecols) if usecols is not None else _default_usecols(path)
    dtype_overrides = _infer_whole_file_dtypes(path, columns, chunksize)
    if dtype_overrides:
        logger.info("Pinning dtypes that vary between chunks: %s", dtype_overrides)

    raw_rows = 0
    labelled_by_term: Counter[str] = Counter()
    kept_by_term: Counter[str] = Counter()
    parts: list[pd.DataFrame] = []

    reader = pd.read_csv(
        path, usecols=columns, dtype=dtype_overrides, chunksize=chunksize, low_memory=False
    )
    for chunk in reader:
        raw_rows += len(chunk)
        chunk = clean_and_label(chunk)
        labelled_by_term.update(chunk[TERM_COLUMN].value_counts().to_dict())
        if cutoffs is not None:
            chunk = filter_mature_vintages(chunk, cutoffs, term_column=TERM_COLUMN)
            kept_by_term.update(chunk[TERM_COLUMN].value_counts().to_dict())
        parts.append(chunk)

    df = drop_leaky_columns(pd.concat(parts))

    logger.info(
        "Read %d raw rows; %d resolved (Fully Paid / Charged Off) by term: %s",
        raw_rows,
        sum(labelled_by_term.values()),
        dict(labelled_by_term),
    )
    if cutoffs is not None:
        logger.info(
            "Maturity filter %s kept %d rows by term: %s",
            dict(cutoffs),
            len(df),
            dict(kept_by_term),
        )
    return df
