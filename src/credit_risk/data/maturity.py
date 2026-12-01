import logging
from collections.abc import Mapping

import pandas as pd

logger = logging.getLogger(__name__)

ISSUE_DATE_FORMAT = "%b-%Y"


def filter_mature_vintages(
    df: pd.DataFrame,
    cutoffs: Mapping[str, str],
    term_column: str = "term",
    date_column: str = "issue_d",
) -> pd.DataFrame:
    """Keep only loans from vintages old enough for their outcome to be known.

    A loan is kept when its issue month is on or before the cutoff month for its
    term. Rows whose term has no cutoff, or whose issue date can't be parsed, are
    dropped and the count is logged. Expects the output of `clean_and_label`
    (string columns already stripped). Column dtypes and values are left untouched;
    in particular `date_column` stays a "%b-%Y" string.

    Args:
        df: Cleaned loan frame.
        cutoffs: Mapping of term (e.g. "36 months") to last included issue month
            as "YYYY-MM".
        term_column: Name of the loan-term column.
        date_column: Name of the issue-date column, formatted "%b-%Y".

    Returns:
        A new frame holding the subset of rows from mature vintages.
    """
    cutoff_months = {term: pd.Period(month, freq="M") for term, month in cutoffs.items()}

    issue_month = pd.to_datetime(df[date_column], format=ISSUE_DATE_FORMAT, errors="coerce")
    issue_month = issue_month.dt.to_period("M")
    term = df[term_column]

    unknown_term = ~term.isin(list(cutoff_months))
    if unknown_term.any():
        logger.warning(
            "Dropping %d row(s) whose %r has no maturity cutoff: %s",
            int(unknown_term.sum()),
            term_column,
            sorted(term[unknown_term].astype(str).unique().tolist()),
        )

    unparsed_date = issue_month.isna() & ~unknown_term
    if unparsed_date.any():
        logger.warning(
            "Dropping %d row(s) whose %r could not be parsed as %s",
            int(unparsed_date.sum()),
            date_column,
            ISSUE_DATE_FORMAT,
        )

    keep = pd.Series(False, index=df.index)
    for term_value, cutoff in cutoff_months.items():
        keep |= (term == term_value) & (issue_month <= cutoff)

    return df.loc[keep.to_numpy()]
