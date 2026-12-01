import logging
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from credit_risk.data.clean import TARGET_STATUSES

logger = logging.getLogger(__name__)

ISSUE_DATE_FORMAT = "%b-%Y"
MATURITY_COLUMNS: tuple[str, ...] = ("loan_status", "issue_d", "term")
CHARGED_OFF_STATUS = "Charged Off"
_COUNT_COLUMNS = ["n_loans", "n_resolved", "n_charged_off"]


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


def _add_maturity_rates(counts: pd.DataFrame) -> pd.DataFrame:
    counts = counts.copy()
    counts["resolved_share"] = counts["n_resolved"] / counts["n_loans"]
    resolved = counts["n_resolved"].where(counts["n_resolved"] > 0)
    counts["default_rate"] = counts["n_charged_off"] / resolved
    return counts


def label_maturity_by_vintage(path: str | Path, chunksize: int = 500_000) -> pd.DataFrame:
    """Count loans, resolved loans and charge-offs per issue month and term.

    Reads only `loan_status`, `issue_d` and `term`, chunk by chunk. A loan counts as
    resolved when its status is one `clean_and_label` turns into a label ("Fully
    Paid" or "Charged Off"); every other status (current, late, in grace period,
    the "Does not meet the credit policy" variants) has no training label. Rows
    whose issue date can't be parsed or whose term is missing are left out and
    counted in a warning.

    Args:
        path: Path to the raw loan CSV.
        chunksize: Number of raw rows parsed per chunk.

    Returns:
        A frame indexed by (`issue_month` as a monthly Period, `term`), sorted, with
        `n_loans`, `n_resolved`, `n_charged_off`, `resolved_share` (resolved / all
        loans) and `default_rate` (charge-offs / resolved loans, NaN when none are
        resolved).
    """
    parts: list[pd.DataFrame] = []
    n_skipped = 0
    reader = pd.read_csv(path, usecols=list(MATURITY_COLUMNS), dtype=str, chunksize=chunksize)
    for chunk in reader:
        status = chunk["loan_status"].str.strip()
        issue_month = pd.to_datetime(
            chunk["issue_d"].str.strip(), format=ISSUE_DATE_FORMAT, errors="coerce"
        ).dt.to_period("M")
        frame = pd.DataFrame(
            {
                "issue_month": issue_month,
                "term": chunk["term"].str.strip(),
                "resolved": status.isin(TARGET_STATUSES),
                "charged_off": status == CHARGED_OFF_STATUS,
            }
        )
        usable = frame["issue_month"].notna() & frame["term"].notna()
        n_skipped += int((~usable).sum())
        parts.append(
            frame[usable]
            .groupby(["issue_month", "term"])
            .agg(
                n_loans=("resolved", "size"),
                n_resolved=("resolved", "sum"),
                n_charged_off=("charged_off", "sum"),
            )
        )
    if n_skipped:
        logger.warning("Skipped %d row(s) without a parseable issue month or term", n_skipped)

    counts = pd.concat(parts).groupby(level=["issue_month", "term"]).sum().astype("int64")
    return _add_maturity_rates(counts.sort_index())


def aggregate_label_maturity(table: pd.DataFrame, freq: str = "Q") -> pd.DataFrame:
    """Roll a monthly `label_maturity_by_vintage` table up to a coarser period.

    Counts are summed and the rates recomputed from the sums, so each period's
    rates are pooled over its loans rather than averaged over its months.

    Args:
        table: Output of `label_maturity_by_vintage`.
        freq: Target pandas period frequency, e.g. "Q" or "Y".

    Returns:
        The same columns, indexed by (`issue_period`, `term`).
    """
    counts = table[_COUNT_COLUMNS].reset_index()
    counts["issue_period"] = counts["issue_month"].dt.asfreq(freq)
    rolled = counts.groupby(["issue_period", "term"])[_COUNT_COLUMNS].sum()
    return _add_maturity_rates(rolled.sort_index())


def last_mature_month(table: pd.DataFrame, min_resolved_share: float = 0.95) -> dict[str, str]:
    """Latest issue month, per term, whose resolved share is still at least a threshold.

    Resolved share falls steadily for recent vintages, which have not had time to
    run to term; early vintages can also dip (statuses that `clean_and_label` does
    not label), which is why the scan runs from the most recent month backwards.

    Args:
        table: Output of `label_maturity_by_vintage`.
        min_resolved_share: Smallest acceptable share of resolved loans.

    Returns:
        Mapping of term to "YYYY-MM", in the format of `settings.maturity_cutoffs`.
        A term with no month meeting the threshold is left out.
    """
    cutoffs: dict[str, str] = {}
    shares = table["resolved_share"]
    for term in shares.index.get_level_values("term").unique():
        term_shares = shares.xs(term, level="term").sort_index()
        mature = term_shares[term_shares >= min_resolved_share]
        if mature.empty:
            logger.warning(
                "No %s vintage reaches a resolved share of %.2f", term, min_resolved_share
            )
            continue
        cutoffs[str(term)] = str(mature.index.max())
    return dict(sorted(cutoffs.items()))
