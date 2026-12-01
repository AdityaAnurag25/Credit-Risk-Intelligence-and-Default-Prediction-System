"""Risk-band and lending-decision policy.

The single implementation of band and decision assignment. The serving API, the
dashboard and batch scoring (`credit_risk.models.decision`) all call into this
module, and the cut-offs are read from `settings` at call time.

Bands are left-closed: with edges `(e1, e2, e3, e4)` they are `[0, e1)`,
`[e1, e2)`, `[e2, e3)`, `[e3, e4)` and `[e4, 1]`, so a PD of exactly 0 falls in the
lowest band, a PD of exactly 1 in the highest, and a PD equal to an edge in the band
that starts there.

Decisions: PD below `decision_approve_below` is approved, PD at or above
`decision_reject_above` is rejected, and everything in between goes to manual review.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from credit_risk.config import settings

RISK_BAND_LABELS: tuple[str, ...] = ("Very Low", "Low", "Medium", "High", "Very High")
DECISION_ORDER: tuple[str, ...] = ("Approve", "Manual Review", "Reject")


def _validated_edges(edges: Sequence[float] | None, n_labels: int) -> np.ndarray:
    values = np.asarray(settings.risk_band_edges if edges is None else edges, dtype=float)
    if values.ndim != 1 or len(values) != n_labels - 1:
        raise ValueError(f"expected {n_labels - 1} edges for {n_labels} labels")
    if np.any(np.diff(values) <= 0):
        raise ValueError(f"edges must be strictly increasing, got {values.tolist()}")
    return values


def band_codes(
    probability_default: Sequence[float] | np.ndarray | pd.Series,
    edges: Sequence[float] | None = None,
    n_labels: int = len(RISK_BAND_LABELS),
) -> np.ndarray:
    """Index of the risk band of each PD, 0 being the lowest-risk band.

    Args:
        probability_default: Predicted probabilities of default.
        edges: Strictly increasing interior band edges, one fewer than the number of
            labels. Defaults to `settings.risk_band_edges`.
        n_labels: Number of bands.

    Returns:
        An integer array aligned with the input.
    """
    values = np.asarray(probability_default, dtype=float)
    return np.searchsorted(_validated_edges(edges, n_labels), values, side="right")


def assign_bands(
    probability_default: Sequence[float] | np.ndarray | pd.Series,
    edges: Sequence[float] | None = None,
    labels: Sequence[str] = RISK_BAND_LABELS,
) -> pd.Series:
    """Risk band of each PD, as an ordered categorical Series.

    Args:
        probability_default: Predicted probabilities of default.
        edges: Interior band edges. Defaults to `settings.risk_band_edges`.
        labels: Band names, lowest risk first.

    Returns:
        Band labels, aligned with (and indexed like) the input when it is a Series.
    """
    codes = band_codes(probability_default, edges, len(labels))
    index = probability_default.index if isinstance(probability_default, pd.Series) else None
    return pd.Series(
        pd.Categorical.from_codes(codes, categories=list(labels), ordered=True),
        index=index,
        name="risk_band",
    )


def assign_decisions(
    probability_default: Sequence[float] | np.ndarray | pd.Series,
    approve_below: float | None = None,
    reject_above: float | None = None,
) -> pd.Series:
    """Lending decision of each PD.

    Args:
        probability_default: Predicted probabilities of default.
        approve_below: PDs below this are approved. Defaults to
            `settings.decision_approve_below`.
        reject_above: PDs at or above this are rejected. Defaults to
            `settings.decision_reject_above`.

    Returns:
        "Approve", "Manual Review" or "Reject" per PD, aligned with (and indexed like)
        the input when it is a Series.
    """
    if approve_below is None:
        approve_below = settings.decision_approve_below
    if reject_above is None:
        reject_above = settings.decision_reject_above
    if approve_below > reject_above:
        raise ValueError(f"approve_below {approve_below} exceeds reject_above {reject_above}")
    values = np.asarray(probability_default, dtype=float)
    decisions = np.select(
        [values < approve_below, values >= reject_above],
        [DECISION_ORDER[0], DECISION_ORDER[2]],
        default=DECISION_ORDER[1],
    )
    index = probability_default.index if isinstance(probability_default, pd.Series) else None
    return pd.Series(decisions, index=index, name="decision")


def risk_band(probability_default: float) -> str:
    """Risk band of a single PD; see `assign_bands`."""
    return RISK_BAND_LABELS[int(band_codes([probability_default])[0])]


def decision(probability_default: float) -> str:
    """Lending decision for a single PD; see `assign_decisions`."""
    return str(assign_decisions([probability_default]).iloc[0])
