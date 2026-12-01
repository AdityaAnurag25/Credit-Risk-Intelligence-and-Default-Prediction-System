from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_curve, precision_score, recall_score

from credit_risk.policy import DECISION_ORDER, RISK_BAND_LABELS, assign_bands, assign_decisions

__all__ = [
    "DECISION_ORDER",
    "RISK_BAND_LABELS",
    "approve_threshold_for_rate",
    "assign_bands",
    "assign_decision",
    "assign_risk_band",
    "band_summary",
    "build_scorecard",
    "decision_summary",
    "max_f1_threshold",
    "policy_options_table",
    "quantile_band_edges",
    "reject_threshold_for_default_rate",
    "sweep_thresholds",
]

DEFAULT_THRESHOLDS = np.arange(0.1, 1.0, 0.05)


def assign_risk_band(probability_default: pd.Series) -> pd.Series:
    """Risk band of each PD under the active policy (`settings.risk_band_edges`).

    Batch form of the serving API's band; see `credit_risk.policy.assign_bands`.

    Args:
        probability_default: Predicted probability of default.

    Returns:
        An ordered categorical Series of band labels, aligned with the input.
    """
    return assign_bands(probability_default)


def sweep_thresholds(y_true: pd.Series, y_prob: pd.Series, thresholds=None) -> pd.DataFrame:
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS

    results = []
    for threshold in thresholds:
        preds = np.where(y_prob >= threshold, 1, 0)
        results.append(
            {
                "threshold": threshold,
                "precision": precision_score(y_true, preds, zero_division=0),
                "recall": recall_score(y_true, preds, zero_division=0),
                "f1_score": f1_score(y_true, preds, zero_division=0),
            }
        )
    return pd.DataFrame(results)


def assign_decision(
    probability_default: pd.Series,
    approve_below: float | None = None,
    reject_above: float | None = None,
) -> pd.Series:
    """Lending decision of each PD; batch form of the serving API's decision.

    Args:
        probability_default: Predicted probability of default.
        approve_below: PDs below this are approved. Defaults to
            `settings.decision_approve_below`.
        reject_above: PDs at or above this are rejected. Defaults to
            `settings.decision_reject_above`.

    Returns:
        "Approve", "Manual Review" or "Reject" per PD, aligned with the input.
    """
    return assign_decisions(probability_default, approve_below, reject_above)


def build_scorecard(y_true: pd.Series, y_prob: pd.Series) -> pd.DataFrame:
    """Per-loan risk score, band and decision under the active policy.

    Args:
        y_true: Realised outcome (1 = default).
        y_prob: Predicted (calibrated) probability of default.

    Returns:
        `risk_score` (`(1 - PD) * 1000`), `probability_default`, `risk_band`,
        `decision` and `actual` per loan.
    """
    scorecard = pd.DataFrame({"probability_default": y_prob, "actual": y_true})
    scorecard["risk_score"] = ((1 - scorecard["probability_default"]) * 1000).astype(int)
    scorecard["risk_band"] = assign_risk_band(scorecard["probability_default"])
    scorecard["decision"] = assign_decision(scorecard["probability_default"])
    return scorecard[["risk_score", "probability_default", "risk_band", "decision", "actual"]]


def max_f1_threshold(y_true: pd.Series, y_prob: pd.Series) -> dict[str, float]:
    """Classification threshold that maximises F1, predicting default when `y_prob >= t`.

    Every distinct score is a candidate, so the result does not depend on a grid.
    Choose it on a validation split and report it on test, never the other way round.

    Args:
        y_true: Binary target values (1 = default).
        y_prob: Predicted probability of default.

    Returns:
        `threshold`, plus the `precision`, `recall` and `f1` it gives on these rows.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    # The last precision/recall pair has no threshold (it is the "predict nothing" end).
    precision, recall = precision[:-1], recall[:-1]
    denominator = precision + recall
    f1 = np.divide(
        2 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    best = int(np.argmax(f1))
    return {
        "threshold": float(thresholds[best]),
        "precision": float(precision[best]),
        "recall": float(recall[best]),
        "f1": float(f1[best]),
    }


def decision_summary(
    probability_default: pd.Series,
    actual: pd.Series,
    approve_below: float | None = None,
    reject_above: float | None = None,
) -> pd.DataFrame:
    """Share, realised default rate and mean PD of each decision tier.

    Args:
        probability_default: Predicted (calibrated) probability of default.
        actual: Realised outcome (1 = default), aligned with `probability_default`.
        approve_below: PDs below this are approved. Defaults to
            `settings.decision_approve_below`.
        reject_above: PDs at or above this are rejected; the rest go to manual review.
            Defaults to `settings.decision_reject_above`.

    Returns:
        One row per decision in `DECISION_ORDER` (tiers with no loans have `n` = 0),
        with `n`, `share`, `default_rate` and `mean_pd`.
    """
    probability_default = pd.Series(np.asarray(probability_default, dtype=float))
    frame = pd.DataFrame(
        {
            "decision": assign_decision(probability_default, approve_below, reject_above),
            "actual": np.asarray(actual),
            "probability_default": probability_default,
        }
    )
    summary = frame.groupby("decision").agg(
        n=("actual", "size"),
        default_rate=("actual", "mean"),
        mean_pd=("probability_default", "mean"),
    )
    summary = summary.reindex(list(DECISION_ORDER))
    summary["n"] = summary["n"].fillna(0).astype("int64")
    summary.insert(1, "share", summary["n"] / len(frame))
    return summary


def reject_threshold_for_default_rate(
    probability_default: pd.Series, actual: pd.Series, min_default_rate: float
) -> float:
    """Lowest PD cut-off whose reject segment still defaults at least `min_default_rate`.

    The reject segment is every loan with PD at or above the cut-off. Among the
    distinct PD values, the lowest one is returned for which the pooled realised
    default rate of that segment is at least `min_default_rate`, i.e. the largest
    reject segment meeting the target.

    Args:
        probability_default: Predicted probability of default (use validation rows).
        actual: Realised outcome (1 = default).
        min_default_rate: Required pooled default rate of the reject segment.

    Returns:
        The cut-off, to be used as `reject_above`.

    Raises:
        ValueError: If no segment reaches `min_default_rate`.
    """
    frame = pd.DataFrame(
        {"pd": np.asarray(probability_default, dtype=float), "actual": np.asarray(actual)}
    )
    by_score = frame.groupby("pd")["actual"].agg(["sum", "size"]).sort_index(ascending=False)
    pooled_rate = by_score["sum"].cumsum() / by_score["size"].cumsum()
    meeting = pooled_rate[pooled_rate >= min_default_rate]
    if meeting.empty:
        raise ValueError(f"no reject segment reaches a default rate of {min_default_rate}")
    return float(meeting.index.min())


def approve_threshold_for_rate(probability_default: pd.Series, approve_rate: float) -> float:
    """PD cut-off whose approve segment (PD below it) is closest to `approve_rate`.

    Candidates are the distinct PD values, so with tied (e.g. isotonic) scores the
    achieved share can differ from the target; ties between two equally close
    candidates go to the lower, more conservative cut-off.

    Args:
        probability_default: Predicted probability of default (use validation rows).
        approve_rate: Target share of loans approved, in (0, 1).

    Returns:
        The cut-off, to be used as `approve_below`.
    """
    if not 0 < approve_rate < 1:
        raise ValueError(f"approve_rate must be in (0, 1), got {approve_rate}")
    scores = np.sort(np.asarray(probability_default, dtype=float))
    candidates = np.unique(scores)
    share_below = np.searchsorted(scores, candidates, side="left") / len(scores)
    return float(candidates[int(np.argmin(np.abs(share_below - approve_rate)))])


def policy_options_table(
    probability_default: pd.Series,
    actual: pd.Series,
    options: Mapping[str, tuple[float, float]],
) -> pd.DataFrame:
    """Compare decision policies on one set of scored loans.

    Args:
        probability_default: Predicted probability of default.
        actual: Realised outcome (1 = default).
        options: Mapping of option name to `(approve_below, reject_above)`.

    Returns:
        One row per option with its two cut-offs and, per decision tier, the share
        of loans and their realised default rate.
    """
    rows = []
    for name, (approve_below, reject_above) in options.items():
        if approve_below > reject_above:
            raise ValueError(
                f"option {name!r}: approve_below {approve_below} exceeds reject_above "
                f"{reject_above}"
            )
        summary = decision_summary(probability_default, actual, approve_below, reject_above)
        row: dict[str, object] = {
            "option": name,
            "approve_below": approve_below,
            "reject_above": reject_above,
        }
        for decision in DECISION_ORDER:
            key = decision.lower().replace(" ", "_")
            row[f"{key}_share"] = summary.loc[decision, "share"]
            row[f"{key}_default_rate"] = summary.loc[decision, "default_rate"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("option")


def quantile_band_edges(
    probability_default: pd.Series, quantiles: Sequence[float] = (0.2, 0.4, 0.6, 0.8)
) -> list[float]:
    """Band edges at PD quantiles, e.g. quintiles so each band holds ~20% of loans.

    Args:
        probability_default: Predicted probability of default (use validation rows).
        quantiles: Increasing quantile levels in (0, 1), one per interior edge.

    Returns:
        The interior edges, strictly increasing.

    Raises:
        ValueError: If tied scores make two edges coincide.
    """
    edges = [float(e) for e in np.quantile(np.asarray(probability_default, float), quantiles)]
    if any(b <= a for a, b in zip(edges, edges[1:], strict=False)):
        raise ValueError(f"quantile edges are not strictly increasing: {edges}")
    return edges


def band_summary(
    probability_default: pd.Series,
    actual: pd.Series,
    edges: Sequence[float] | None = None,
    labels: Sequence[str] = RISK_BAND_LABELS,
) -> pd.DataFrame:
    """Share, realised default rate and PD range of each band.

    Args:
        probability_default: Predicted probability of default.
        actual: Realised outcome (1 = default).
        edges: Interior band edges, see `credit_risk.policy.assign_bands`. Defaults
            to `settings.risk_band_edges`.
        labels: Band names, lowest risk first.

    Returns:
        One row per label (empty bands included, with `n` = 0), with `n`, `share`,
        `default_rate`, `mean_pd`, `min_pd` and `max_pd`.
    """
    probability_default = pd.Series(np.asarray(probability_default, dtype=float))
    frame = pd.DataFrame(
        {
            "band": assign_bands(probability_default, edges, labels),
            "actual": np.asarray(actual),
            "pd": probability_default,
        }
    )
    summary = frame.groupby("band", observed=False).agg(
        n=("actual", "size"),
        default_rate=("actual", "mean"),
        mean_pd=("pd", "mean"),
        min_pd=("pd", "min"),
        max_pd=("pd", "max"),
    )
    summary.insert(1, "share", summary["n"] / len(frame))
    return summary
