from credit_risk.policy import RISK_BAND_LABELS, risk_band

__all__ = ["RISK_BAND_LABELS", "assign_risk_band"]


def assign_risk_band(probability_default: float) -> str:
    """Map a predicted probability of default to a risk band.

    A thin wrapper around `credit_risk.policy.risk_band`: left-closed bands cut at
    `settings.risk_band_edges`, PD 0 in "Very Low" and PD 1 in "Very High", the
    same assignment batch scoring uses.
    """
    return risk_band(probability_default)
