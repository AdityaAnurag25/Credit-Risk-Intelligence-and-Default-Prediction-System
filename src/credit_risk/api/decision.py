from credit_risk.policy import decision


def assign_decision(probability_default: float) -> str:
    """Map a predicted probability of default to a lending decision.

    A thin wrapper around `credit_risk.policy.decision`: approve below
    `settings.decision_approve_below`, reject at or above
    `settings.decision_reject_above`, manual review in between, the same rule batch
    scoring uses.
    """
    return decision(probability_default)
