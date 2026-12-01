import numpy as np
import pandas as pd
import pytest

from credit_risk.api.decision import assign_decision as api_assign_decision
from credit_risk.api.risk_bands import assign_risk_band as api_assign_risk_band
from credit_risk.config import Settings, settings
from credit_risk.models import assign_decision, assign_risk_band, build_scorecard
from credit_risk.policy import RISK_BAND_LABELS, assign_bands, assign_decisions

# Expected values under the defaults in Settings; the tests below pass the cut-offs
# explicitly so a local .env cannot change what they check.
EDGES = (0.07, 0.10, 0.15, 0.22)
APPROVE_BELOW, REJECT_ABOVE = 0.20, 0.35

BAND_CASES = [
    (0.0, "Very Low"),
    (0.0699, "Very Low"),
    (0.07, "Low"),
    (0.10, "Medium"),
    (0.15, "High"),
    (0.20, "High"),
    (0.22, "Very High"),
    (0.35, "Very High"),
    (1.0, "Very High"),
]
DECISION_CASES = [
    (0.0, "Approve"),
    (0.1999, "Approve"),
    (0.20, "Manual Review"),
    (0.3499, "Manual Review"),
    (0.35, "Reject"),
    (1.0, "Reject"),
]


def test_settings_defaults_are_the_frozen_policy():
    defaults = Settings(_env_file=None)
    assert defaults.risk_band_edges == EDGES
    assert (defaults.decision_approve_below, defaults.decision_reject_above) == (
        APPROVE_BELOW,
        REJECT_ABOVE,
    )


@pytest.mark.parametrize(("value", "expected"), BAND_CASES)
def test_band_edges_are_left_closed(value, expected):
    assert assign_bands([value], EDGES).iloc[0] == expected


@pytest.mark.parametrize(("value", "expected"), DECISION_CASES)
def test_decision_cut_offs(value, expected):
    assert assign_decisions([value], APPROVE_BELOW, REJECT_ABOVE).iloc[0] == expected


@pytest.mark.parametrize(
    "edges",
    [(0.1, 0.07, 0.15, 0.22), (0.07, 0.10, 0.15), (0.0, 0.1, 0.15, 0.22), (0.07, 0.1, 0.15, 1.0)],
)
def test_settings_reject_bad_band_edges(edges):
    with pytest.raises(ValueError):
        Settings(_env_file=None, risk_band_edges=edges)


def test_settings_reject_crossed_decision_thresholds():
    with pytest.raises(ValueError):
        Settings(_env_file=None, decision_approve_below=0.4, decision_reject_above=0.3)


def test_api_and_batch_paths_agree():
    values = sorted(
        {v for v, _ in BAND_CASES + DECISION_CASES}
        | {*settings.risk_band_edges, settings.decision_approve_below}
        | {settings.decision_reject_above, *np.linspace(0, 1, 201).round(4)}
    )
    batch = pd.Series(values)

    batch_bands = assign_risk_band(batch)
    batch_decisions = assign_decision(batch)
    scorecard = build_scorecard(pd.Series(0, index=batch.index), batch)

    assert [api_assign_risk_band(v) for v in values] == batch_bands.tolist()
    assert [api_assign_decision(v) for v in values] == batch_decisions.tolist()
    assert scorecard["risk_band"].tolist() == batch_bands.tolist()
    assert scorecard["decision"].tolist() == batch_decisions.tolist()
    assert list(batch_bands.cat.categories) == list(RISK_BAND_LABELS)
    assert batch_bands.notna().all()


def test_api_follows_settings_at_call_time(monkeypatch):
    monkeypatch.setattr(settings, "risk_band_edges", (0.1, 0.2, 0.3, 0.4))
    monkeypatch.setattr(settings, "decision_approve_below", 0.5)
    monkeypatch.setattr(settings, "decision_reject_above", 0.6)

    assert api_assign_risk_band(0.25) == "Medium"
    assert api_assign_decision(0.55) == "Manual Review"
    assert assign_risk_band(pd.Series([0.25])).iloc[0] == "Medium"
