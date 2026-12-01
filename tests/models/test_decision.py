import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from credit_risk.api.risk_bands import assign_risk_band as api_assign_risk_band
from credit_risk.models import (
    approve_threshold_for_rate,
    assign_bands,
    band_summary,
    decision_summary,
    max_f1_threshold,
    policy_options_table,
    quantile_band_edges,
    reject_threshold_for_default_rate,
)
from credit_risk.models.decision import RISK_BAND_BINS

API_LABELS = ["Very Low", "Low", "Medium", "High", "Very High"]


@pytest.fixture
def scored():
    rng = np.random.default_rng(0)
    pd_ = pd.Series(np.round(rng.uniform(0, 1, 2_000), 2))
    actual = pd.Series((rng.uniform(0, 1, 2_000) < pd_).astype(int))
    return pd_, actual


def test_max_f1_threshold_beats_every_other_cutoff(scored):
    pd_, actual = scored

    best = max_f1_threshold(actual, pd_)

    assert best["f1"] == pytest.approx(f1_score(actual, pd_ >= best["threshold"]))
    for t in np.unique(pd_):
        assert f1_score(actual, pd_ >= t) <= best["f1"] + 1e-12


def test_decision_summary_matches_hand_counts():
    pd_ = pd.Series([0.05, 0.1, 0.2, 0.3, 0.49, 0.5, 0.9, 0.15])
    actual = pd.Series([0, 0, 1, 0, 1, 1, 1, 1])

    summary = decision_summary(pd_, actual, approve_below=0.2, reject_above=0.5)

    assert summary.index.tolist() == ["Approve", "Manual Review", "Reject"]
    assert summary["n"].tolist() == [3, 3, 2]
    assert summary["share"].sum() == pytest.approx(1)
    assert summary.loc["Approve", "default_rate"] == pytest.approx(1 / 3)
    assert summary.loc["Manual Review", "default_rate"] == pytest.approx(2 / 3)
    assert summary.loc["Reject", "mean_pd"] == pytest.approx(0.7)


def test_decision_summary_keeps_empty_tiers():
    summary = decision_summary(pd.Series([0.1, 0.15]), pd.Series([0, 1]))

    assert summary.loc["Reject", "n"] == 0
    assert pd.isna(summary.loc["Reject", "default_rate"])


def test_reject_threshold_is_the_largest_segment_meeting_the_rate():
    pd_ = pd.Series([0.9, 0.8, 0.8, 0.6, 0.4, 0.2])
    actual = pd.Series([1, 1, 0, 0, 1, 0])

    # Segment >= 0.8 defaults 2/3; >= 0.6 defaults 2/4; >= 0.4 defaults 3/5; >= 0.2: 3/6.
    assert reject_threshold_for_default_rate(pd_, actual, 0.6) == 0.4
    assert reject_threshold_for_default_rate(pd_, actual, 0.65) == 0.8
    assert reject_threshold_for_default_rate(pd_, actual, 0.5) == 0.2
    with pytest.raises(ValueError):
        reject_threshold_for_default_rate(pd_, actual, 1.01)


def test_approve_threshold_hits_the_closest_achievable_rate():
    pd_ = pd.Series([0.1] * 5 + [0.2] * 3 + [0.3] * 2)

    assert approve_threshold_for_rate(pd_, 0.5) == 0.2
    assert approve_threshold_for_rate(pd_, 0.8) == 0.3
    # 0.65 is equally far from 0.5 and 0.8: the lower cut-off wins.
    assert approve_threshold_for_rate(pd_, 0.65) == 0.2
    with pytest.raises(ValueError):
        approve_threshold_for_rate(pd_, 1.0)


def test_policy_options_table_agrees_with_decision_summary(scored):
    pd_, actual = scored

    table = policy_options_table(pd_, actual, {"current": (0.2, 0.5), "strict": (0.1, 0.3)})

    summary = decision_summary(pd_, actual, 0.1, 0.3)
    assert table.loc["strict", "reject_share"] == pytest.approx(summary.loc["Reject", "share"])
    assert table.loc["strict", "approve_default_rate"] == pytest.approx(
        summary.loc["Approve", "default_rate"]
    )
    shares = table[["approve_share", "manual_review_share", "reject_share"]].sum(axis=1)
    assert np.allclose(shares, 1)
    with pytest.raises(ValueError):
        policy_options_table(pd_, actual, {"bad": (0.6, 0.5)})


@pytest.mark.parametrize("value", [0.0, 0.1, 0.2, 0.39999, 0.4, 0.6, 0.8, 0.95, 1.0])
def test_assign_bands_matches_the_serving_api(value):
    edges = RISK_BAND_BINS[1:-1]

    band = assign_bands(pd.Series([value]), edges, API_LABELS).iloc[0]

    assert band == api_assign_risk_band(value)


def test_assign_bands_rejects_bad_edges():
    with pytest.raises(ValueError):
        assign_bands(pd.Series([0.1]), [0.3, 0.2], ["a", "b", "c"])
    with pytest.raises(ValueError):
        assign_bands(pd.Series([0.1]), [0.3], ["a", "b", "c"])


def test_quantile_band_edges_split_into_equal_shares():
    pd_ = pd.Series(np.linspace(0, 1, 1_001))

    edges = quantile_band_edges(pd_)
    summary = band_summary(pd_, pd.Series(0, index=pd_.index), edges, list("ABCDE"))

    assert edges == pytest.approx([0.2, 0.4, 0.6, 0.8])
    assert np.allclose(summary["share"], 0.2, atol=0.002)
    with pytest.raises(ValueError):
        quantile_band_edges(pd.Series([0.1] * 10 + [0.5]))


def test_band_summary_reports_every_band_and_its_range():
    pd_ = pd.Series([0.05, 0.1, 0.25, 0.3, 0.9])
    actual = pd.Series([0, 1, 0, 1, 1])

    summary = band_summary(pd_, actual, [0.2, 0.4, 0.6, 0.8], API_LABELS)

    assert summary.index.tolist() == API_LABELS
    assert summary["n"].tolist() == [2, 2, 0, 0, 1]
    assert summary.loc["Very Low", "default_rate"] == pytest.approx(0.5)
    assert summary.loc["Low", "max_pd"] == pytest.approx(0.3)
