"""Guard tests for the serving artifacts committed under models/.

These run against the real repository files, with no settings overrides, so a
missing, stale or mutually inconsistent artifact fails CI instead of failing on
the first request to a fresh deployment.
"""

import json
import math
from pathlib import Path

import joblib
import pandas as pd
import pytest
import sklearn
import streamlit as st
import xgboost
from streamlit.testing.v1 import AppTest

from credit_risk.api.decision import assign_decision
from credit_risk.api.features import (
    build_feature_row,
    load_category_vocab,
    load_feature_defaults,
    load_loan_size_edges,
)
from credit_risk.api.risk_bands import assign_risk_band
from credit_risk.api.schemas import LoanApplication
from credit_risk.config import settings
from credit_risk.data.leakage import LEAKY_COLUMNS
from credit_risk.features import build_features
from credit_risk.models.decision import assign_decision as batch_assign_decision
from credit_risk.models.decision import assign_risk_band as batch_assign_risk_band
from credit_risk.models.preprocess import DROP_COLUMNS, UNKNOWN_CATEGORY

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
APP_PATH = REPO_ROOT / "streamlit_app.py"

ARTIFACT_NAMES = (
    "champion.joblib",
    "champion_metadata.json",
    "category_vocab.json",
    "feature_defaults.json",
    "loan_size_bins.json",
)
# Matches the pre-commit check-added-large-files limit.
MAX_ARTIFACT_BYTES = 2048 * 1024

# The sample request from docs/RUNBOOK.md, section 4.
RUNBOOK_APPLICATION = {
    "loan_amnt": 15000,
    "term": "36 months",
    "int_rate": 13.5,
    "installment": 450.0,
    "grade": "B",
    "sub_grade": "B3",
    "emp_length": "5 years",
    "home_ownership": "RENT",
    "annual_inc": 65000,
    "verification_status": "Verified",
    "purpose": "debt_consolidation",
    "dti": 18.5,
    "delinq_2yrs": 0,
    "earliest_cr_line": "Jan-2010",
    "inq_last_6mths": 1,
    "open_acc": 8,
    "pub_rec": 0,
    "revol_bal": 12000,
    "revol_util": 45.0,
    "total_acc": 20,
    "initial_list_status": "w",
    "application_type": "Individual",
}


@pytest.fixture(scope="module")
def metadata() -> dict:
    return json.loads((MODELS_DIR / "champion_metadata.json").read_text())


@pytest.fixture(scope="module")
def champion():
    return joblib.load(MODELS_DIR / "champion.joblib")


@pytest.fixture(scope="module")
def vocab() -> dict[str, list[str]]:
    return load_category_vocab(MODELS_DIR / "category_vocab.json")


@pytest.fixture(scope="module")
def defaults() -> dict[str, float]:
    return load_feature_defaults(MODELS_DIR / "feature_defaults.json")


@pytest.fixture(scope="module")
def loan_size_edges() -> list[float]:
    return load_loan_size_edges(MODELS_DIR / "loan_size_bins.json")


@pytest.mark.parametrize("name", ARTIFACT_NAMES)
def test_artifact_is_committed_and_under_the_size_limit(name):
    path = MODELS_DIR / name
    assert path.is_file(), f"{path} is missing"
    assert 0 < path.stat().st_size < MAX_ARTIFACT_BYTES


def test_the_app_reads_artifacts_from_the_committed_directory():
    assert settings.models_dir.resolve() == MODELS_DIR.resolve()


def test_feature_names_contain_no_leaky_or_dropped_columns(metadata):
    features = set(metadata["feature_names"])
    assert not features & set(LEAKY_COLUMNS)
    assert not features & set(DROP_COLUMNS)
    assert settings.target_column not in features


def test_model_columns_match_the_metadata(champion, metadata):
    assert list(champion.feature_names_in_) == metadata["feature_names"]


def test_metadata_policy_matches_settings(metadata):
    assert metadata["decision_thresholds"] == {
        "approve_below": settings.decision_approve_below,
        "reject_above": settings.decision_reject_above,
    }
    assert metadata["risk_band_edges"] == list(settings.risk_band_edges)


def test_metadata_environment_matches_installed_libraries(metadata):
    environment = metadata["environment"]
    assert environment["xgboost"] == xgboost.__version__
    assert environment["scikit-learn"] == sklearn.__version__


def test_metadata_records_maturity_cutoffs_and_thresholds(metadata):
    assert metadata["maturity_cutoffs"] == dict(settings.maturity_cutoffs)
    assert metadata["decision_thresholds"] == {
        "approve_below": settings.decision_approve_below,
        "reject_above": settings.decision_reject_above,
    }
    for metric in ("test_auc", "test_ks", "test_gini", "brier"):
        assert 0 < metadata[metric] < 1, metric


def test_feature_defaults_cover_every_feature_with_finite_values(metadata, defaults):
    missing = [f for f in metadata["feature_names"] if f not in defaults]
    assert not missing, f"features without a default: {missing}"
    # Written from the same training matrix as the model, so any extra key means
    # the file belongs to a different champion.
    extra = sorted(set(defaults) - set(metadata["feature_names"]))
    assert not extra, f"defaults for columns the model does not use: {extra}"
    not_finite = [f for f in metadata["feature_names"] if not math.isfinite(defaults[f])]
    assert not not_finite, f"non-finite defaults: {not_finite}"


def test_category_vocab_covers_every_categorical_feature(metadata, vocab, defaults):
    features = metadata["feature_names"]
    assert set(vocab) <= set(features), f"vocab for non-features: {set(vocab) - set(features)}"

    # Every model column the application path produces as text must be encodable.
    engineered = build_features(
        pd.DataFrame([RUNBOOK_APPLICATION | {"issue_d": "Jan-2016"}]),
        loan_size_edges=[5000.0, 10000.0, 20000.0],
    )
    textual = [
        column
        for column in features
        if column in engineered.columns
        and not pd.api.types.is_numeric_dtype(engineered[column])
        and pd.to_numeric(engineered[column], errors="coerce").isna().all()
    ]
    assert textual, "expected categorical model columns from the application"
    uncovered = [column for column in textual if column not in vocab]
    assert not uncovered, f"categorical features without a vocabulary: {uncovered}"

    for column, classes in vocab.items():
        assert UNKNOWN_CATEGORY in classes, column
        assert classes == sorted(classes), column
        assert len(classes) == len(set(classes)), column
        # A categorical default is a training-median code, so it must be a valid slot.
        assert 0 <= defaults[column] <= len(classes) - 1, column


def test_loan_size_bins_are_three_ascending_numbers(loan_size_edges):
    assert len(loan_size_edges) == 3
    assert all(math.isfinite(edge) for edge in loan_size_edges)
    assert loan_size_edges == sorted(loan_size_edges)
    assert len(set(loan_size_edges)) == 3


def test_runbook_application_scores_end_to_end(champion, vocab, defaults, loan_size_edges):
    application = LoanApplication(**RUNBOOK_APPLICATION)

    row = build_feature_row(
        application, list(champion.feature_names_in_), vocab, defaults, loan_size_edges
    )
    probability_default = float(champion.predict_proba(row)[0, 1])

    assert row.notna().all().all()
    assert 0 < probability_default < 1

    # The serving path and the batch path give the same band and decision.
    band = assign_risk_band(probability_default)
    decision = assign_decision(probability_default)
    batch = pd.Series([probability_default])
    assert band == batch_assign_risk_band(batch).iloc[0]
    assert decision == batch_assign_decision(batch).iloc[0]


def test_dashboard_scores_the_default_form_with_committed_artifacts():
    # Streamlit caches live for the whole process; drop anything another test
    # loaded so the app reads the committed files.
    st.cache_resource.clear()
    st.cache_data.clear()

    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    assert not at.exception
    assert not at.error

    at.button[0].click().run()

    assert not at.exception
    assert not at.error
    metric_labels = [metric.label for metric in at.metric]
    for label in ("Probability of default", "Risk band", "Decision"):
        assert label in metric_labels
