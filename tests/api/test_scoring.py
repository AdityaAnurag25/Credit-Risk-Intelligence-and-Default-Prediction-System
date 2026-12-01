from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from credit_risk.api.main import app
from credit_risk.config import settings
from credit_risk.models.train import run_training

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic_lending.csv"

VALID_APPLICATION = {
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
def client(tmp_path_factory):
    """Serve a tiny champion trained into an isolated models/outputs/MLflow store.

    The app loads the serving encoders (vocabulary, defaults, loan size bins) that
    this same run_training call writes, so the test never depends on a local
    training run having produced compatible artifacts.
    """
    root = tmp_path_factory.mktemp("api_champion")
    outputs_models = root / "outputs" / "models"
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(settings, "models_dir", root / "models")
        monkeypatch.setattr(settings, "outputs_dir", root / "outputs")
        monkeypatch.setattr(settings, "category_vocab_path", outputs_models / "category_vocab.json")
        monkeypatch.setattr(
            settings, "feature_defaults_path", outputs_models / "feature_defaults.json"
        )
        monkeypatch.setattr(settings, "loan_size_bins_path", outputs_models / "loan_size_bins.json")
        monkeypatch.setattr(settings, "mlflow_tracking_uri", f"sqlite:///{root / 'mlflow.db'}")
        monkeypatch.setattr(settings, "mlflow_experiment_name", "test_api_experiment")
        monkeypatch.setattr(settings, "mlflow_registered_model_name", "test_api_model")
        run_training("xgboost", str(FIXTURE_PATH), apply_maturity_filter=False)

        with TestClient(app) as test_client:
            yield test_client


def test_health_returns_ok_and_model_version(client):
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_version"]


def test_score_returns_a_well_formed_response(client):
    response = client.post("/score", json=VALID_APPLICATION)

    assert response.status_code == 200
    body = response.json()

    assert 0.0 <= body["pd"] <= 1.0
    assert body["risk_band"] in {"Very Low", "Low", "Medium", "High", "Very High"}
    assert body["decision"] in {"Approve", "Manual Review", "Reject"}
    assert len(body["top_reasons"]) == 5
    for reason in body["top_reasons"]:
        assert reason["direction"] in {"increases_risk", "decreases_risk"}
        assert reason["magnitude"] >= 0


def test_score_reports_submitted_values_in_top_reasons_where_covered(client):
    response = client.post("/score", json=VALID_APPLICATION)

    body = response.json()
    reasons_by_feature = {r["feature"]: r["value"] for r in body["top_reasons"]}
    for feature, value in reasons_by_feature.items():
        if feature in VALID_APPLICATION:
            assert value == VALID_APPLICATION[feature]


def test_score_accepts_missing_emp_length_and_zero_ratios(client):
    application = {**VALID_APPLICATION, "emp_length": None, "dti": 0.0, "revol_util": 0.0}

    response = client.post("/score", json=application)

    assert response.status_code == 200
    assert 0.0 <= response.json()["pd"] <= 1.0


def test_score_rejects_malformed_request_with_422(client):
    response = client.post("/score", json={"loan_amnt": -5})

    assert response.status_code == 422


def test_score_rejects_invalid_grade_with_422(client):
    malformed = {**VALID_APPLICATION, "grade": "Z"}

    response = client.post("/score", json=malformed)

    assert response.status_code == 422


def test_score_rejects_missing_required_field_with_422(client):
    malformed = dict(VALID_APPLICATION)
    del malformed["dti"]

    response = client.post("/score", json=malformed)

    assert response.status_code == 422


def test_score_rejects_joint_application_with_422(client):
    joint = {**VALID_APPLICATION, "application_type": "Joint App"}

    response = client.post("/score", json=joint)

    assert response.status_code == 422
    assert any(error["loc"][-1] == "application_type" for error in response.json()["detail"])


def test_score_accepts_dti_above_the_top_bucket(client):
    response = client.post("/score", json={**VALID_APPLICATION, "dti": 150.0})

    assert response.status_code == 200
    assert 0.0 <= response.json()["pd"] <= 1.0
