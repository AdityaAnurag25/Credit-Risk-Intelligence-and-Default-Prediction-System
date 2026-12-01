from credit_risk import config


def test_config_imports():
    assert config is not None


def test_maturity_cutoffs_default_and_validation():
    import pytest
    from pydantic import ValidationError

    assert config.Settings().maturity_cutoffs == {"36 months": "2016-01", "60 months": "2014-01"}
    with pytest.raises(ValidationError):
        config.Settings(maturity_cutoffs={"36 months": "Jan-2016"})


def test_maturity_cutoffs_overridable_from_env(monkeypatch):
    monkeypatch.setenv("CREDIT_RISK_MATURITY_CUTOFFS", '{"36 months": "2017-03"}')

    assert config.Settings().maturity_cutoffs == {"36 months": "2017-03"}
