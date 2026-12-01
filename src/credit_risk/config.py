from datetime import datetime
from pathlib import Path

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CREDIT_RISK_",
        env_file=".env",
        extra="ignore",
    )

    project_root: Path = Path(__file__).resolve().parents[2]

    raw_data_path: Path = project_root / "data" / "raw" / "loan.csv"
    processed_data_dir: Path = project_root / "data" / "processed"
    models_dir: Path = project_root / "models"
    outputs_dir: Path = project_root / "outputs"

    random_seed: int = 42

    target_column: str = "target_default"
    issue_date_column: str = "issue_d"

    # Last issue month (inclusive, "YYYY-MM") whose loans are kept for training, per
    # term. From the label-maturity analysis: once a vintage is too recent, most of its
    # loans are still unresolved, so the resolved subset over-represents early defaults
    # and early prepayments. The resolved share falls below 90% for 36-month loans after
    # 2016-02 and for 60-month loans after 2014-02. Override with a JSON object, e.g.
    # CREDIT_RISK_MATURITY_CUTOFFS='{"36 months": "2016-01", "60 months": "2014-01"}'.
    maturity_cutoffs: dict[str, str] = {"36 months": "2016-01", "60 months": "2014-01"}

    # SQLAlchemy URL of the PostgreSQL warehouse that `make load-db` fills. The default
    # matches the `postgres` service in docker-compose.yml; override it with
    # CREDIT_RISK_DATABASE_URL (see .env.example).
    database_url: str = "postgresql+psycopg2://credit_risk:credit_risk@localhost:5432/credit_risk"

    mlflow_tracking_uri: str = f"sqlite:///{project_root / 'mlflow.db'}"
    mlflow_experiment_name: str = "credit_risk_pd"
    mlflow_registered_model_name: str = "credit_risk_pd_model"

    category_vocab_path: Path = project_root / "outputs" / "models" / "category_vocab.json"
    feature_defaults_path: Path = project_root / "outputs" / "models" / "feature_defaults.json"
    loan_size_bins_path: Path = project_root / "outputs" / "models" / "loan_size_bins.json"

    # Lending decision cut-offs on the calibrated PD: approve below the first, reject at
    # or above the second, manual review in between. Chosen on the validation split in
    # notebook 06; the reject segment's realised default rate is about 40%.
    decision_approve_below: float = 0.20
    decision_reject_above: float = 0.35

    # Interior edges of the five risk bands (labels in credit_risk.policy), left-closed:
    # [0, 0.07) Very Low, [0.07, 0.10) Low, [0.10, 0.15) Medium, [0.15, 0.22) High,
    # [0.22, 1] Very High. Rounded validation PD quintiles, notebook 06.
    risk_band_edges: tuple[float, ...] = (0.07, 0.10, 0.15, 0.22)

    reference_data_path: Path = project_root / "outputs" / "reference_data.parquet"
    current_data_path: Path = project_root / "outputs" / "current_data.parquet"
    drift_report_path: Path = project_root / "outputs" / "monitoring" / "drift_report.html"

    @field_validator("maturity_cutoffs")
    @classmethod
    def _validate_maturity_cutoffs(cls, value: dict[str, str]) -> dict[str, str]:
        for term, month in value.items():
            try:
                datetime.strptime(month, "%Y-%m")
            except ValueError as exc:
                raise ValueError(
                    f"maturity cutoff for {term!r} must be a 'YYYY-MM' month, got {month!r}"
                ) from exc
        return value

    @field_validator("risk_band_edges")
    @classmethod
    def _validate_risk_band_edges(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        if len(value) != 4:
            raise ValueError(f"risk_band_edges needs 4 edges for 5 bands, got {len(value)}")
        if not all(0 < edge < 1 for edge in value):
            raise ValueError(f"risk_band_edges must lie strictly between 0 and 1, got {value}")
        if any(b <= a for a, b in zip(value, value[1:], strict=False)):
            raise ValueError(f"risk_band_edges must be strictly increasing, got {value}")
        return value

    @model_validator(mode="after")
    def _validate_decision_thresholds(self) -> "Settings":
        if not 0 <= self.decision_approve_below <= self.decision_reject_above <= 1:
            raise ValueError(
                "decision thresholds must satisfy 0 <= approve_below <= reject_above <= 1, got "
                f"{self.decision_approve_below} and {self.decision_reject_above}"
            )
        return self


settings = Settings()
