from datetime import datetime
from pathlib import Path

from pydantic import field_validator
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
    dashboard_export_dir: Path = project_root / "dashboard" / "data_exports"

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

    mlflow_tracking_uri: str = f"sqlite:///{project_root / 'mlflow.db'}"
    mlflow_experiment_name: str = "credit_risk_pd"
    mlflow_registered_model_name: str = "credit_risk_pd_model"

    category_vocab_path: Path = project_root / "outputs" / "models" / "category_vocab.json"
    feature_defaults_path: Path = project_root / "outputs" / "models" / "feature_defaults.json"
    loan_size_bins_path: Path = project_root / "outputs" / "models" / "loan_size_bins.json"

    decision_approve_below: float = 0.20
    decision_reject_above: float = 0.50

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


settings = Settings()
