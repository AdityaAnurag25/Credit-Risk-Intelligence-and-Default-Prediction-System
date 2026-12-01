import contextlib
import json
import logging
import platform
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

from credit_risk.config import settings
from credit_risk.data import load_training_frame
from credit_risk.features import build_features, compute_loan_size_edges
from credit_risk.models.calibrate import fit_isotonic_calibration, plot_calibration_curve
from credit_risk.models.evaluate import evaluate
from credit_risk.models.explain import global_importance, save_shap_plots, top_feature_names
from credit_risk.models.preprocess import DROP_COLUMNS, ModelMatrixPreprocessor
from credit_risk.validation import TimeBasedSplit, per_vintage_auc, psi, time_based_split

logger = logging.getLogger(__name__)


def training_environment() -> dict[str, str]:
    """Versions of Python and the libraries a pickled champion depends on.

    Returns:
        `python`, `scikit-learn`, `xgboost`, `numpy` and `pandas` versions.
    """
    return {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }


TOP_N_FEATURES_FOR_PSI = 5
SHAP_SAMPLE_SIZE = 1000

# Raw categorical columns exposed on the API's LoanApplication schema (the
# application-time subset of the model's features — see credit_risk.api.schemas).
# The serving API can only encode them if the training vocabulary covers them, so
# run_training warns when any of them is missing from category_vocab.json.
API_CATEGORICAL_FIELDS: tuple[str, ...] = (
    "term",
    "grade",
    "sub_grade",
    "emp_length",
    "home_ownership",
    "verification_status",
    "purpose",
    "initial_list_status",
    "application_type",
)


def prepare_model_matrix(df: pd.DataFrame, target_column: str) -> tuple[pd.DataFrame, pd.Series]:
    """Encode an engineered frame into a numeric matrix, fitting on every row given.

    For exploratory notebooks only. Median fills and label encodings are fitted on
    all rows passed in, test rows included, so the result leaks test-set statistics
    and its encodings are not the ones the serving API uses. The training pipeline
    uses `ModelMatrixPreprocessor` (fitted on train rows only) via
    `build_model_matrices` instead.

    Args:
        df: Output of `build_features`.
        target_column: Name of the label column.

    Returns:
        `(X, y)`: the encoded feature matrix and the target.
    """
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns], errors="ignore")
    df = df.replace([np.inf, -np.inf], np.nan)

    # build_features() produces genuine pandas `category` dtype columns
    # (pd.cut/pd.qcut buckets). The original notebook pipeline flattened
    # these to plain strings implicitly, via a CSV round-trip between the
    # feature-engineering and training notebooks. This pipeline has no such
    # round-trip, so flatten explicitly to keep the rest of this function's
    # dtype handling identical to the notebook's.
    category_cols = df.select_dtypes(include="category").columns
    for col in category_cols:
        df[col] = df[col].astype(str)

    for col in df.columns:
        if col == target_column:
            continue
        with contextlib.suppress(ValueError, TypeError):
            df[col] = pd.to_numeric(df[col])

    for col in df.columns:
        if col == target_column:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna("unknown")

    feature_cols = [c for c in df.columns if c != target_column]
    cat_cols = df[feature_cols].select_dtypes(include=["object"]).columns
    for col in cat_cols:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))

    y = df[target_column]
    X = df.drop(columns=[target_column])
    return X, y


def _build_logistic() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )


def _build_random_forest() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=settings.random_seed,
        class_weight="balanced",
    )


def _build_xgboost(scale_pos_weight: float = 1.0) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=settings.random_seed,
        scale_pos_weight=scale_pos_weight,
    )


MODEL_BUILDERS = {
    "logistic": _build_logistic,
    "random_forest": _build_random_forest,
    "xgboost": _build_xgboost,
}


def compute_scale_pos_weight(y_train: pd.Series) -> float:
    """Compute XGBoost's `scale_pos_weight` as the negative-to-positive class ratio.

    Returns 1.0 (no reweighting) if there are no positive examples, since the
    ratio is undefined and XGBoost requires a finite value.
    """
    class_counts = y_train.value_counts()
    negative = class_counts.get(0, 0)
    positive = class_counts.get(1, 0)
    if positive == 0:
        return 1.0
    return negative / positive


def train(X_train: pd.DataFrame, y_train: pd.Series, model_name: str):
    if model_name not in MODEL_BUILDERS:
        raise ValueError(
            f"Unknown model_name {model_name!r}. Choose from: {sorted(MODEL_BUILDERS)}"
        )

    if model_name == "xgboost":
        model = _build_xgboost(scale_pos_weight=compute_scale_pos_weight(y_train))
    else:
        model = MODEL_BUILDERS[model_name]()

    model.fit(X_train, y_train)
    return model


def _model_config(model) -> dict[str, str]:
    """Flatten a fitted model's hyperparameters into an MLflow-loggable string dict."""
    estimator = model.named_steps["model"] if isinstance(model, Pipeline) else model
    return {f"model_param_{key}": str(value) for key, value in estimator.get_params().items()}


def export_champion_artifact(
    model,
    *,
    version: str,
    feature_names: list[str],
    test_auc: float,
    test_ks: float,
    test_gini: float,
    brier: float,
    maturity_cutoffs: dict[str, str] | None = None,
) -> Path:
    """Dump the calibrated champion model to models/champion.joblib with metadata.

    Lets the serving API and dashboard load the champion without an MLflow
    tracking backend available, e.g. on Streamlit Community Cloud.

    Args:
        model: The fitted, calibrated champion model.
        version: The MLflow registered model version.
        feature_names: Ordered list of feature columns the model expects.
        test_auc: ROC-AUC on the test vintage.
        test_ks: KS statistic on the test vintage.
        test_gini: Gini coefficient on the test vintage.
        brier: Brier score of the calibrated model on the test vintage.
        maturity_cutoffs: Per-term last issue month the model was trained on, if
            the maturity filter was applied. Recorded in the metadata when given.

    The metadata also records the active decision thresholds and risk band edges, and
    the library versions of the environment the model is pickled in.

    Returns:
        Path to the written `champion.joblib` file.
    """
    settings.models_dir.mkdir(parents=True, exist_ok=True)

    model_path = settings.models_dir / "champion.joblib"
    joblib.dump(model, model_path)

    metadata = {
        "model_version": version,
        "training_date": datetime.now(UTC).isoformat(),
        "feature_names": feature_names,
        "test_auc": test_auc,
        "test_ks": test_ks,
        "test_gini": test_gini,
        "brier": brier,
        "decision_thresholds": {
            "approve_below": settings.decision_approve_below,
            "reject_above": settings.decision_reject_above,
        },
        "risk_band_edges": list(settings.risk_band_edges),
        "environment": training_environment(),
    }
    if maturity_cutoffs is not None:
        metadata["maturity_cutoffs"] = dict(maturity_cutoffs)
    _write_json(settings.models_dir / "champion_metadata.json", metadata)

    logger.info("Exported champion model to %s", model_path)
    return model_path


def export_serving_encoders() -> None:
    """Copy the serving encoders into models/, alongside champion.joblib.

    `run_training` always (re)writes the category vocabulary, feature defaults and
    loan size bins to `settings.category_vocab_path`, `settings.feature_defaults_path`
    and `settings.loan_size_bins_path` (under the gitignored `outputs/models/`), which
    the local/Docker API reads via a volume mount. Streamlit Community Cloud has no
    volume mounts — just a `git clone` — so the dashboard needs its own committed copy
    of all three to encode form inputs exactly as the model saw them at training time.
    """
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(settings.category_vocab_path, settings.models_dir / "category_vocab.json")
    shutil.copy(settings.feature_defaults_path, settings.models_dir / "feature_defaults.json")
    shutil.copy(settings.loan_size_bins_path, settings.models_dir / "loan_size_bins.json")
    logger.info(
        "Copied category vocabulary, feature defaults and loan size bins into %s",
        settings.models_dir,
    )


@dataclass(frozen=True)
class ModelMatrices:
    """Train/val/test matrices plus the train-only state used to build them."""

    split: TimeBasedSplit
    loan_size_edges: list[float]
    preprocessor: ModelMatrixPreprocessor
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    test_dates: pd.Series
    n_rows: int


def build_model_matrices(
    df: pd.DataFrame, train_frac: float = 0.7, val_frac: float = 0.15
) -> ModelMatrices:
    """Split chronologically, then build features and encodings from train rows only.

    The split comes first, so the loan-size quartiles and every median fill and
    category vocabulary are learned from the training vintages alone, then applied
    unchanged to validation and test. The same fitted state is what the serving
    API receives through the exported JSON files.

    Args:
        df: Output of `load_training_frame` (`issue_d` still a raw string is fine).
        train_frac: Fraction of rows, by issue date, used for training.
        val_frac: Fraction of rows held out for validation.

    Returns:
        A `ModelMatrices` bundle.
    """
    split = time_based_split(
        df, date_column=settings.issue_date_column, train_frac=train_frac, val_frac=val_frac
    )
    loan_size_edges = compute_loan_size_edges(df.loc[split.train_index, "loan_amnt"])
    logger.info("Loan size edges from %d train rows: %s", len(split.train_index), loan_size_edges)

    featured = build_features(df, loan_size_edges=loan_size_edges)

    train_rows = featured.loc[split.train_index]
    preprocessor = ModelMatrixPreprocessor().fit(train_rows, settings.target_column)
    X_train, y_train = preprocessor.transform(train_rows)
    del train_rows
    X_val, y_val = preprocessor.transform(featured.loc[split.val_index])
    X_test, y_test = preprocessor.transform(featured.loc[split.test_index])
    if y_train is None or y_val is None or y_test is None:
        raise KeyError(f"target column {settings.target_column!r} missing from the frame")

    return ModelMatrices(
        split=split,
        loan_size_edges=loan_size_edges,
        preprocessor=preprocessor,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        test_dates=featured.loc[split.test_index, settings.issue_date_column],
        n_rows=len(featured),
    )


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def write_serving_encoders(
    preprocessor: ModelMatrixPreprocessor,
    X_train: pd.DataFrame,
    loan_size_edges: list[float],
) -> Mapping[str, Path]:
    """Write the train-only encodings the serving API needs under `outputs/models/`.

    - category_vocab.json: training vocabulary of every categorical column.
    - feature_defaults.json: per-column median of the encoded training matrix, used
      for model columns a loan application doesn't cover.
    - loan_size_bins.json: the three training-quartile loan-size cut points.

    Args:
        preprocessor: The preprocessor fitted on the training rows.
        X_train: The encoded training matrix.
        loan_size_edges: Output of `compute_loan_size_edges` on the training rows.

    Returns:
        The written paths, keyed by file name.
    """
    # A field dropped because it was constant in train (e.g. application_type, when
    # every training loan is an individual application) needs no vocabulary: the
    # model never sees it.
    dropped = set(preprocessor.dropped_constant_) | set(preprocessor.dropped_all_missing_)
    missing_api_fields = [
        f for f in API_CATEGORICAL_FIELDS if f not in preprocessor.classes_ and f not in dropped
    ]
    if missing_api_fields:
        logger.warning(
            "API categorical fields without a training vocabulary: %s", missing_api_fields
        )

    _write_json(settings.category_vocab_path, preprocessor.classes_)
    _write_json(settings.feature_defaults_path, X_train.median().to_dict())
    _write_json(settings.loan_size_bins_path, list(loan_size_edges))
    logger.info(
        "Saved category vocabulary, feature defaults and loan size bins to %s",
        settings.category_vocab_path.parent,
    )
    return {
        "category_vocab.json": settings.category_vocab_path,
        "feature_defaults.json": settings.feature_defaults_path,
        "loan_size_bins.json": settings.loan_size_bins_path,
    }


def run_training(
    model_name: str,
    data_path: str,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    apply_maturity_filter: bool = True,
) -> dict:
    """Run the full training pipeline for one model, tracked as one MLflow run.

    Loads and cleans the raw data, drops leakage columns and keeps only mature
    vintages (unless `apply_maturity_filter` is False), then splits chronologically
    by `issue_d` before anything is fitted: loan-size quartiles, median fills and
    category vocabularies are learned from the training vintages only (see
    `build_model_matrices`). Writes the serving encoders (category vocabulary,
    feature defaults, loan size bins), trains `model_name`, evaluates it on the test
    vintage, calibrates it on the validation vintage, and computes SHAP global
    importance. Logs params (model config, split boundaries, feature count, loan size
    edges), metrics (AUC, KS, Gini, Brier, PSI), and artifacts (serving encoders,
    fitted preprocessor, calibration curve, SHAP plots, feature importance CSV) to
    MLflow. If `model_name` is "xgboost", the calibrated model is also registered in
    the MLflow model registry as `settings.mlflow_registered_model_name` under the
    "champion" alias.

    Args:
        model_name: One of "logistic", "random_forest", "xgboost".
        data_path: Path to the raw loan.csv.
        train_frac: Fraction of vintages used for training.
        val_frac: Fraction of vintages held out for validation (calibration).
        apply_maturity_filter: Keep only vintages on or before
            `settings.maturity_cutoffs` for their term, so labels are mature.

    Returns:
        The metrics dict (same shape as `evaluate()`, plus `per_vintage_auc`,
        `brier_score_raw`, `brier_score_calibrated`, `score_psi`, and `feature_psi`).
    """
    maturity_cutoffs = dict(settings.maturity_cutoffs) if apply_maturity_filter else None
    logger.info(
        "Loading training frame from %s (maturity cutoffs: %s)", data_path, maturity_cutoffs
    )
    df = load_training_frame(data_path, cutoffs=maturity_cutoffs)

    logger.info("Building model matrices from %d rows", len(df))
    matrices = build_model_matrices(df, train_frac=train_frac, val_frac=val_frac)
    del df
    split = matrices.split
    X_train, y_train = matrices.X_train, matrices.y_train
    X_val, y_val = matrices.X_val, matrices.y_val
    X_test, y_test = matrices.X_test, matrices.y_test
    preprocessor = matrices.preprocessor
    logger.info(
        "Vintage boundaries — train: %s to %s | val: %s to %s | test: %s to %s",
        split.train_start.date(),
        split.train_end.date(),
        split.val_start.date(),
        split.val_end.date(),
        split.test_start.date(),
        split.test_end.date(),
    )

    encoder_paths = write_serving_encoders(preprocessor, X_train, matrices.loan_size_edges)

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    with mlflow.start_run(run_name=f"{model_name}_{timestamp}"):
        logger.info("Training %s on %d rows", model_name, len(X_train))
        model = train(X_train, y_train, model_name)

        mlflow.log_params(
            {
                "model_name": model_name,
                "n_features": X_train.shape[1],
                "n_train": len(X_train),
                "n_val": len(X_val),
                "n_test": len(X_test),
                "train_frac": train_frac,
                "val_frac": val_frac,
                "train_start": str(split.train_start.date()),
                "train_end": str(split.train_end.date()),
                "val_start": str(split.val_start.date()),
                "val_end": str(split.val_end.date()),
                "test_start": str(split.test_start.date()),
                "test_end": str(split.test_end.date()),
                "n_rows": matrices.n_rows,
                "n_dropped_all_missing": len(preprocessor.dropped_all_missing_),
                "n_dropped_constant": len(preprocessor.dropped_constant_),
                **{
                    f"loan_size_edge_{position}": edge
                    for position, edge in enumerate(matrices.loan_size_edges, start=1)
                },
                "maturity_filter_applied": apply_maturity_filter,
                **{
                    f"maturity_cutoff_{term.replace(' ', '_')}": month
                    for term, month in (maturity_cutoffs or {}).items()
                },
                **_model_config(model),
            }
        )
        for path in encoder_paths.values():
            mlflow.log_artifact(str(path))
        mlflow.log_dict(preprocessor.to_dict(), "preprocessor.json")
        mlflow.log_dict(
            {
                "dropped_all_missing": preprocessor.dropped_all_missing_,
                "dropped_constant": preprocessor.dropped_constant_,
                "loan_size_edges": matrices.loan_size_edges,
            },
            "preprocessing_summary.json",
        )

        logger.info("Evaluating on %d holdout rows", len(X_test))
        metrics = evaluate(model, X_test, y_test)
        logger.info("Metrics: %s", metrics)

        test_dates = matrices.test_dates
        y_prob = model.predict_proba(X_test)[:, 1]
        vintage_auc = per_vintage_auc(test_dates, y_test, y_prob)
        logger.info("Per-vintage AUC (test set):\n%s", vintage_auc.to_string())
        metrics["per_vintage_auc"] = vintage_auc.to_dict()

        logger.info("Calibrating on %d validation rows", len(X_val))
        calibrated_model = fit_isotonic_calibration(model, X_val, y_val)
        y_prob_calibrated = calibrated_model.predict_proba(X_test)[:, 1]

        brier_raw = brier_score_loss(y_test, y_prob)
        brier_calibrated = brier_score_loss(y_test, y_prob_calibrated)
        logger.info(
            "Brier score — raw: %.4f | isotonic-calibrated: %.4f", brier_raw, brier_calibrated
        )
        metrics["brier_score_raw"] = brier_raw
        metrics["brier_score_calibrated"] = brier_calibrated

        train_prob = model.predict_proba(X_train)[:, 1]
        score_psi = psi(train_prob, y_prob)
        logger.info("Score PSI (train vs test): %.4f", score_psi)
        metrics["score_psi"] = score_psi

        top_features = top_feature_names(model, list(X_train.columns), TOP_N_FEATURES_FOR_PSI)
        feature_psi = {
            feature: psi(
                X_train[feature].to_numpy(dtype=float), X_test[feature].to_numpy(dtype=float)
            )
            for feature in top_features
        }
        logger.info(
            "Feature PSI (train vs test, top %d features): %s", len(top_features), feature_psi
        )
        metrics["feature_psi"] = feature_psi

        mlflow.log_metrics(
            {
                "roc_auc": metrics["roc_auc"],
                "ks_statistic": metrics["ks_statistic"],
                "gini_coefficient": metrics["gini_coefficient"],
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "brier_score_raw": brier_raw,
                "brier_score_calibrated": brier_calibrated,
                "score_psi": score_psi,
                **{f"feature_psi_{feature}": value for feature, value in feature_psi.items()},
            }
        )

        figures_dir = settings.outputs_dir / "figures"
        calibration_path = plot_calibration_curve(
            y_test,
            {"uncalibrated": y_prob, "isotonic": y_prob_calibrated},
            output_path=figures_dir / f"calibration_{model_name}.png",
            title=f"Calibration curve: {model_name} (test vintages)",
        )
        logger.info("Saved calibration curve to %s", calibration_path)
        mlflow.log_artifact(str(calibration_path))

        X_shap_sample = X_train.sample(
            n=min(SHAP_SAMPLE_SIZE, len(X_train)), random_state=settings.random_seed
        )
        importance = global_importance(model, X_shap_sample)
        importance_path = (
            settings.outputs_dir / "predictions" / f"feature_importance_{model_name}.csv"
        )
        importance_path.parent.mkdir(parents=True, exist_ok=True)
        importance.to_csv(importance_path, index=False)
        logger.info("Saved feature importance to %s", importance_path)
        mlflow.log_artifact(str(importance_path))

        summary_path, bar_path = save_shap_plots(
            model, X_shap_sample, figures_dir, title=f"SHAP: {model_name}"
        )
        logger.info("Saved SHAP plots to %s and %s", summary_path, bar_path)
        mlflow.log_artifact(str(summary_path))
        mlflow.log_artifact(str(bar_path))

        models_dir = settings.outputs_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        model_path = models_dir / f"{model_name}_{timestamp}.pkl"
        joblib.dump(model, model_path)
        logger.info("Saved model to %s", model_path)

        model_info = mlflow.sklearn.log_model(
            calibrated_model, name="model", serialization_format="pickle"
        )

        if model_name == "xgboost":
            registered = mlflow.register_model(
                model_info.model_uri, settings.mlflow_registered_model_name
            )
            client = mlflow.MlflowClient()
            client.set_registered_model_alias(
                settings.mlflow_registered_model_name, "champion", registered.version
            )
            logger.info(
                "Registered %s v%s as 'champion'",
                settings.mlflow_registered_model_name,
                registered.version,
            )

            export_champion_artifact(
                calibrated_model,
                version=str(registered.version),
                feature_names=list(X_train.columns),
                test_auc=metrics["roc_auc"],
                test_ks=metrics["ks_statistic"],
                test_gini=metrics["gini_coefficient"],
                brier=brier_calibrated,
                maturity_cutoffs=maturity_cutoffs,
            )
            export_serving_encoders()

    return metrics
