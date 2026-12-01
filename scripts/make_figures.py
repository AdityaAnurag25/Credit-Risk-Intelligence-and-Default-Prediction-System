"""Regenerate the README figures in docs/figures/ from the committed champion.

Rebuilds the model matrices the champion was trained on (same maturity cutoffs and
time-based split), then draws the figures `run_training` draws, but for the
committed `models/champion.joblib` rather than a fresh fit:

- `calibration_xgboost.png`: raw vs isotonic reliability curves on the test vintages.
- `shap_summary.png` / `shap_bar.png`: SHAP for the champion's base XGBoost model on
  a sample of training rows drawn with the training seed.
"""

import argparse
import json
import logging
from pathlib import Path

import joblib

from credit_risk.config import settings
from credit_risk.data import load_training_frame
from credit_risk.models import build_model_matrices, plot_calibration_curve, save_shap_plots
from credit_risk.models.train import SHAP_SAMPLE_SIZE

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = settings.project_root / "docs" / "figures"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw the README figures for the champion.")
    parser.add_argument(
        "--data-path",
        type=str,
        default=str(settings.raw_data_path),
        help="Path to raw loan.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory the PNGs are written to.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=SHAP_SAMPLE_SIZE,
        help="Training rows sampled for SHAP (at most 1000, as in training).",
    )
    return parser.parse_args(argv)


def run(data_path: str, output_dir: Path, sample_size: int = SHAP_SAMPLE_SIZE) -> list[Path]:
    """Draw the calibration and SHAP figures for the committed champion.

    Args:
        data_path: Path to the raw loan.csv.
        output_dir: Directory the PNGs are written to.
        sample_size: Training rows sampled for SHAP, capped at `SHAP_SAMPLE_SIZE`.

    Returns:
        The paths of the written figures.
    """
    champion = joblib.load(settings.models_dir / "champion.joblib")
    metadata = json.loads((settings.models_dir / "champion_metadata.json").read_text())
    # CalibratedClassifierCV -> FrozenEstimator -> XGBClassifier
    base_model = champion.estimator.estimator

    cutoffs = metadata.get("maturity_cutoffs")
    logger.info("Rebuilding model matrices from %s (maturity cutoffs: %s)", data_path, cutoffs)
    matrices = build_model_matrices(load_training_frame(data_path, cutoffs=cutoffs))
    if list(matrices.X_test.columns) != metadata["feature_names"]:
        raise RuntimeError("rebuilt matrix columns differ from the champion's feature names")

    y_test = matrices.y_test
    calibration_path = plot_calibration_curve(
        y_test,
        {
            "uncalibrated": base_model.predict_proba(matrices.X_test)[:, 1],
            "isotonic": champion.predict_proba(matrices.X_test)[:, 1],
        },
        output_path=output_dir / "calibration_xgboost.png",
        title=f"Calibration curve: xgboost v{metadata['model_version']} (test vintages)",
    )
    logger.info("Saved %s", calibration_path)

    X_train = matrices.X_train
    X_sample = X_train.sample(
        n=min(sample_size, SHAP_SAMPLE_SIZE, len(X_train)), random_state=settings.random_seed
    )
    summary_path, bar_path = save_shap_plots(
        base_model, X_sample, output_dir, title=f"SHAP: xgboost v{metadata['model_version']}"
    )
    logger.info("Saved %s and %s", summary_path, bar_path)
    return [calibration_path, summary_path, bar_path]


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run(data_path=args.data_path, output_dir=args.output_dir, sample_size=args.sample_size)


if __name__ == "__main__":
    main()
