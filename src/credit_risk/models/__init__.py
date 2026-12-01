from credit_risk.models.calibrate import fit_isotonic_calibration, plot_calibration_curve
from credit_risk.models.decision import (
    approve_threshold_for_rate,
    assign_bands,
    assign_decision,
    assign_risk_band,
    band_summary,
    build_scorecard,
    decision_summary,
    max_f1_threshold,
    policy_options_table,
    quantile_band_edges,
    reject_threshold_for_default_rate,
    sweep_thresholds,
)
from credit_risk.models.evaluate import evaluate
from credit_risk.models.explain import (
    global_importance,
    local_explanation,
    save_shap_plots,
    top_feature_names,
)
from credit_risk.models.load import load_champion
from credit_risk.models.preprocess import ModelMatrixPreprocessor
from credit_risk.models.train import (
    ModelMatrices,
    build_model_matrices,
    compute_scale_pos_weight,
    prepare_model_matrix,
    run_training,
    train,
)

__all__ = [
    "ModelMatrices",
    "ModelMatrixPreprocessor",
    "approve_threshold_for_rate",
    "assign_bands",
    "assign_decision",
    "assign_risk_band",
    "band_summary",
    "build_model_matrices",
    "build_scorecard",
    "compute_scale_pos_weight",
    "decision_summary",
    "evaluate",
    "fit_isotonic_calibration",
    "global_importance",
    "load_champion",
    "local_explanation",
    "max_f1_threshold",
    "plot_calibration_curve",
    "policy_options_table",
    "prepare_model_matrix",
    "quantile_band_edges",
    "reject_threshold_for_default_rate",
    "run_training",
    "save_shap_plots",
    "sweep_thresholds",
    "top_feature_names",
    "train",
]
