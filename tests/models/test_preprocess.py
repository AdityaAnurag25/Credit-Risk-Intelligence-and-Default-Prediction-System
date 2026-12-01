import json

import numpy as np
import pandas as pd
import pytest

from credit_risk.models.preprocess import (
    UNKNOWN_CATEGORY,
    ModelMatrixPreprocessor,
    encode_categories,
)

TARGET = "target_default"


@pytest.fixture
def train_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "loan_amnt": [1000.0, 2000.0, np.nan, 4000.0, 5000.0],
            "dti": [1.0, np.inf, 3.0, -np.inf, 5.0],
            "emp_length": ["1 year", "nan", "2 years", np.nan, "1 year"],
            "grade": ["B", "A", "C", "A", "B"],
            "bucket": pd.Categorical(["low", "high", None, "low", "high"]),
            "all_missing_num": [np.nan] * 5,
            "all_missing_text": ["nan"] * 5,
            "numeric_text": ["1", "2", "3", "4", "nan"],
            "id": [1, 2, 3, 4, 5],
            TARGET: [0, 1, 0, 0, 1],
        }
    )


@pytest.fixture
def fitted(train_df) -> ModelMatrixPreprocessor:
    return ModelMatrixPreprocessor().fit(train_df, TARGET)


def test_fit_learns_numeric_medians_from_train_rows(fitted):
    assert fitted.medians_["loan_amnt"] == 3000.0
    # +/-inf are treated as missing, so only 1, 3 and 5 count.
    assert fitted.medians_["dti"] == 3.0
    assert fitted.medians_["numeric_text"] == 2.5


def test_fit_learns_sorted_classes_with_unknown_for_missing(fitted):
    # "unknown" is always in the vocabulary, even though no grade was missing.
    assert fitted.classes_["grade"] == ["A", "B", "C", UNKNOWN_CATEGORY]
    assert fitted.classes_["emp_length"] == ["1 year", "2 years", UNKNOWN_CATEGORY]
    assert fitted.classes_["bucket"] == ["high", "low", UNKNOWN_CATEGORY]


def test_fit_splits_numeric_and_categorical_columns(fitted):
    assert set(fitted.numeric_cols_) == {"loan_amnt", "dti", "numeric_text"}
    assert set(fitted.categorical_cols_) == {"emp_length", "grade", "bucket"}


def test_fit_excludes_target_and_drop_columns(fitted):
    assert TARGET not in fitted.feature_names_
    assert "id" not in fitted.feature_names_


def test_all_missing_columns_are_dropped_and_reported(fitted, train_df):
    assert fitted.dropped_all_missing_ == ["all_missing_num", "all_missing_text"]

    X, _ = fitted.transform(train_df)

    assert "all_missing_num" not in X.columns
    assert "all_missing_text" not in X.columns
    assert not any(np.isnan(v) for v in fitted.medians_.values())


def test_nan_string_and_real_nan_both_encode_as_unknown(fitted, train_df):
    X, _ = fitted.transform(train_df)

    unknown_code = fitted.classes_["emp_length"].index(UNKNOWN_CATEGORY)
    assert X.loc[1, "emp_length"] == unknown_code
    assert X.loc[3, "emp_length"] == unknown_code


def test_transform_fills_numeric_missing_with_train_median(fitted, train_df):
    X, y = fitted.transform(train_df)

    assert X.loc[2, "loan_amnt"] == 3000.0
    assert X.loc[1, "dti"] == 3.0
    assert X.notna().all().all()
    assert list(y) == list(train_df[TARGET])


def test_transform_maps_unseen_categories_to_minus_one(fitted, train_df):
    other = train_df.copy()
    other["grade"] = ["G", "A", "B", "Z", "C"]

    X, _ = fitted.transform(other)

    assert list(X["grade"]) == [-1, 0, 1, -1, 2]


def test_missing_value_maps_to_unknown_even_if_train_never_missed(fitted, train_df):
    other = train_df.copy()
    other["grade"] = [np.nan, "nan", "A", "A", "A"]

    X, _ = fitted.transform(other)

    unknown_code = fitted.classes_["grade"].index(UNKNOWN_CATEGORY)
    assert list(X["grade"][:2]) == [unknown_code, unknown_code]


def test_every_categorical_vocabulary_contains_unknown_in_sorted_order(fitted):
    for column, classes in fitted.classes_.items():
        assert UNKNOWN_CATEGORY in classes, column
        assert classes == sorted(classes), column


def test_out_of_bin_bucket_value_encodes_as_unknown_not_minus_one(fitted, train_df):
    # A pd.cut bucket with a value outside every bin comes out as NaN.
    other = train_df.copy()
    other["bucket"] = pd.Categorical([None] * 5, categories=["low", "high"])

    X, _ = fitted.transform(other)

    assert (X["bucket"] == fitted.classes_["bucket"].index(UNKNOWN_CATEGORY)).all()


@pytest.fixture
def constant_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "varying": [1.0, 2.0, 3.0, 4.0],
            "const_num": [7.0, 7.0, 7.0, 7.0],
            "const_num_with_missing": [7.0, np.nan, np.inf, 7.0],
            "const_text": ["Individual"] * 4,
            "const_bucket": pd.Categorical(["low"] * 4),
            "text_with_missing": ["x", "nan", "x", np.nan],
            TARGET: [0, 1, 0, 1],
        }
    )


def test_constant_train_columns_are_dropped_and_reported(constant_df):
    fitted = ModelMatrixPreprocessor().fit(constant_df, TARGET)

    assert fitted.dropped_constant_ == [
        "const_num",
        "const_num_with_missing",
        "const_text",
        "const_bucket",
    ]
    assert fitted.dropped_all_missing_ == []
    # A single string plus missing values is two distinct values after missing
    # handling ("x" and "unknown"), so it carries information and is kept.
    assert fitted.feature_names_ == ["varying", "text_with_missing"]
    X, _ = fitted.transform(constant_df)
    assert list(X.columns) == ["varying", "text_with_missing"]


def test_constant_and_all_missing_drops_are_logged(constant_df, caplog):
    with caplog.at_level("INFO", logger="credit_risk.models.preprocess"):
        ModelMatrixPreprocessor().fit(constant_df, TARGET)

    assert "Dropped 4 columns constant in train" in caplog.text
    assert "Dropped 0 columns with no non-missing value in train" in caplog.text


def test_column_constant_in_train_is_dropped_even_if_it_varies_later(constant_df):
    fitted = ModelMatrixPreprocessor().fit(constant_df, TARGET)
    later = constant_df.assign(const_text=["Joint App"] * 4)

    X, _ = fitted.transform(later)

    assert "const_text" not in X.columns


def test_non_numeric_junk_in_numeric_column_becomes_median(fitted, train_df):
    other = train_df.copy()
    other["numeric_text"] = ["abc", "2", "3", "4", "5"]

    X, _ = fitted.transform(other)

    assert X.loc[0, "numeric_text"] == 2.5


def test_fit_ignores_rows_outside_the_training_frame(train_df):
    holdout = train_df.copy()
    holdout["loan_amnt"] = 1_000_000.0
    holdout["grade"] = "F"

    on_train = ModelMatrixPreprocessor().fit(train_df, TARGET)
    both = pd.concat([train_df, holdout], ignore_index=True)
    on_train_again = ModelMatrixPreprocessor().fit(both.iloc[: len(train_df)], TARGET)

    assert on_train.to_dict() == on_train_again.to_dict()
    encoded_holdout, _ = on_train.transform(holdout)
    assert (encoded_holdout["grade"] == -1).all()


def test_transform_without_target_returns_none(fitted, train_df):
    X, y = fitted.transform(train_df.drop(columns=[TARGET]))
    assert y is None
    assert list(X.columns) == fitted.feature_names_


def test_transform_before_fit_raises(train_df):
    with pytest.raises(RuntimeError):
        ModelMatrixPreprocessor().transform(train_df)


def test_transform_missing_feature_column_raises(fitted, train_df):
    with pytest.raises(KeyError, match="grade"):
        fitted.transform(train_df.drop(columns=["grade"]))


def test_round_trip_through_json_preserves_state_and_output(fitted, train_df):
    restored = ModelMatrixPreprocessor.from_dict(json.loads(json.dumps(fitted.to_dict())))

    assert restored.to_dict() == fitted.to_dict()
    pd.testing.assert_frame_equal(restored.transform(train_df)[0], fitted.transform(train_df)[0])


def test_round_trip_preserves_constant_drops(constant_df):
    fitted = ModelMatrixPreprocessor().fit(constant_df, TARGET)

    restored = ModelMatrixPreprocessor.from_dict(json.loads(json.dumps(fitted.to_dict())))

    assert restored.dropped_constant_ == fitted.dropped_constant_
    assert restored.to_dict() == fitted.to_dict()


def test_from_dict_accepts_state_without_constant_drops(fitted):
    state = fitted.to_dict()
    del state["dropped_constant"]

    restored = ModelMatrixPreprocessor.from_dict(state)

    assert restored.dropped_constant_ == []


def test_encode_categories_matches_transform(fitted, train_df):
    X, _ = fitted.transform(train_df)
    codes = encode_categories(train_df["emp_length"], fitted.classes_["emp_length"])
    assert list(codes) == list(X["emp_length"])
