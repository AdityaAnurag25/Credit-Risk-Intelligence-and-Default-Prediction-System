from pathlib import Path

import pandas as pd
import pytest

from credit_risk.data import audit_csv_in_chunks, generate_audit_table

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic_lending.csv"


def _whole_file_audit(path: Path) -> pd.DataFrame:
    expected = generate_audit_table(pd.read_csv(path, low_memory=False))
    expected["dtype"] = expected["dtype"].astype(str)
    return expected


@pytest.mark.parametrize("chunksize", [7, 64, 10_000])
def test_matches_a_whole_file_audit_on_the_fixture(chunksize):
    result = audit_csv_in_chunks(FIXTURE, chunksize=chunksize)

    pd.testing.assert_frame_equal(result, _whole_file_audit(FIXTURE), check_dtype=False)


def test_counts_are_exact_when_dtypes_differ_between_chunks(tmp_path):
    # `mixed` is empty in the first chunk (float64) and text in the second (object);
    # `late_number` is empty in the first chunk and numeric later; `big` holds integers
    # too large to survive a round trip through float64.
    path = tmp_path / "loans.csv"
    pd.DataFrame(
        {
            "mixed": [None, None, None, "a", "b", "a", "1"],
            "late_number": [None, None, None, 1.5, 2.5, 1.5, None],
            "big": [2**60, 2**60 + 1, 2**60 + 2, 2**60, 5, 5, 6],
            "text": [" x", "y", None, "y", "z", "z", "x"],
        }
    ).to_csv(path, index=False)

    result = audit_csv_in_chunks(path, chunksize=3).set_index("column")

    pd.testing.assert_frame_equal(
        result, _whole_file_audit(path).set_index("column"), check_dtype=False
    )
    assert result.loc["mixed", "unique_values"] == 3
    assert result.loc["mixed", "missing_count"] == 3
    assert result.loc["late_number", "unique_values"] == 2
    # Through float64, 2**60, 2**60 + 1 and 2**60 + 2 would collapse into one value.
    assert result.loc["big", "unique_values"] == 5


def test_reports_header_order_and_percentages(tmp_path):
    path = tmp_path / "loans.csv"
    pd.DataFrame({"b": [1, None, 3, None], "a": ["x", "x", None, "y"]}).to_csv(path, index=False)

    result = audit_csv_in_chunks(path, chunksize=2)

    assert result["column"].tolist() == ["b", "a"]
    assert result["missing_percent"].tolist() == [50.0, 25.0]
