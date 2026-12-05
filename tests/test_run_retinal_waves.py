import numpy as np
import pytest

from scripts import run_retinal_waves as study


def test_sign_is_set_by_equal_dates_not_by_number_of_minutes_or_files():
    # Three positive files share a date, while two other dates favor negative.
    files = [("a", {"overlap": np.ones(14)})] * 3
    files += [(g, {"overlap": -np.ones(14)}) for g in ("b", "c")]
    assert study.choose_sign(files, "overlap") == -1
    assert study.choose_sign(files[:1] + files[-1:], "overlap") == 1


def test_half_credit_and_nonfinite_rejection():
    assert study.credits([-3, -1e-10, 0, 1e-10, 2]).tolist() == [0, .5, .5, .5, 1]
    with pytest.raises(ValueError):
        study.credits([float("nan")])


def test_control_rank_counts_ties_and_uses_draws_across_all_recordings():
    # Columns are recordings. The first draw matches the observed average.
    out = study.control_summary(.75, np.array([[.5, 1.], [0., 1.], [.5, .5]]))
    assert out["upper_rank_including_observed"] == .5
    assert out["mean_accuracy"] == pytest.approx(7 / 12)


def test_endpoint_diagnostic_keeps_only_equal_counts_and_includes_ties():
    rows = [{"first_count": 0, "last_count": 0, "count2": 1},
            {"first_count": 1, "last_count": 1, "count2": 0},
            {"first_count": 0, "last_count": 1, "count2": -1}]
    assert study.equal_endpoint_counts(rows) == {"windows": 2, "count2_accuracy": .75}
    assert study.equal_endpoint_counts(rows[2:]) == {"windows": 0, "count2_accuracy": None}
