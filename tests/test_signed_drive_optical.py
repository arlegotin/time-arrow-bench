import numpy as np
import pytest

from scripts import run_signed_drive_optical as study


def power(cycles):
    ramp = np.arange(120, dtype=float) / 119
    return np.tile(np.r_[np.zeros(2000), ramp, np.ones(2000), ramp[::-1]], cycles)


def test_pd_alignment_directions_first_tie_and_no_invalid_bridging():
    pd = power(3)
    # The second descending ramp jumps, so its bad duration must break the pair.
    pd[2 * 4240 - 120:2 * 4240] = 0
    smooth, norm, transitions, pairs, audit = study.align(pd, 0.1)
    assert np.isnan(smooth[:5]).all() and np.isnan(norm[-5:]).all()
    assert len(pairs) == 2
    assert all(up.up and not down.up for up, down in pairs)
    for up, down in pairs:
        assert np.all(np.diff(up.indices) > 0)
        assert np.all(np.diff(down.indices) < 0)
    assert audit["transition_exclusions"]["duration"] == 1
    assert pairs[0][1].stop < 4240 < 8480 < pairs[1][0].start
    # Earliest chronological hit wins even for a descending leg.
    np.testing.assert_array_equal(study.level_indices(np.array([1., .5, .5, 0.]), 0, 3, [.5]), [1])


def test_ranking_ties_and_direction():
    result = study.rank(np.array([2., 1.]), np.array([1., 1.]))
    assert result["auc"] == .75 and result["adjacent_accuracy"] == .75
    assert result["all_comparisons"] == 4 and result["all_ties"] == 2
    assert study.rank([0.], [1.])["auc"] == 0.
    assert study.rank([1.], [0.])["auc"] == 1.


def test_calibration_stops_at_last_training_leg_no_qpd_leakage():
    pd = power(103)
    qpd = 2. + pd
    smooth, norm, _, pairs, _ = study.align(pd, 0.1)
    cal = study.calibrate(qpd, pd, norm, pairs)
    assert cal["training_pairs"] == 100
    assert cal["last_training_sample"] == pairs[99][1].stop
    assert cal["last_training_sample"] < pairs[100][0].start
    contaminated = qpd.copy()
    contaminated[cal["last_training_sample"] + 1:] += 1e6
    assert cal == study.calibrate(contaminated, pd, norm, pairs)
    assert cal["qpd_low_v"] == pytest.approx(2, abs=.001)
    assert cal["qpd_high_v"] == pytest.approx(3, abs=.001)
    with pytest.raises(ValueError, match="100"):
        study.calibrate(qpd, pd, norm, pairs[:100])


def test_reverse_expansion_keeps_common_power_order_and_fixed_plateau():
    pd = power(102)
    smooth, norm, _, pairs, _ = study.align(pd, 0.1)
    qpd = np.zeros_like(pd)
    cal = study.calibrate(qpd, pd, norm, pairs)
    up, down = pairs[100]
    qpd[up.indices] = np.linspace(3., 2., 32)
    qpd[down.indices] = np.linspace(1., .5, 32)
    row = study.score_pair(qpd, smooth, norm, up, down, cal, 1)
    assert row["primary_up"] > row["primary_down"] > 0
    assert row["response_chronological_up_credit"] == row["response_chronological_down_credit"] == 1
    assert row["drive_chronological_up_credit"] == row["drive_chronological_down_credit"] == 1
    assert row["plateau_credit"] == .5
    norm[down.start-400] = .94
    assert study.score_pair(qpd, smooth, norm, up, down, cal, 1)["plateau_credit"] is None
