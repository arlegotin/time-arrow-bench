import math
from collections import Counter

import numpy as np
import pytest

from scripts import retinal_wave_scores as retinal


def raster(rows):
    return np.array(rows, dtype=np.uint16)


def test_observed_overlap_and_residual_from_paired_counts():
    windows = raster([[1, 3], [6, 1], [15, 1]])
    scored = retinal.score(windows, retinal.fit(windows))
    np.testing.assert_array_equal(scored["overlap"], [-1, 0, 3])
    np.testing.assert_array_equal(scored["uniform_count"], [-2, 2, 12])
    np.testing.assert_allclose(scored["residual"], [-0.5, -0.5, 0])
    info = retinal.diagnostics(windows)
    assert info["both_direction_support"] == pytest.approx(2 / 3)
    assert info["informative_transition_rate"] == pytest.approx(2 / 3)
    assert info["mean_active_count"] == pytest.approx(11 / 6)


def test_joint_overlap_shrinkage_and_count_odds_match_hand_calculation():
    # 1->2 occurs four times (three retained), 2->1 once (none retained).
    model = retinal.fit(raster([[1, 3], [1, 3], [1, 3], [1, 6], [6, 1]]))
    scored = retinal.score(raster([[1, 3], [1, 6], [3, 1], [1, 65535]]), model)
    pair = math.log(3)
    # Feasible overlaps 0,1 receive prior masses 3/7 and 4/7 after pooling.
    retained = pair + math.log((85 / 140) / (64 / 119))
    replaced = pair + math.log((55 / 140) / (55 / 119))
    np.testing.assert_allclose(scored["count2"], [pair, pair, -pair, 0])
    np.testing.assert_allclose(scored["joint"], [retained, replaced, -retained, 0])


def test_upper_occupancy_support_and_unsigned_subtraction():
    # At (15,16) only overlap 15 is feasible, so identity contributes zero.
    train = raster([[32767, 65535]])
    probe = raster([[32767, 65535], [65535, 32768]])
    scored = retinal.score(probe, retinal.fit(train))
    np.testing.assert_array_equal(scored["overlap"], [-15, 15])
    np.testing.assert_array_equal(scored["uniform_count"], [-240, 240])
    np.testing.assert_array_equal(scored["joint"], scored["count2"])


def test_count_words_stay_within_windows_and_compare_the_reversed_word():
    model = retinal.fit(raster([[0, 1, 3], [0, 1, 3], [3, 1, 0]]))
    scored = retinal.score(raster([[0, 2, 6], [3, 2, 0], [1, 0, 2]]), model)
    np.testing.assert_allclose(scored["count3"], [math.log(5 / 3), -math.log(5 / 3), 0])
    short_model = retinal.fit(raster([[1, 1], [3, 7]]))
    separate = retinal.score(raster([[1, 1, 3]]), short_model)
    assert separate["count2"].item() == separate["count3"].item() == 0


def test_random_window_reversal_and_independent_set_oracle():
    rng = np.random.default_rng(832)
    windows = rng.integers(0, 65536, size=(5, 40), dtype=np.uint16)
    model = retinal.fit(windows[:2])
    scored = retinal.score(windows, model)
    reversed_scores = retinal.score(windows[:, ::-1], model)
    for key in ("overlap", "uniform_count", "count2", "count3", "joint", "residual"):
        np.testing.assert_array_equal(scored[key], -reversed_scores[key])
    for k, row in enumerate(windows):
        sets = [{i for i in range(16) if int(mask) & (1 << i)} for mask in row]
        pairs = list(zip(sets, sets[1:]))
        expected = sum(len(a & b) * (len(a) - len(b)) for a, b in pairs)
        assert scored["overlap"][k] == expected


def test_shuffle_preserves_each_count_at_each_bin_and_each_local_mask_multiset():
    windows = raster([[1, 3, 2, 6, 4, 12, 8, 24] * 4,
                      [16, 48, 32, 96, 64, 192, 128, 384] * 4])
    original = windows.copy()
    shuffled = retinal.shuffle_masks(windows, np.random.default_rng(23))
    np.testing.assert_array_equal(windows, original)
    np.testing.assert_array_equal(np.bitwise_count(shuffled), np.bitwise_count(original))
    assert [Counter(row) for row in shuffled] == [Counter(row) for row in original]
    assert not np.array_equal(shuffled, original)
