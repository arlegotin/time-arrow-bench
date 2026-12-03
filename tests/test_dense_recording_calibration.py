import numpy as np
import pytest


def test_rank_threshold_counts_only_the_top_positions_even_when_scores_tie():
    from scripts.run_dense_recording import rank_threshold, reject

    scores = np.ones((4, 1, 1))
    ties = np.array([0.1, 0.7, 0.3, 0.6])[:, None, None]
    threshold = rank_threshold(scores, ties, 1)
    test_scores = np.array([1.0, 1.0, 2.0, 0.0])[:, None, None]
    test_ties = np.array([0.69, 0.71, 0.01, 0.99])[:, None, None]
    np.testing.assert_array_equal(reject(test_scores, test_ties, threshold)[:, 0, 0],
                                  [False, True, True, False])


def test_paired_gain_uses_discordant_trajectories():
    from scripts.run_dense_recording import paired_gain

    decisions = np.array([[False, True]] * 60 + [[True, False]] * 10 + [[True, True]] * 30)
    gain = paired_gain(decisions)
    assert gain["dense_only"] == 60 and gain["sparse_only"] == 10
    assert gain["gain"] == pytest.approx(0.5)
    assert 0 < gain["interval_95"][0] < 0.5 < gain["interval_95"][1] < 1
