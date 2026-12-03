from collections import Counter
from itertools import permutations, product
from math import exp

import numpy as np
import pytest
from scipy.stats import binomtest


def test_c7_dihedral_orbits_preserve_the_generator():
    from scripts.run_word_frontier import c7_models

    states, full, reduced, membership = c7_models()
    assert len(states) == 28
    assert membership.sum(axis=0).tolist() == [7, 7, 7, 7]
    np.testing.assert_array_equal(full[0] @ membership, membership @ reduced[0])
    np.testing.assert_allclose(full[1] @ membership, np.array([2, 8, 18, 17]) / 45, atol=1e-15)


def test_full_c7_stationary_masses_match_all_clock_rankings():
    from scripts.run_word_frontier import c7_models

    masks = Counter(
        sum(1 << v for v in range(7) if order[v] > max(order[(v - 1) % 7], order[(v + 1) % 7]))
        for order in permutations(range(7))
    )
    states, (_, stationary, _), _, _ = c7_models()
    np.testing.assert_allclose(stationary, [masks[state] / 5040 for state in states], atol=1e-15, rtol=0)


@pytest.mark.parametrize("t", [0, .04, .15, .55, 2])
def test_c7_word_contrast_matches_closed_form(t):
    from scripts.run_word_frontier import c7_models, c7_word_law, c7_alternating_contrast

    _, full, reduced, _ = c7_models()
    p = c7_word_law(full, [t, t, t])
    z = exp(-t)
    expected = -(4 / 45) * z**11 * (1 - z) * (1 - z**2) * (1 - z**3)
    np.testing.assert_allclose(p, c7_word_law(reduced, [t, t, t]), atol=1e-14, rtol=0)
    assert p.sum() == pytest.approx(1, abs=1e-14)
    assert p[0b0101] - p[0b1010] == pytest.approx(expected, abs=1e-14)
    assert c7_alternating_contrast(t) == pytest.approx(expected, abs=1e-14)


def test_uneven_three_frame_schedule_compares_the_palindrome_across_schedules():
    from scripts.run_word_frontier import c7_models, c7_word_law, c7_three_frame_contrast

    _, full, reduced, _ = c7_models()
    forward = c7_word_law(full, [.15, .30])[0b111]
    reflected = c7_word_law(reduced, [.30, .15])[0b111]
    assert abs(forward - reflected) > 1e-5
    assert c7_three_frame_contrast(.15, .30) == pytest.approx(forward - reflected, abs=1e-14)
    assert c7_three_frame_contrast(.30, .15) == pytest.approx(reflected - forward, abs=1e-14)
    assert c7_three_frame_contrast(.225, .225) == 0


def test_six_phase_ring_direction_and_null_are_fixed():
    from scripts.run_word_frontier import positive_control, reverse_indices

    _, _, _, p = positive_control()
    assert p[0b1101] == pytest.approx(.091 / 6, abs=1e-15)
    assert p[0b1011] == pytest.approx(.819 / 6, abs=1e-15)
    s = (p + p[reverse_indices(4)]) / 2
    assert s[0b1101] == s[0b1011] == pytest.approx(.455 / 6, abs=1e-15)
    assert p.sum() == pytest.approx(1, abs=1e-14)


def test_sign_power_matches_exhaustive_episode_mixture():
    from scripts.run_word_frontier import sign_power_bounds

    law = dict(zip("+-0", [.27, .03, .7], strict=True))
    expected = sum(
        np.prod([law[s] for s in row]) for row in product(law, repeat=7)
        if (row.count("+") + row.count("-")
            and binomtest(row.count("+"), row.count("+") + row.count("-")).pvalue <= .05)
    )
    below, above = sign_power_bounds(7, .27, .03)
    assert below == pytest.approx(expected, abs=1e-14)
    assert above == pytest.approx(expected, abs=1e-14)


def test_sign_power_handles_million_episode_scale_and_empty_pair():
    from scripts.run_word_frontier import sign_power_bounds

    below, above = sign_power_bounds(1_000_000, .0101, .0099)
    assert .27 < below <= above < .31
    assert above - below < 1e-12
    assert sign_power_bounds(7, 0, 0) == (0, 0)


def test_word_statistics_use_prefixes_and_keep_word_boundaries():
    from scripts.run_word_frontier import score_dataset

    counts = np.zeros(16, dtype=int)
    counts[0b0101] = 8
    counts[0b1010] = 2
    counts[0b0111] = 5
    scores, pvalues = score_dataset(counts, (0b0101, 0b1010), 999, [1, 2, 3])
    # Prefix 01 versus 10 has 13:2, while both 010 and 101 are palindromes.
    # 011 contributes 5 to 011 versus 110. Full words have 8:2 and 5:0.
    np.testing.assert_allclose(scores, [121 / 15, 5, 36 / 10 + 5, 11 / 15, 6])
    assert pvalues[-1] == pytest.approx(.109375)
    reversed_scores, _ = score_dataset(counts[::-1], (0b0101, 0b1010), 999, [1, 2, 3])
    assert reversed_scores[3] == scores[3]


def test_empty_orientation_support_is_a_tie_for_every_test():
    from scripts.run_word_frontier import score_dataset

    counts = np.zeros(16, dtype=int)
    counts[0b0000] = 128
    scores, pvalues = score_dataset(counts, (0b1101, 0b1011), 999, [1, 2, 3])
    np.testing.assert_array_equal(scores, np.zeros(5))
    np.testing.assert_array_equal(pvalues, np.ones(5))


def test_word_mc_calibration_matches_tiny_exhaustive_conditional_distribution():
    from scripts.run_word_frontier import score_dataset

    counts = np.zeros(16, dtype=int)
    counts[0b0010], counts[0b0100], counts[0b0011] = 2, 1, 5
    _, pvalues = score_dataset(counts, (0b0101, 0b1010), 16383, [1, 2, 3])
    # Of the 2**8 equally likely reversals, Bowker exceeds only when all five
    # orientations in the second pair agree. TV also counts both imbalances at three.
    assert pvalues[2] == pytest.approx(1 / 16, abs=.015)
    assert pvalues[3] == pytest.approx(9 / 64, abs=.015)


def test_exact_sign_pvalue_stays_positive_when_binomial_tail_underflows():
    from scripts.run_word_frontier import score_dataset

    counts = np.zeros(16, dtype=int)
    counts[0b0101] = 2048
    _, pvalues = score_dataset(counts, (0b0101, 0b1010), 15, [1, 2, 3])
    assert 0 < pvalues[-1] <= np.finfo(float).tiny


def test_audit_rederives_scores_decisions_and_summary_from_counts(tmp_path):
    from scripts.run_word_frontier import EVIDENCE, generate, verify

    directory = tmp_path / "word-fixture"
    generate(directory, replicates=2, seed=86741, draws=15)
    verify(directory, replicates=2, seed=86741, draws=15)
    with np.load(directory / EVIDENCE, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    key = "c7_forward_scores"
    arrays[key][0, 0] += 1
    np.savez_compressed(directory / EVIDENCE, **arrays)
    with pytest.raises(ValueError, match="scores.*reproduce"):
        verify(directory, replicates=2, seed=86741, draws=15)


def test_audit_rejects_reallocation_between_palindromes(tmp_path):
    from scripts.run_word_frontier import EVIDENCE, generate, verify

    directory = tmp_path / "word-fixture"
    generate(directory, replicates=2, seed=86741, draws=15)
    with np.load(directory / EVIDENCE, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    row = arrays["c7_forward_counts"][0]
    row[0b0000] -= 1
    row[0b1111] += 1
    np.savez_compressed(directory / EVIDENCE, **arrays)
    with pytest.raises(ValueError, match="count tables.*reproduce"):
        verify(directory, replicates=2, seed=86741, draws=15)


def test_failed_word_generation_does_not_publish_a_partial_directory(tmp_path):
    from scripts.run_word_frontier import generate

    directory = tmp_path / "word-fixture"
    with pytest.raises(ValueError):
        generate(directory, replicates=-1, seed=86741, draws=15)
    assert not directory.exists()
