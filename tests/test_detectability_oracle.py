from math import log

import numpy as np
import pytest


def test_c4_matched_null_preserves_unordered_pairs_and_removes_only_directions():
    from scripts.detectability_oracle import c4_laws, c4_weights

    masks, alternative, null, _ = c4_laws(log(4 / 3))
    weights = c4_weights(masks)
    np.testing.assert_array_equal(weights, -weights.T)
    np.testing.assert_allclose(null, null.T, atol=1e-15)
    np.testing.assert_allclose(null + null.T, alternative + alternative.T, atol=1e-15)
    np.testing.assert_allclose((alternative - alternative.T)[weights == 0], 0, atol=1e-15)
    assert np.count_nonzero(weights == 1) == 8
    assert alternative[weights != 0].sum() == pytest.approx(37 / 144)
    assert alternative[weights == 1].sum() / alternative[weights != 0].sum() == pytest.approx(67 / 296)


@pytest.mark.parametrize("lag,pairs,power,envelope", [
    (.02, 512, .976452232, .998115928),
    (log(4 / 3), 128, .868776795, .909925132),
    (2., 2048, .050439324, .054330822),
])
def test_c4_frontier_matches_analytic_targets(lag, pairs, power, envelope):
    from scripts.detectability_oracle import c4_exact

    result = c4_exact(lag, pairs)
    assert result["conditional_power"]["all_directions"] == pytest.approx(power, abs=1e-8)
    assert result["optimal_two_sided_power"] == pytest.approx(envelope, abs=1e-8)
    assert power <= envelope
    assert all(value <= .05 for value in result["conditional_null_size"].values())
    assert envelope <= result["matched_binary_kl_bound"]


def test_binary_kl_tightens_the_late_refresh_bound():
    from scripts.detectability_oracle import binary_kl_bound, c4_exact

    assert binary_kl_bound(0.) == .05
    assert binary_kl_bound(10.) == 1.
    late = c4_exact(2., 2048)
    assert late["refresh_binary_kl_bound"] == pytest.approx(.124758, abs=1e-6)
    assert late["matched_binary_kl_bound"] == pytest.approx(.097558, abs=1e-6)
    assert late["refresh_pinsker_bound"] == pytest.approx(.19549378)
