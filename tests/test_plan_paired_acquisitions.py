import pytest
from scipy.stats import binom

from scripts.plan_paired_acquisitions import paired_gate_power, minimum_preparations


def test_discordance_gate_matches_direct_three_outcome_count():
    from math import factorial
    from scipy.stats import beta
    n, p10, p01 = 12, 0.65, 0.10
    expected = 0.0
    for a in range(1, n + 1):
        for b in range(n - a + 1):
            lower = beta.ppf(0.025, a, n-a+1)
            upper = beta.ppf(0.975, b+1, n-b)
            if lower - upper > 0.05:
                expected += (factorial(n)/(factorial(a)*factorial(b)*factorial(n-a-b))
                             * p10**a * p01**b * (1-p10-p01)**(n-a-b))
    assert paired_gate_power(n, p10, p01) == pytest.approx(expected)


def test_one_trial_per_preparation_minimum_satisfies_exact_tail_and_is_first():
    n, k, power = minimum_preparations(0.65)
    assert binom.sf(k-1, n, 0.5) <= 0.025
    assert binom.sf(k-2, n, 0.5) > 0.025
    assert power >= 0.8
    for fewer in range(1, n):
        cutoff = int(binom.ppf(.975, fewer, .5))+1
        assert binom.sf(cutoff-1, fewer, .65) < .8
