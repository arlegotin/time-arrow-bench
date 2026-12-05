"""Exact planning examples for one independent decision per preparation."""
import json

import numpy as np
from scipy.stats import beta, binom


def minimum_preparations(accuracy, target_power=0.8, alpha=0.025, maximum=10000):
    """First fixed n whose one-sided binomial test against 1/2 achieves target_power."""
    if not (0.5 < accuracy <= 1 and 0 < target_power < 1 and 0 < alpha < 1):
        raise ValueError("invalid design probabilities")
    trials = np.arange(1, maximum + 1)
    critical = binom.ppf(1 - alpha, trials, 0.5).astype(int) + 1
    power = binom.sf(critical - 1, trials, accuracy)
    candidates = np.flatnonzero(power >= target_power)
    if not len(candidates):
        raise ValueError("maximum sample size does not achieve requested power")
    i = candidates[0]
    return int(trials[i]), int(critical[i]), float(power[i])


def paired_gate_power(n, p10, p01, margin=0.05):
    """Chance that simultaneous conservative limits separate two paired methods by margin."""
    if n < 1 or min(p10, p01) < 0 or p10 + p01 > 1:
        raise ValueError("invalid multinomial design")
    counts = np.arange(n + 1)
    lower = np.r_[0.0, beta.ppf(.025, counts[1:], n - counts[1:] + 1)]
    upper = np.r_[beta.ppf(.975, counts[:-1] + 1, n - counts[:-1]), 1.0]
    # Given the number of proposed-method-only successes, count the allowed
    # comparator-only successes. The strict inequality excludes exact equality.
    max_comparator = np.searchsorted(upper, lower - margin, side="left") - 1
    conditional = 0.0 if p10 == 1 else p01 / (1 - p10)
    passes = binom.cdf(max_comparator, n - counts, conditional)
    return float(binom.pmf(counts, n, p10) @ passes)


if __name__ == "__main__":
    print(json.dumps({
        "orientation_minimum_n_critical_count_and_power": {
            str(p): minimum_preparations(p) for p in (0.55, 0.60, 0.65, 0.70)
        },
        "method_gain_gate_power_at_discordance_0.20_and_0.05": {
            str(n): paired_gate_power(n, 0.20, 0.05) for n in (100, 200, 300)
        },
    }, indent=2))
