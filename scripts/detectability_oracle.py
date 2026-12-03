"""Exact independent-pair power references for the four-cycle study."""

from math import log, nextafter
from numbers import Integral

import numpy as np
from scipy.optimize import brentq
from scipy.special import xlogy
from scipy.stats import binom

from time_arrow_challenge.exact import exact_joint, joint_kl, late_bound, overlap_power
from time_arrow_challenge.models import benchmark_graphs


def c4_laws(tau):
    """Return the state masks and packing, pair-matched, and refresh laws."""
    graph, rates = benchmark_graphs()["c4_unit"]
    masks, _, _, packing = exact_joint(graph, rates, tau)
    _, _, _, refresh = exact_joint(graph, rates, tau, process="refresh")
    matched = (packing + packing.T) / 2
    return masks, packing, matched, refresh


def c4_weights(masks):
    """Orient both kinds of singleton–pair transition along the packing current."""
    masks = tuple(map(int, masks))
    return np.array([
        [(x.bit_count() - y.bit_count()) * (2 * (x & y).bit_count() - 1) for y in masks]
        for x in masks
    ], dtype=np.int64)


def binary_kl_bound(total_kl, alpha=.05):
    """Invert Bernoulli KL after mapping datasets to the reject decision."""
    if not 0 < alpha < 1 or np.isnan(total_kl) or total_kl < 0:
        raise ValueError("need alpha in (0, 1) and nonnegative KL")
    if total_kl == 0:
        return alpha
    if total_kl >= -log(alpha):
        return 1.

    def excess(power):
        return (xlogy(power, power / alpha)
                + xlogy(1 - power, (1 - power) / (1 - alpha)) - total_kl)

    root = brentq(excess, alpha, 1., xtol=1e-14)
    return min(1., nextafter(root + 1e-13, 1.))


def _two_sided_envelope(pairs, q, r, alpha):
    """Enumerate the LR cutoff for the equal mixture of the two global directions."""
    # Conditional on K opportunities, J positive signs has probability r under
    # one direction and 1-r under the other. The mixture reverses the entire
    # dataset at once. Collapse the duplicate J and K-J likelihood ratios.
    j, k = np.triu_indices(pairs + 1)
    half = 2 * j <= k
    j, k = j[half], k[half]
    multiplicity = np.where(2 * j == k, 0., log(2))
    log_null = binom.logpmf(k, pairs, q) + binom.logpmf(j, k, .5) + multiplicity
    forward = xlogy(j, 2 * r) + xlogy(k - j, 2 * (1 - r))
    reverse = xlogy(j, 2 * (1 - r)) + xlogy(k - j, 2 * r)
    log_ratio = np.logaddexp(forward, reverse) - log(2)
    descending = np.argsort(log_ratio)[::-1]
    null_masses = np.exp(log_null[descending])
    alternative_masses = np.exp((log_null + log_ratio)[descending])
    null_cdf = np.cumsum(null_masses)
    if not np.isclose(null_cdf[-1], 1, atol=1e-10, rtol=0):
        raise ArithmeticError("the likelihood reference lost null mass")
    if not np.isclose(alternative_masses.sum(), 1, atol=1e-10, rtol=0):
        raise ArithmeticError("the likelihood reference lost alternative mass")
    boundary = int(np.searchsorted(null_cdf, alpha))
    spent = null_cdf[boundary - 1] if boundary else 0.
    fraction = (alpha - spent) / null_masses[boundary]
    return min(1., float(alternative_masses[:boundary].sum() + fraction * alternative_masses[boundary]))


def c4_exact(tau, pairs, alpha=.05):
    """Summarize exact conditional power and matched-control upper references."""
    if not np.isfinite(tau) or tau <= 0 or not 0 < alpha < 1:
        raise ValueError("need a positive finite lag and alpha in (0, 1)")
    if isinstance(pairs, bool) or not isinstance(pairs, Integral) or pairs < 1:
        raise ValueError("pairs must be a positive integer")
    masks, packing, matched, refresh = c4_laws(tau)
    weights = c4_weights(masks)
    positive = packing[weights == 1]
    negative = packing[weights == -1]
    if (not np.allclose(positive, positive[0], atol=1e-12, rtol=0)
            or not np.allclose(negative, negative[0], atol=1e-12, rtol=0)
            or not np.allclose(packing[weights == 0], packing.T[weights == 0], atol=1e-12, rtol=0)):
        raise ArithmeticError("the C4 likelihood reduction no longer preserves the pair law")
    q = float(positive.sum() + negative.sum())
    r = float(positive.sum() / q) if q else .5
    matched_kl = joint_kl(packing, matched)
    refresh_kl = joint_kl(packing, refresh)
    opportunities = {"overlap": q / 2, "all_directions": q}
    return {
        "lag": float(tau), "pairs": int(pairs), "cutoff": float(alpha), "masks": list(masks),
        "sign": {"nonzero_probability": opportunities, "positive_given_nonzero": r},
        "conditional_power": {name: overlap_power(pairs, p, r, alpha)
                              for name, p in opportunities.items()},
        "conditional_null_size": {name: overlap_power(pairs, p, .5, alpha)
                                  for name, p in opportunities.items()},
        "optimal_two_sided_power": _two_sided_envelope(pairs, q, r, alpha),
        "matched_kl": matched_kl,
        "refresh_kl": refresh_kl,
        "matched_pinsker_bound": late_bound(packing, matched, pairs, alpha),
        "matched_binary_kl_bound": binary_kl_bound(pairs * matched_kl, alpha),
        "refresh_pinsker_bound": late_bound(packing, refresh, pairs, alpha),
        "refresh_binary_kl_bound": binary_kl_bound(pairs * refresh_kl, alpha),
    }
