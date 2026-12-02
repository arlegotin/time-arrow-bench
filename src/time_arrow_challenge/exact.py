"""Exact-arithmetic and numerical oracles for the tiny DSP models."""

from fractions import Fraction
from math import ceil, isfinite, sqrt
from numbers import Integral, Rational, Real
from statistics import median

import numpy as np
from scipy.linalg import expm
from scipy.stats import binom

from .models import Graph, neighborhood_rates, update_mask, validate_rates


C4_STATES = (1, 2, 4, 8, 5, 10)
ATOL = 1e-12
RTOL = 1e-10
NEGATIVE_MASS_LIMIT = 1e-14


def _check_size(graph: Graph) -> None:
    if graph.n > 8:
        raise ValueError("the tiny oracle is limited to 8 vertices")


def _vertices(mask: int):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def independent_states(graph: Graph) -> tuple[int, ...]:
    """Enumerate all independent masks by cardinality, then mask value."""
    _check_size(graph)
    edge_masks = tuple((1 << u) | (1 << v) for u, v in graph.edges)
    return tuple(sorted(
        (mask for mask in range(1 << graph.n) if all(mask & edge != edge for edge in edge_masks)),
        key=lambda mask: (mask.bit_count(), mask),
    ))


def _recurrent_states(graph: Graph, states: tuple[int, ...]) -> tuple[int, ...]:
    remaining = set(range(graph.n))
    components = []
    while remaining:
        pending = [remaining.pop()]
        component = 0
        while pending:
            vertex = pending.pop()
            component |= 1 << vertex
            unseen = remaining.intersection(graph.neighbors[vertex])
            remaining.difference_update(unseen)
            pending.extend(unseen)
        components.append(component)
    recurrent = tuple(mask for mask in states if all(mask & component for component in components))
    if len(recurrent) > 128:
        raise ValueError("the tiny oracle is limited to 128 recurrent states")
    return recurrent


def _build_generator(graph, rates, states, dtype):
    _check_size(graph)
    allowed = set(independent_states(graph))
    if any(isinstance(state, bool) or not isinstance(state, Integral) for state in states):
        raise ValueError("generator states must be integer masks")
    positions = {state: row for row, state in enumerate(states)}
    if not positions or len(positions) != len(states) or not positions.keys() <= allowed:
        raise ValueError("generator states must be distinct independent sets")
    _recurrent_states(graph, tuple(allowed))
    q = np.zeros((len(states), len(states)), dtype=dtype)
    for row, state in enumerate(states):
        for vertex, (rate, neighbors) in enumerate(zip(rates, graph.neighbors, strict=True)):
            target = update_mask(state, vertex, neighbors)
            if target == state:
                continue
            if target not in positions:
                raise ValueError("generator states must be closed under updates")
            q[row, positions[target]] += rate
            q[row, row] -= rate
    return q


def generator(graph: Graph, rates, states: tuple[int, ...]) -> np.ndarray:
    """Return the row generator on the supplied ordered, update-closed states."""
    return _build_generator(graph, validate_rates(graph, rates), states, float)


def full_generator(graph: Graph, rates) -> tuple[tuple[int, ...], np.ndarray]:
    """Return the DSP generator on all independent sets, including transients."""
    states = independent_states(graph)
    return states, generator(graph, rates, states)


def _fraction(value) -> Fraction:
    if isinstance(value, Rational):
        return Fraction(int(value.numerator), int(value.denominator))
    return Fraction(float(value))


def _fraction_rates(graph, rates):
    return tuple(_fraction(rate) for rate in validate_rates(graph, rates))


def rational_generator(graph: Graph, rates, states: tuple[int, ...]) -> np.ndarray:
    """Build the same row generator with exact rate arithmetic."""
    return _build_generator(graph, _fraction_rates(graph, rates), states, object)


def stationary_rational(graph: Graph, rates) -> tuple[Fraction, ...]:
    """Find all stationary masses by moment recursion and Möbius inversion."""
    states = independent_states(graph)
    recurrent = set(_recurrent_states(graph, states))
    rates = _fraction_rates(graph, rates)
    neighborhoods = tuple(
        (1 << v) | sum(1 << w for w in neighbors)
        for v, neighbors in enumerate(graph.neighbors)
    )
    moments = {0: Fraction(1)}
    for mask in states[1:]:
        neighborhood = 0
        numerator = Fraction(0)
        for v in _vertices(mask):
            neighborhood |= neighborhoods[v]
            numerator += rates[v] * moments[mask ^ (1 << v)]
        moments[mask] = numerator / sum(rates[v] for v in _vertices(neighborhood))
    masses = {}
    for mask in reversed(states):
        masses[mask] = moments[mask] - sum(
            mass for superset, mass in masses.items() if mask & superset == mask
        )
    if sum(masses.values()) != 1 or any(
        masses[mask] <= 0 if mask in recurrent else masses[mask] != 0 for mask in states
    ):
        raise ArithmeticError("rational stationary masses differ from the expected support")
    return tuple(masses[mask] for mask in states)


def refresh_generator(pi: np.ndarray, rate: float) -> np.ndarray:
    """Return the generator for stationary refreshes at the given rate."""
    pi = np.asarray(pi, dtype=float)
    return rate * (pi[np.newaxis, :] - np.eye(pi.size))


def _maximum_error(values) -> float:
    return float(np.max(np.abs(values)))


def _absolute_check(value, name):
    if not isfinite(value) or value > ATOL:
        raise ArithmeticError(f"{name} exceeds {ATOL}: {value}")


def assert_reference(actual, expected, name):
    """Use a relative tolerance only for references bigger than 1e-8."""
    expected = np.asarray(expected)
    error = np.abs(np.asarray(actual) - expected)
    allowed = ATOL + np.where(np.abs(expected) > 1e-8, RTOL * np.abs(expected), 0)
    if not np.all(error <= allowed):
        raise ArithmeticError(f"{name} disagrees with its reference (max error {_maximum_error(error)})")


def _record_maximum(diagnostics, name, value):
    if diagnostics is not None:
        diagnostics[name] = max(diagnostics.get(name, 0), value)


def _stationary_model(graph, rates, process, diagnostics):
    if process not in ("dsp", "refresh"):
        raise ValueError("process must be dsp or refresh")
    rates = validate_rates(graph, rates)
    states, dsp_q = full_generator(graph, rates)
    recurrent = _recurrent_states(graph, states)
    indices = [index for index, state in enumerate(states) if state in recurrent]
    recurrent_q = dsp_q[np.ix_(indices, indices)]
    equations = recurrent_q.T.copy()
    equations[-1] = 1
    target = np.zeros(len(indices))
    target[-1] = 1
    pi = np.zeros(len(states))
    pi[indices] = np.linalg.solve(equations, target)
    if not np.all(pi[indices] > 0):
        raise ArithmeticError("the stationary solve produced nonpositive recurrent mass")
    rational = np.array(stationary_rational(graph, rates), dtype=float)
    assert_reference(pi, rational, "linear and rational stationary laws")
    _record_maximum(diagnostics, "max_stationary_route_error", _maximum_error(pi - rational))
    _absolute_check(abs(float(pi.sum()) - 1), "stationary normalization residual")
    q = dsp_q if process == "dsp" else refresh_generator(pi, median(neighborhood_rates(graph, rates)))
    for name, error in (
        ("max_generator_row_residual", _maximum_error(q.sum(axis=1))),
        ("max_stationary_residual", _maximum_error(pi @ q)),
    ):
        _absolute_check(error, name)
        _record_maximum(diagnostics, name, error)
    return states, indices, pi, q


def _validate_lag(tau):
    if isinstance(tau, bool) or not isinstance(tau, Real) or not isfinite(tau) or tau < 0:
        raise ValueError("lag must be finite and nonnegative")


def _transition(q, tau, diagnostics):
    p = expm(float(tau) * q)
    if not np.isfinite(p).all():
        raise ArithmeticError("nonfinite transition probabilities")
    negative = p < 0
    corrected = -float(p[negative].sum())
    if corrected > NEGATIVE_MASS_LIMIT:
        raise ArithmeticError(f"transition probabilities contain negative mass {corrected}")
    if corrected:
        rows = negative.any(axis=1)
        p[negative] = 0
        if _maximum_error(p[rows].sum(axis=1) - 1) > NEGATIVE_MASS_LIMIT:
            raise ArithmeticError("transition probabilities require excessive renormalization")
        p[rows] /= p[rows].sum(axis=1, keepdims=True)
    if diagnostics is not None:
        diagnostics["total_corrected_negative_mass"] = diagnostics.get("total_corrected_negative_mass", 0) + corrected
    _record_maximum(diagnostics, "max_corrected_negative_mass", corrected)
    error = _maximum_error(p.sum(axis=1) - 1)
    _absolute_check(error, "transition row residual")
    _record_maximum(diagnostics, "max_transition_row_residual", error)
    return p


def exact_transition(graph: Graph, rates, tau, process="dsp", *, diagnostics=None):
    """Return states, pi, Q and P on all independent sets, including transients."""
    _validate_lag(tau)
    states, _, pi, q = _stationary_model(graph, rates, process, diagnostics)
    p = _transition(q, tau, diagnostics)
    error = _maximum_error(pi @ p - pi)
    _absolute_check(error, "transition stationary residual")
    _record_maximum(diagnostics, "max_transition_stationary_residual", error)
    return states, pi, q, p


def exact_joint(graph: Graph, rates, tau, process="dsp", *, diagnostics=None):
    """Return states, pi, Q and the stationary joint table on recurrent states."""
    _validate_lag(tau)
    states, indices, pi, q = _stationary_model(graph, rates, process, diagnostics)
    pi = pi[indices]
    q = q[np.ix_(indices, indices)]
    f = pi[:, None] * _transition(q, tau, diagnostics)
    error = max(_maximum_error(f.sum(axis=0) - pi), _maximum_error(f.sum(axis=1) - pi))
    _absolute_check(error, "joint marginal residual")
    _record_maximum(diagnostics, "max_joint_marginal_residual", error)
    return tuple(states[i] for i in indices), pi, q, f


def count_generator(states, q):
    """Return a generator on count blocks when the projection is strongly lumpable."""
    sizes = np.array([int(mask).bit_count() for mask in states])
    blocks = [sizes == size for size in np.unique(sizes)]
    rates = np.column_stack([q[:, block].sum(axis=1) for block in blocks])
    representative_rows = []
    for block in blocks:
        rows = rates[block]
        assert_reference(rows, rows[0], "count block rates")
        representative_rows.append(rows[0])
    return np.array(representative_rows)


def project_table(states, f, bits):
    """Sum a joint table onto binary coordinates specified by (snapshot, vertex)."""
    axes = tuple(
        np.array([(int(mask) >> vertex) & 1 for mask in states])
        for _, vertex in bits
    )
    shape = np.shape(f)
    indices = tuple(
        np.broadcast_to(axis[:, None] if snapshot == 0 else axis[None, :], shape)
        for (snapshot, _), axis in zip(bits, axes, strict=True)
    )
    table = np.zeros((2,) * len(bits))
    np.add.at(table, indices, f)
    return table


def total_variation(f, other) -> float:
    return float(np.abs(f - other).sum() / 2)


def pair_projection(states, f, u, v) -> tuple[float, float, float]:
    """Return H_uv, TV3 and TV4 against time-reflected tables."""
    bits3 = ((0, u), (0, v), (1, u))
    forward3 = project_table(states, f, bits3)
    reverse3 = project_table(states, f.T, bits3)
    snapshots = ((0, u), (0, v), (1, u), (1, v))
    forward4 = project_table(states, f, snapshots)
    reverse4 = forward4.transpose(2, 3, 0, 1)
    return (
        float(forward3[1, 1, 1] - reverse3[1, 1, 1]),
        total_variation(forward3, reverse3),
        total_variation(forward4, reverse4),
    )


def overlap_scores(states) -> np.ndarray:
    masks = tuple(map(int, states))
    return np.array([
        [(s.bit_count() - t.bit_count()) * (s & t).bit_count() for t in masks]
        for s in masks
    ], dtype=int)


def _validate_test_size(M, alpha):
    if isinstance(M, bool) or not isinstance(M, Integral) or M < 0:
        raise ValueError("pair count must be a nonnegative integer")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")


def _fair_sign_cutoffs(M, alpha):
    """Find each lower rejection cutoff by counting fair sign strings."""
    level = _fraction(alpha)
    cutoffs = np.empty(M, dtype=int)
    cutoff, tail_count, coefficient = -1, 0, 0
    scaled_limit = level.numerator
    for d in range(1, M + 1):
        # Pascal's rule updates the count at the old cutoff. Adding one sign
        # can move the lower cutoff right by at most one.
        tail_count = 2 * tail_count - coefficient
        next_coefficient = 1 if cutoff == -1 else coefficient * d // (cutoff + 1)
        next_tail = tail_count + next_coefficient
        if next_tail * level.denominator <= scaled_limit:
            cutoff += 1
            tail_count, coefficient = next_tail, next_coefficient
        else:
            coefficient = coefficient * d // (d - cutoff)
        cutoffs[d - 1] = cutoff
        # The two-sided null p-value is the one-tail count divided by 2**(d-1).
        scaled_limit *= 2
    return cutoffs


def overlap_power(M, q, r, alpha) -> float:
    """Evaluate the exact two-sided conditional sign-test power by binomial mixture."""
    _validate_test_size(M, alpha)
    if not (0 <= q <= 1 and 0 <= r <= 1):
        raise ValueError("q and r must be probabilities")
    if alpha == 1:
        return 1.0
    if alpha == 0 or M == 0:
        return 0.0
    active = np.arange(1, M + 1)
    critical = _fair_sign_cutoffs(M, alpha)
    conditional = binom.cdf(critical, active, r) + binom.sf(active - critical - 1, active, r)
    return min(1.0, float(binom.pmf(active, M, q) @ conditional))


def joint_kl(f, f0) -> float:
    """Compute natural-log KL on matching tables with zero-mass terms omitted."""
    f, f0 = np.asarray(f, dtype=float), np.asarray(f0, dtype=float)
    if (f.shape != f0.shape or not np.isfinite(f).all() or not np.isfinite(f0).all()
            or np.any(f < 0) or np.any(f0 < 0)):
        raise ValueError("KL requires matching, finite, nonnegative tables")
    positive = f > 0
    if np.any(f0[positive] == 0):
        return float("inf")
    kl = float(f[positive] @ (np.log(f[positive]) - np.log(f0[positive])))
    if kl < -NEGATIVE_MASS_LIMIT:
        raise ArithmeticError(f"computed KL is negative: {kl}")
    return max(0.0, kl)


def late_bound(F, F0, M, alpha) -> float:
    """Return the Pinsker power upper bound with upward rounding and allowance."""
    _validate_test_size(M, alpha)
    if M == 0:
        return alpha
    bound = alpha + sqrt(M * joint_kl(F, F0) / 2)
    if bound >= 1:
        return 1.0
    return min(1.0, ceil((bound + 1e-10) * 1e12) / 1e12)
