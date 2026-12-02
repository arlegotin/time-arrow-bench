"""Generate graph-blind observations using exact continuous-time transitions."""

from collections.abc import Mapping, Set
from dataclasses import dataclass
import logging
from math import exp, fsum, isfinite, log, nextafter
from numbers import Integral, Real
from statistics import median

import numpy as np

from .models import Graph, benchmark_graphs, neighborhood_rates, update_mask, validate_rates


_LOG = logging.getLogger(__name__)
REFERENCE_LAG = log(4 / 3)
BRIDGE_EPSILON = 1e-4


def _integer(value):
    return not isinstance(value, (bool, np.bool_)) and isinstance(value, Integral)


def _real(value, name, *, minimum=0, strict=False):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not isfinite(value) or value < minimum or (strict and value == minimum)):
        qualifier = "greater than" if strict else "at least"
        raise ValueError(f"{name} must be finite and {qualifier} {minimum}")
    return float(value)


def _labels(values, size, name):
    message = f"{name} must contain {size} ordered, distinct integer or string identities"
    if values is None or isinstance(values, (str, bytes, Mapping, Set)):
        raise ValueError(message)
    try:
        labels = tuple(values)
    except TypeError as exc:
        raise ValueError(message) from exc
    if (len(labels) != size
            or any(not (_integer(value) or (isinstance(value, str) and value)) for value in labels)
            or len(set(labels)) != size):
        raise ValueError(message)
    return tuple(int(value) if _integer(value) else value for value in labels)


def _readonly(array):
    array.setflags(write=False)
    return array


def _numeric_array(values):
    if np.ma.isMaskedArray(values) and np.ma.is_masked(values):
        raise ValueError("values must not have missing entries")
    # Preserve the individual types of Python values before accepting/coercing them.
    return values if isinstance(values, np.ndarray) else np.asarray(values, dtype=object)


def _masks(values, n, name):
    array = _numeric_array(values)
    if array.ndim != 1 or not array.size:
        raise ValueError(f"{name} must be a nonempty vector of integer masks")
    if array.dtype.kind not in "iu" and (
        array.dtype.kind != "O" or not all(_integer(value) for value in array)
    ):
        raise ValueError(f"{name} must contain integer masks")
    if int(array.min()) < 0 or int(array.max()) >= 1 << n:
        raise ValueError(f"{name} contains a mask outside the channel range")
    return np.array(array, dtype=np.uint64, copy=True)


def _times(values, size, name):
    array = _numeric_array(values)
    if array.shape != (size,):
        raise ValueError(f"{name} must contain one timestamp per pair")
    if array.dtype.kind not in "iuf" and (
        array.dtype.kind != "O" or any(
            isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) for value in array
        )
    ):
        raise ValueError(f"{name} must contain real timestamps")
    result = np.array(array, dtype=float, copy=True)
    if not np.all(np.isfinite(result)) or np.any(result[1:] < result[:-1]):
        raise ValueError(f"{name} must contain finite, ordered timestamps")
    return result


@dataclass(frozen=True)
class Observations:
    """Masks use bit i for channel_order[i]; timestamps may be episode-local."""

    start_masks: np.ndarray
    end_masks: np.ndarray
    n: int
    channel_order: tuple[int | str, ...]
    ids: tuple[int | str, ...]
    start_times: np.ndarray
    end_times: np.ndarray
    end_channel_order: tuple[int | str, ...] | None = None

    def __post_init__(self):
        if not _integer(self.n) or not 1 <= self.n <= 64:
            raise ValueError("the number of channels must be an integer from 1 to 64")
        n = int(self.n)
        start = _masks(self.start_masks, n, "start_masks")
        end = _masks(self.end_masks, n, "end_masks")
        if start.shape != end.shape:
            raise ValueError("start and end masks must describe the same number of pairs")
        channels = _labels(self.channel_order, n, "channel_order")
        if self.end_channel_order is not None and (
            _labels(self.end_channel_order, n, "end_channel_order") != channels
        ):
            raise ValueError("start and end channel identities must agree")
        ids = _labels(self.ids, len(start), "ids")
        start_times = _times(self.start_times, len(start), "start_times")
        end_times = _times(self.end_times, len(start), "end_times")
        if np.any(end_times <= start_times):
            raise ValueError("each pair's end time must be after its start time")
        for key, value in {
            "n": n, "start_masks": _readonly(start), "end_masks": _readonly(end),
            "start_times": _readonly(start_times), "end_times": _readonly(end_times),
            "channel_order": channels, "end_channel_order": channels, "ids": ids,
        }.items():
            object.__setattr__(self, key, value)

    def __len__(self):
        return len(self.start_masks)

    @classmethod
    def from_binary(cls, x0, x1, channel_order, ids, start_times, end_times, end_channel_order=None):
        """Validate binary arrays before packing masks."""
        start, end = _numeric_array(x0), _numeric_array(x1)
        if start.ndim != 2 or end.shape != start.shape or not 1 <= start.shape[1] <= 64:
            raise ValueError("binary observations must have equal shape (pairs, channels)")
        n = start.shape[1]
        weights = np.left_shift(np.uint64(1), np.arange(n, dtype=np.uint64))
        packed = []
        for array in (start, end):
            if array.dtype.kind not in "biuf" and (
                array.dtype.kind != "O" or not all(
                    isinstance(value, (Real, np.bool_)) for value in array.flat
                )
            ):
                raise ValueError("each observation coordinate must be binary")
            if not np.all((array == 0) | (array == 1)):
                raise ValueError("each observation coordinate must be binary")
            packed.append(array.astype(np.uint64) @ weights)
        return cls(*packed, n, channel_order, ids, start_times, end_times, end_channel_order)

    @property
    def x0(self):
        return self._unpack(self.start_masks)

    @property
    def x1(self):
        return self._unpack(self.end_masks)

    def _unpack(self, masks):
        bits = np.arange(self.n, dtype=np.uint64)
        return ((masks[:, None] >> bits) & 1).astype(np.int8)


@dataclass
class SampleCounts:
    """Diagnostics for numerical redraws and explicit Poisson events."""

    age_vectors: int = 0
    age_redraws: int = 0
    events: int = 0
    null_events: int = 0
    refresh_replacements: int = 0


def _check_state(state, graph):
    if not _integer(state) or not 0 <= int(state) < 1 << graph.n:
        raise ValueError("initial state must be an integer mask within the vertex range")
    state = int(state)
    if any((state & (1 << u)) and (state & (1 << v)) for u, v in graph.edges):
        raise ValueError("initial state must be an independent set")
    return state


class EventSampler:
    """Independent reference from total-rate arrivals and categorical vertices."""

    def __init__(self, graph, rates):
        self.graph = graph
        rates = validate_rates(graph, rates)
        total = fsum(rates)
        self.wait_scale = 1 / total
        self.probabilities = np.asarray(rates, dtype=float) / total

    def advance(self, state, delta, rng, counts=None):
        """Draw a fresh Poisson increment for (0, delta], including null events."""
        state = _check_state(state, self.graph)
        delta = _real(delta, "delta")
        if delta == 0:
            return state
        elapsed = float(rng.exponential(self.wait_scale))
        while elapsed <= delta:
            vertex = int(rng.choice(self.graph.n, p=self.probabilities))
            updated = update_mask(state, vertex, self.graph.neighbors[vertex])
            if counts is not None:
                counts.events += 1
                counts.null_events += updated == state
            state = updated
            elapsed += float(rng.exponential(self.wait_scale))
        return state


def advance_dsp_reference(state, delta, graph, rates, rng, *, counts=None) -> int:
    return EventSampler(graph, rates).advance(state, delta, rng, counts)


class AgeSampler:
    """Last-event transitions with scalar windows and vectorized independent rows."""

    def __init__(self, graph, rates):
        self.graph = graph
        self.scale = 1 / np.asarray(validate_rates(graph, rates), dtype=float)
        self.bits = tuple(1 << v for v in range(graph.n))

    @staticmethod
    def _record_ties(count, counts):
        if count:
            _LOG.warning("Rejected %d tied age vector(s)", count)
            if counts is not None:
                counts.age_redraws += count

    def _age_vector(self, rng, counts):
        for _ in range(3):
            ages = rng.exponential(self.scale)
            if counts is not None:
                counts.age_vectors += 1
            if len(set(ages)) == self.graph.n:
                return ages
            self._record_ties(1, counts)
        raise ArithmeticError("age vector has an exact tie after three attempts")

    def _age_batch(self, size, rng, counts):
        result = np.empty((size, self.graph.n), dtype=float)
        pending = np.arange(size)
        for _ in range(3):
            ages = rng.exponential(self.scale, size=(len(pending), self.graph.n))
            if counts is not None:
                counts.age_vectors += len(pending)
            ordered = np.sort(ages, axis=1)
            tied = np.any(ordered[:, 1:] == ordered[:, :-1], axis=1)
            result[pending[~tied]] = ages[~tied]
            pending = pending[tied]
            if not len(pending):
                return result
            self._record_ties(len(pending), counts)
        raise ArithmeticError("age vector has an exact tie after three attempts")

    def _scalar_age_step(self, state, delta, ages):
        result = 0
        for vertex, neighbors in enumerate(self.graph.neighbors):
            own = ages[vertex]
            local_minimum = min((ages[v] for v in neighbors), default=float("inf"))
            if own < delta and own < local_minimum:
                result |= self.bits[vertex]
            elif own >= delta and local_minimum >= delta:
                result |= state & self.bits[vertex]
        return result

    def _batch_age_step(self, states, delta, ages):
        result = np.zeros(len(ages), dtype=np.uint64)
        for vertex, neighbors in enumerate(self.graph.neighbors):
            own = ages[:, vertex]
            local_minimum = ages[:, neighbors].min(axis=1) if neighbors else float("inf")
            active = (own < delta) & (own < local_minimum)
            keep = (own >= delta) & (local_minimum >= delta)
            bit = np.uint64(self.bits[vertex])
            result |= np.where(active, bit, np.where(keep, states & bit, np.uint64(0)))
        return result

    def stationary(self, rng, *, size=None, counts=None):
        if size is None:
            return self._scalar_age_step(0, float("inf"), self._age_vector(rng, counts))
        if self.graph.n > 64 or not _integer(size) or size < 0:
            raise ValueError("batched sampling requires up to 64 vertices and a nonnegative integer size")
        if size == 0:
            return np.empty(0, dtype=np.uint64)
        return self._batch_age_step(np.uint64(0), float("inf"), self._age_batch(size, rng, counts))

    def advance(self, state, delta, rng, *, counts=None):
        delta = _real(delta, "delta")
        if isinstance(state, np.ndarray):
            states = self._batch_states(state)
            return self._advance_batch(states, delta, rng, counts)
        return self._advance_scalar(_check_state(state, self.graph), delta, rng, counts)

    def _batch_states(self, values):
        if self.graph.n > 64:
            raise ValueError("batched sampling supports at most 64 vertices")
        states = _masks(values, self.graph.n, "initial states")
        for u, v in self.graph.edges:
            edge = np.uint64(self.bits[u] | self.bits[v])
            if np.any((states & edge) == edge):
                raise ValueError("initial state must be an independent set")
        return states

    def _advance_scalar(self, state, delta, rng, counts):
        if delta == 0:
            return state
        return self._scalar_age_step(state, delta, self._age_vector(rng, counts))

    def _advance_batch(self, states, delta, rng, counts):
        if delta == 0:
            return states.copy()
        return self._batch_age_step(states, delta, self._age_batch(len(states), rng, counts))

    def refresh(self, state, delta, rate, rng, *, counts=None):
        delta = _real(delta, "delta")
        rate = _real(rate, "refresh rate", strict=True)
        if isinstance(state, np.ndarray):
            states = self._batch_states(state)
            return self._refresh_batch(states, delta, rate, rng, counts)
        return self._refresh_scalar(_check_state(state, self.graph), delta, rate, rng, counts)

    def _refresh_scalar(self, state, delta, rate, rng, counts):
        if delta == 0 or rng.random() < exp(-rate * delta):
            return state
        if counts is not None:
            counts.refresh_replacements += 1
        return self.stationary(rng, counts=counts)

    def _refresh_batch(self, states, delta, rate, rng, counts):
        result = states.copy()
        if delta == 0:
            return result
        replaced = rng.random(size=len(states)) >= exp(-rate * delta)
        size = int(replaced.sum())
        if counts is not None:
            counts.refresh_replacements += size
        result[replaced] = self.stationary(rng, size=size, counts=counts)
        return result


def stationary_draw(graph, rates, rng, *, counts=None) -> int:
    return AgeSampler(graph, rates).stationary(rng, counts=counts)


def advance_dsp(state, delta, graph, rates, rng, *, counts=None) -> int:
    return AgeSampler(graph, rates).advance(state, delta, rng, counts=counts)


def advance_refresh(state, delta, rate, graph, rates, rng, *, counts=None) -> int:
    return AgeSampler(graph, rates).refresh(state, delta, rate, rng, counts=counts)


def reference_lag(graph: Graph, rates) -> float:
    return 3 * REFERENCE_LAG / median(neighborhood_rates(graph, rates))


def sequential_gap(graph: Graph, rates, pairs, epsilon=BRIDGE_EPSILON) -> float:
    if not _integer(pairs) or pairs < 1:
        raise ValueError("pairs must be a positive integer")
    epsilon = _real(epsilon, "sequential TV allowance", strict=True)
    if epsilon >= 1:
        raise ValueError("sequential TV allowance must be less than one")
    if pairs == 1:
        return 0.
    # Round the gap upward so floating-point evaluation preserves the coupling bound.
    gap = log(graph.n * (pairs - 1) / epsilon) / min(neighborhood_rates(graph, rates))
    return nextafter(gap, float("inf"))


def _settings(config):
    graph_id = config.get("graph_id", config.get("primary_graph", "c4_unit"))
    graphs = benchmark_graphs()
    if graph_id not in graphs:
        raise ValueError(f"unknown benchmark graph: {graph_id!r}")
    graph, rates = graphs[graph_id]
    process = config.get("process", "dsp")
    if process not in ("dsp", "refresh"):
        raise ValueError("process must be dsp or refresh")
    pairs = config.get("pairs", config.get("primary_pairs", 512))
    if not _integer(pairs) or pairs < 1:
        raise ValueError("pairs must be a positive integer")
    tau = config.get("tau", config.get("primary_lag", reference_lag(graph, rates)))
    tau = _real(REFERENCE_LAG if tau == "log(4/3)" else tau, "tau", strict=True)
    return graph_id, graph, rates, process, int(pairs), tau


def _generator(seed):
    if hasattr(seed, "exponential"):
        return seed  # Also accepts deterministic clocks for exact fixture tests.
    return np.random.default_rng(seed)


def _streams(seed):
    if isinstance(seed, tuple):
        if len(seed) != 2:
            raise ValueError("seed tuple must contain stationary and increment seed streams")
        stationary, increments = seed
    else:
        sequence = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
        # Reconstruct the parent so calling this API twice with the same SeedSequence replays it.
        parent = np.random.SeedSequence(sequence.entropy, spawn_key=sequence.spawn_key,
                                        pool_size=sequence.pool_size)
        stationary, increments = parent.spawn(2)
    return _generator(stationary), _generator(increments)


def _oracle(graph_id, graph, rates, process, pairs, tau, counts, *, sequential=False):
    gaps = pairs - 1 if sequential else 0
    return {
        "graph_id": graph_id, "edges": graph.edges, "rates": rates, "process": process,
        "sampling_design": "sequential" if sequential else "independent",
        "tau": tau, "generated_pairs": pairs, "gap_transitions": gaps,
        "transition_draws": pairs + gaps, "stationary_starts": 1 if sequential else pairs,
        "age_vectors": counts.age_vectors, "age_redraws": counts.age_redraws,
        "refresh_replacements": counts.refresh_replacements,
        "refresh_rate": median(neighborhood_rates(graph, rates)) if process == "refresh" else None,
    }


def generate_pairs(config, seed):
    """Return independent length-two episodes and their separate oracle metadata."""
    graph_id, graph, rates, process, pairs, tau = _settings(config)
    stationary, increments = _streams(seed)
    sampler = AgeSampler(graph, rates)
    counts = SampleCounts()
    starts = sampler.stationary(stationary, size=pairs, counts=counts)
    if process == "dsp":
        ends = sampler._advance_batch(starts, tau, increments, counts)
    else:
        rate = median(neighborhood_rates(graph, rates))
        ends = sampler._refresh_batch(starts, tau, rate, increments, counts)
    observations = Observations(starts, ends, graph.n, tuple(range(graph.n)), tuple(range(pairs)),
                                np.zeros(pairs), np.full(pairs, tau))
    oracle = _oracle(graph_id, graph, rates, process, pairs, tau, counts)
    oracle["within_episode_duration"] = pairs * tau
    return observations, oracle


def generate_sequential_windows(config, seed):
    """Observe one stationary C4 trajectory across disjoint, TV-bounded windows."""
    graph_id, graph, rates, process, pairs, tau = _settings(config)
    if graph_id != "c4_unit":
        raise ValueError("the sequential bridge is fixed to c4_unit")
    epsilon = _real(config.get("sequential_tv_allowance", BRIDGE_EPSILON),
                    "sequential TV allowance", strict=True)
    if epsilon != BRIDGE_EPSILON:
        raise ValueError("the sequential bridge TV allowance is fixed at 1e-4")
    alpha = _real(config.get("alpha", .05), "alpha", minimum=epsilon, strict=True)
    if alpha > 1:
        raise ValueError("alpha must be at most one")
    gap = sequential_gap(graph, rates, pairs, epsilon)
    rate = median(neighborhood_rates(graph, rates))
    rates_closed = neighborhood_rates(graph, rates)
    join_bound = fsum(exp(-a * gap) for a in rates_closed) if process == "dsp" else exp(-rate * gap)
    tv_bound = (pairs - 1) * join_bound
    if tv_bound > epsilon:
        raise ArithmeticError("the sequential gap exceeds the fixed total variation allowance")
    stationary, increments = _streams(seed)
    sampler = AgeSampler(graph, rates)
    counts = SampleCounts()

    def advance(state, duration):
        if process == "dsp":
            return sampler._advance_scalar(state, duration, increments, counts)
        return sampler._refresh_scalar(state, duration, rate, increments, counts)

    starts = np.empty(pairs, dtype=np.uint64)
    ends = np.empty_like(starts)
    state = sampler.stationary(stationary, counts=counts)
    for index in range(pairs):
        starts[index] = state
        state = advance(state, tau)
        ends[index] = state
        if index < pairs - 1:
            state = advance(state, gap)
    start_times = np.arange(pairs) * (tau + gap)
    end_times = start_times + tau
    observations = Observations(starts, ends, graph.n, tuple(range(graph.n)), tuple(range(pairs)),
                                start_times, end_times)
    oracle = _oracle(graph_id, graph, rates, process, pairs, tau, counts, sequential=True)
    oracle.update(gap=gap, horizon=float(end_times[-1]), tv_bound=tv_bound,
                  tv_allowance=epsilon, cutoff=alpha - epsilon)
    return observations, oracle
