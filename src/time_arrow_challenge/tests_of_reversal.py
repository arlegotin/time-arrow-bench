"""Five tests on independent, ordered pairs under one conditional experiment."""

from dataclasses import dataclass, field
from itertools import combinations
from numbers import Integral
from time import perf_counter_ns
from typing import Callable

import numpy as np
from scipy.stats import binom

from . import external
from .exact import overlap_scores
from .simulate import Observations


METHOD_VERSIONS = {
    "overlap": "1",
    "bowker": "1",
    "detailed_balance": "irreversibility-1.4.0+conditional-1",
    "two_bit": "1",
    "count_bowker": "1",
}
TIE_FACTOR = 32 * np.finfo(np.float64).eps
MAX_CHUNK = 128


@dataclass(frozen=True)
class MethodResult:
    method: str
    version: str
    status: str
    statistic: int | float
    p: float
    cutoff: float
    rejected: bool
    signed_mean: float | None
    diagnostics: dict
    costs: dict[str, int]


def _encode(observations):
    masks = np.column_stack((observations.start_masks, observations.end_masks))
    alphabet, indices = np.unique(masks, return_inverse=True)
    pairs = indices.reshape(-1, 2)
    width = len(alphabet)
    table = np.bincount(pairs[:, 0] * width + pairs[:, 1], minlength=width**2).reshape(width, width)
    if table.sum() != len(observations):
        raise ArithmeticError("observed table failed to preserve the pair count")
    return alphabet, table, pairs


def encode_counts(observations: Observations) -> tuple[np.ndarray, np.ndarray]:
    """Return the sorted mask alphabet and the count table of within-episode pairs."""
    alphabet, table, _ = _encode(observations)
    return alphabet, table


def reverse_observations(observations: Observations, *, sequential=False) -> Observations:
    """Swap endpoints in local slots, or reflect and reindex an entire trajectory."""
    if sequential:
        start = observations.start_times[0]
        end = observations.end_times[-1]
        return Observations(
            observations.end_masks[::-1], observations.start_masks[::-1], observations.n,
            observations.channel_order, observations.ids,
            start + (end - observations.end_times[::-1]),
            start + (end - observations.start_times[::-1]),
        )
    return Observations(
        observations.end_masks, observations.start_masks, observations.n,
        observations.channel_order, observations.ids, observations.start_times, observations.end_times,
    )


@dataclass(frozen=True)
class _CountProjection:
    sizes: np.ndarray
    bins: tuple[tuple[int, int, np.ndarray, np.ndarray], ...]

    @classmethod
    def from_masks(cls, masks):
        sizes, codes = np.unique(np.bitwise_count(masks), return_inverse=True)
        members = [np.flatnonzero(codes == i) for i in range(len(sizes))]
        bins = tuple((i, j, rows[:, None], cols)
                     for i, rows in enumerate(members) for j, cols in enumerate(members))
        return cls(sizes, bins)

    def apply(self, tables):
        width = len(self.sizes)
        projected = np.empty((len(tables), width, width), dtype=tables.dtype)
        for i, j, rows, cols in self.bins:
            projected[:, i, j] = tables[:, rows, cols].sum(axis=(1, 2))
        return projected


def project_count_tables(masks: np.ndarray, tables: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate a batch of tables by the number of active channels at each endpoint."""
    projection = _CountProjection.from_masks(masks)
    return projection.sizes, projection.apply(tables)


def _upper_edges(table):
    rows, cols = np.triu_indices(len(table), k=1)
    totals = table[rows, cols] + table[cols, rows]
    return rows, cols, totals


def conditional_tables(table: np.ndarray, B: int, seed, *, chunk_size=MAX_CHUNK):
    """Yield null tables from independent binomial splits of the occupied edges."""
    _validate_draw_settings(B, chunk_size)
    generator = np.random.default_rng(seed)
    rows, cols, totals = _upper_edges(table)
    occupied = totals > 0
    rows, cols, totals = rows[occupied], cols[occupied], totals[occupied]
    diagonal = np.diag(table)
    pair_count = table.sum()
    slots = np.arange(len(table))
    for offset in range(0, B, chunk_size):
        batch_size = min(chunk_size, B - offset)
        splits = generator.binomial(totals, .5, size=(batch_size, len(totals)))
        chunk = np.zeros((batch_size, *table.shape), dtype=table.dtype)
        chunk[:, slots, slots] = diagonal
        chunk[:, rows, cols] = splits
        chunk[:, cols, rows] = totals - splits
        if not np.all(chunk.sum(axis=(1, 2)) == pair_count):
            raise ArithmeticError("conditional table failed to preserve the pair count")
        yield chunk


def _validate_draw_settings(B, chunk_size):
    if isinstance(B, bool) or not isinstance(B, Integral) or B < 1:
        raise ValueError("B must be a positive integer")
    if (isinstance(chunk_size, bool) or not isinstance(chunk_size, Integral)
            or not 1 <= chunk_size <= MAX_CHUNK):
        raise ValueError(f"chunk_size must be an integer from 1 to {MAX_CHUNK}")


def at_least_as_extreme(draws, observed):
    """Include near-ties for floats and compare integer statistics exactly."""
    if np.issubdtype(draws.dtype, np.integer):
        return draws >= observed
    tolerance = TIE_FACTOR * np.maximum(np.maximum(1, abs(observed)), np.abs(draws))
    return draws >= observed - tolerance


def _sign_p(positive, negative):
    if not (positive or negative):
        return 1.
    p = 2 * binom.cdf(min(positive, negative), positive + negative, .5)
    return float(np.clip(p, np.nextafter(0., 1.), 1.))


@dataclass
class _Statistic:
    observed: int | float
    p: float = 1.
    null_scores: Callable | None = None
    signed_mean: float | None = None
    diagnostics: dict = field(default_factory=dict)
    extreme: int = 0
    draws: int = 0
    setup_ns: int = 0
    null_statistic_ns: int = 0


def _overlap(observations):
    x, y = observations.start_masks, observations.end_masks
    sizes_x = np.bitwise_count(x).astype(np.int64)
    sizes_y = np.bitwise_count(y).astype(np.int64)
    scores = (sizes_x - sizes_y) * np.bitwise_count(x & y)
    total = int(scores.sum())
    positive, negative = int(np.count_nonzero(scores > 0)), int(np.count_nonzero(scores < 0))
    magnitudes = np.unique(np.abs(scores[scores != 0]))
    weighted = len(magnitudes) > 1
    return _Statistic(
        abs(total), p=1. if weighted else _sign_p(positive, negative),
        signed_mean=total / len(observations),
        diagnostics={"calibration": "conditional_monte_carlo" if weighted else "exact_sign",
                     "positive": positive, "negative": negative,
                     "nonzero_magnitudes": magnitudes.tolist()},
    ), weighted


def _bowker(table):
    rows, cols, totals = _upper_edges(table)
    repeated = totals > 1
    singletons = int(np.count_nonzero(totals == 1))
    zeros = int(np.count_nonzero(totals == 0))
    rows, cols, totals = rows[repeated], cols[repeated], totals[repeated]

    def scores(tables):
        imbalances = tables[:, rows, cols].astype(np.float64) - tables[:, cols, rows]
        return singletons + (np.square(imbalances) / totals).sum(axis=1)

    return _Statistic(
        float(scores(table[None])[0]),
        null_scores=scores if len(totals) else None,
        diagnostics={"calibration": "conditional_monte_carlo" if len(totals) else "constant",
                     "singleton_edges": singletons, "zero_edges": zeros},
    )


def _count_bowker(alphabet, table):
    projection = _CountProjection.from_masks(alphabet)
    projected = projection.apply(table[None])[0]
    if projected.sum() != table.sum():
        raise ArithmeticError("count projection failed to preserve the pair count")
    result = _bowker(projected)
    result.diagnostics["count_alphabet"] = projection.sizes.tolist()
    if len(projection.sizes) <= 2:
        if len(projection.sizes) == 2:
            result.p = _sign_p(int(projected[0, 1]), int(projected[1, 0]))
        result.null_scores = None
        result.diagnostics["calibration"] = "exact_sign"
    elif result.null_scores is not None:
        score = result.null_scores
        result.null_scores = lambda tables: score(projection.apply(tables))
    return result


def _two_bit(observations):
    x, y = observations.x0, observations.x1
    records = []
    for u, v in combinations(range(observations.n), 2):
        contrasts = x[:, u] * y[:, v] - x[:, v] * y[:, u]
        positive = int(np.count_nonzero(contrasts > 0))
        negative = int(np.count_nonzero(contrasts < 0))
        total = positive - negative
        records.append({
            "channels": [observations.channel_order[u], observations.channel_order[v]],
            "positive": positive, "negative": negative, "signed_sum": total,
            "signed_mean": total / len(observations), "p": _sign_p(positive, negative),
        })
    statistic = max((abs(row["signed_sum"]) for row in records), default=0)
    p = min(1., len(records) * min(row["p"] for row in records)) if records else 1.
    return _Statistic(statistic, p=p, diagnostics={"calibration": "bonferroni_exact_sign", "pairs": records})


def _detailed_balance(table, encoded_pairs):
    paths = list(encoded_pairs)
    start = perf_counter_ns()
    official = external.official_score(paths)
    official_ns = perf_counter_ns() - start
    start = perf_counter_ns()
    adapted = float(external.score_count_tables(table[None])[0])
    adapter_ns = perf_counter_ns() - start
    difference = external.check_equivalence(official, adapted)
    incoming_empty = table.sum(axis=0) == 0
    outgoing_empty = table.sum(axis=1) == 0
    _, _, totals = _upper_edges(table)
    randomizable = bool(np.any(totals))
    return _Statistic(
        adapted, null_scores=external.score_count_tables if randomizable else None,
        diagnostics={"calibration": "conditional_monte_carlo" if randomizable else "constant",
                     "official_score": official, "adapter_score": adapted, "adapter_minus_official": difference,
                     "empty_incoming": int(incoming_empty.sum()), "empty_outgoing": int(outgoing_empty.sum()),
                     "empty_either": int(np.count_nonzero(incoming_empty | outgoing_empty)),
                     "tie_factor": TIE_FACTOR, "official_ns": official_ns, "adapter_ns": adapter_ns},
    )


def score_dataset(observations: Observations, alpha, B, seed, *, chunk_size=MAX_CHUNK,
                  accounting=None, methods=None) -> list[MethodResult]:
    """Score the selected methods with shared draws and increment a caller's ledger counters."""
    if not isinstance(observations, Observations):
        raise TypeError("score_dataset requires an Observations value")
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    _validate_draw_settings(B, chunk_size)
    selected = tuple(METHOD_VERSIONS if methods is None else methods)
    if not selected or len(set(selected)) != len(selected) or set(selected) - METHOD_VERSIONS.keys():
        raise ValueError("methods must be a nonempty sequence of distinct method IDs")
    if accounting is not None:
        accounting["scored_datasets"] = accounting.get("scored_datasets", 0) + 1

    fitted = {}
    weighted = False
    if "overlap" in selected:
        start = perf_counter_ns()
        fitted["overlap"], weighted = _overlap(observations)
        fitted["overlap"].setup_ns = perf_counter_ns() - start

    full_methods = {"bowker", "detailed_balance", "count_bowker"}
    shared_setup_ns = 0
    if weighted or full_methods.intersection(selected):
        start = perf_counter_ns()
        alphabet, table, encoded_pairs = _encode(observations)
        shared_setup_ns = perf_counter_ns() - start
    if weighted:
        start = perf_counter_ns()
        weights = overlap_scores(alphabet)
        fitted["overlap"].null_scores = lambda tables: np.abs((tables * weights).sum(axis=(1, 2)))
        fitted["overlap"].setup_ns += perf_counter_ns() - start

    for name in selected:
        start = perf_counter_ns()
        match name:
            case "overlap":
                continue
            case "bowker":
                fitted[name] = _bowker(table)
            case "count_bowker":
                fitted[name] = _count_bowker(alphabet, table)
            case "two_bit":
                fitted[name] = _two_bit(observations)
            case "detailed_balance":
                fitted[name] = _detailed_balance(table, encoded_pairs)
        fitted[name].setup_ns = perf_counter_ns() - start

    randomized = [result for result in fitted.values() if result.null_scores is not None]
    shared_draws = shared_draw_ns = 0
    if randomized:
        chunks = iter(conditional_tables(table, B, seed, chunk_size=chunk_size))
        while True:
            start = perf_counter_ns()
            chunk = next(chunks, None)
            shared_draw_ns += perf_counter_ns() - start
            if chunk is None:
                break
            shared_draws += len(chunk)
            if accounting is not None:
                accounting["null_tables"] = accounting.get("null_tables", 0) + len(chunk)
            for result in randomized:
                start = perf_counter_ns()
                scores = result.null_scores(chunk)
                result.extreme += int(np.count_nonzero(at_least_as_extreme(scores, result.observed)))
                result.draws += len(chunk)
                result.null_statistic_ns += perf_counter_ns() - start
        if shared_draws != B:
            raise ArithmeticError(f"expected {B} shared null tables, received {shared_draws}")

    results = []
    for name in selected:
        result = fitted[name]
        p = (1 + result.extreme) / (1 + B) if result.draws else result.p
        rejected = p <= alpha
        setup_charge = shared_setup_ns if name in full_methods or (name == "overlap" and weighted) else 0
        shared_draw_charge = shared_draw_ns if result.draws else 0
        costs = {"method_setup_ns": result.setup_ns, "observed_count_setup_ns": setup_charge,
                 "shared_rng_ns": shared_draw_charge, "null_statistic_ns": result.null_statistic_ns,
                 "charged_ns": result.setup_ns + setup_charge + shared_draw_charge + result.null_statistic_ns}
        diagnostics = result.diagnostics | {"null_tables": result.draws, "shared_null_tables": shared_draws,
                                            "requested_B": int(B)}
        if name == "overlap":
            diagnostics["wrong_sign_detection"] = bool(rejected and result.signed_mean > 0)
        results.append(MethodResult(name, METHOD_VERSIONS[name], "passed", result.observed, p,
                                    float(alpha), bool(rejected), result.signed_mean, diagnostics, costs))
    return results
