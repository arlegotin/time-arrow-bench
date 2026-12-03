"""Observe and score paired acquisition schedules on stationary C4 trajectories."""

from dataclasses import dataclass
from math import floor
from numbers import Integral

import numpy as np
from scipy.linalg import expm

from time_arrow_challenge.exact import exact_joint, overlap_scores
from time_arrow_challenge.external import score_count_tables
from time_arrow_challenge.models import benchmark_graphs
from time_arrow_challenge.simulate import REFERENCE_LAG, sequential_gap


C4_UNIT = benchmark_graphs()["c4_unit"]
BINNING_CHUNK = 64


@dataclass(frozen=True)
class Schedule:
    tau: float
    horizon: float
    times: np.ndarray
    sparse: np.ndarray
    dense: np.ndarray


def make_schedule(sparse_pairs: int) -> Schedule:
    """Index both schedules into the sorted union of their pair endpoints."""
    tau = REFERENCE_LAG
    gap = sequential_gap(*C4_UNIT, sparse_pairs)
    sparse_starts = np.arange(sparse_pairs) * (tau + gap)
    sparse_ends = sparse_starts + tau
    horizon = float(sparse_ends[-1])

    step = tau / 2
    dense_start_steps = floor((horizon - tau) / step)
    margin = (horizon - tau - dense_start_steps * step) / 2
    dense_times = margin + np.arange(dense_start_steps + 3) * step
    sparse_pairs_at_times = np.column_stack((sparse_starts, sparse_ends))
    dense_pairs_at_times = np.column_stack((dense_times[:-2], dense_times[2:]))
    return index_schedule(tau, horizon, sparse_pairs_at_times, dense_pairs_at_times)


def index_schedule(tau, horizon, sparse_pair_times, dense_pair_times) -> Schedule:
    """Assign one snapshot index to each distinct time in the two schedules."""
    pair_times = np.concatenate((sparse_pair_times, dense_pair_times))
    times, indices = np.unique(pair_times, return_inverse=True)
    sparse, dense = np.split(indices.reshape(-1, 2), [len(sparse_pair_times)])
    return Schedule(tau, horizon, times, sparse, dense)


def simulate_tables(schedule: Schedule, process: str, replicates: int,
                    rng: np.random.Generator) -> np.ndarray:
    """Sample both schedules from one trajectory per replicate, in sparse, dense order."""
    _, stationary, generator, _ = exact_joint(*C4_UNIT, schedule.tau, process=process)
    return simulate_generator_tables(schedule, stationary, generator, replicates, rng)


def simulate_generator_tables(schedule: Schedule, stationary: np.ndarray, generator: np.ndarray,
                              replicates: int, rng: np.random.Generator) -> np.ndarray:
    """Bin both schedules' pairs from each trajectory of the specified stationary CTMC."""
    if isinstance(replicates, bool) or not isinstance(replicates, Integral) or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    width = len(stationary)

    durations, transition_indices = np.unique(np.diff(schedule.times), return_inverse=True)
    cumulative = expm(durations[:, None, None] * generator)
    # Remove roundoff before forming the row-wise categorical CDFs.
    cumulative = np.cumsum(np.maximum(cumulative, 0), axis=-1)
    cumulative /= cumulative[..., -1:]

    states = np.empty((len(schedule.times), replicates), dtype=np.uint8)
    states[0] = rng.choice(width, size=replicates, p=stationary)
    for time_index, transition_index in enumerate(transition_indices, start=1):
        cdf = cumulative[transition_index, states[time_index - 1], :-1]
        states[time_index] = np.count_nonzero(rng.random(replicates)[:, None] >= cdf, axis=1)

    tables = np.empty((replicates, 2, width, width), dtype=np.int64)
    for start in range(0, replicates, BINNING_CHUNK):
        stop = min(start + BINNING_CHUNK, replicates)
        batch = states[:, start:stop]
        bins_per_table = width**2
        offsets = np.arange(stop - start, dtype=np.int64) * bins_per_table
        for index, pairs in enumerate((schedule.sparse, schedule.dense)):
            pair_ids = batch[pairs[:, 0]] * width + batch[pairs[:, 1]]
            keys = (pair_ids + offsets).ravel()
            counts = np.bincount(keys, minlength=(stop - start) * bins_per_table)
            tables[start:stop, index] = counts.reshape(-1, width, width)
    return tables


def score_tables(tables: np.ndarray) -> np.ndarray:
    """Return absolute overlap, Bowker and official detailed-balance scores."""
    masks, _, _, _ = exact_joint(*C4_UNIT, REFERENCE_LAG)
    width = len(masks)
    tables = np.asarray(tables)
    if tables.ndim != 4 or tables.shape[1:] != (2, width, width):
        raise ValueError(f"expected tables of shape (replicates, 2, {width}, {width})")
    detailed_balance = score_count_tables(tables.reshape(-1, width, width)).reshape(tables.shape[:2])

    overlap = np.abs((tables * overlap_scores(masks)).sum(axis=(-2, -1)))
    rows, cols = np.triu_indices(width, k=1)
    forward = tables[..., rows, cols].astype(float)
    reverse = tables[..., cols, rows]
    totals = forward + reverse
    bowker = np.divide(np.square(forward - reverse), totals,
                       out=np.zeros_like(totals), where=totals > 0).sum(axis=-1)
    return np.stack((overlap, bowker, detailed_balance), axis=-1)
