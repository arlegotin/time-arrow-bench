"""Chronological orientation scores for uninterrupted windows of 16-cell masks."""

import numpy as np


N_CELLS = 16
N_COUNTS = N_CELLS + 1
TIE_TOLERANCE = 1e-10


def _masks(windows):
    values = np.asarray(windows)
    if values.ndim != 2 or not all(values.shape):
        raise ValueError("expected a nonempty 2-D matrix of equally long windows")
    if values.dtype != np.uint16:
        if values.dtype.kind not in "iu" or values.min() < 0 or values.max() > 65535:
            raise ValueError("each mask must be an integer in [0, 65535]")
        values = values.astype(np.uint16)
    return values


def _counts_and_overlap(windows):
    masks = _masks(windows)
    counts = np.bitwise_count(masks).astype(np.int64)
    overlap = np.bitwise_count(masks[:, :-1] & masks[:, 1:])
    return counts, overlap


def _histogram(*coordinates, weights=None):
    shape = (N_COUNTS,) * len(coordinates)
    index = np.ravel_multi_index(coordinates, shape)
    return np.bincount(index.ravel(), weights=weights, minlength=N_COUNTS ** len(shape)).reshape(shape)


def fit(windows):
    """Fit count-pair, count-triplet and count-pair-plus-overlap log odds."""
    counts, overlap = _counts_and_overlap(windows)
    first, second = counts[:, :-1], counts[:, 1:]
    events = _histogram(first, second, overlap)
    pairs = events.sum(axis=2)
    triplets = _histogram(counts[:, :-2], counts[:, 1:-1], counts[:, 2:])
    log_pair = np.log(pairs + 0.5)
    log_triplet = np.log(triplets + 0.5)
    count2 = log_pair - log_pair.T
    count3 = log_triplet - log_triplet.transpose(2, 1, 0)

    # Pool the two orders to form the prior for identity overlap at fixed counts.
    a, b, o = np.ogrid[:N_COUNTS, :N_COUNTS, :N_COUNTS]
    feasible = (o >= a + b - N_CELLS) & (o <= np.minimum(a, b))
    pooled = events + events.transpose(1, 0, 2) + feasible
    prior = pooled / pooled.sum(axis=2, keepdims=True)
    conditional = (events + 16 * prior) / (pairs[:, :, None] + 16)
    log_conditional = np.log(conditional, where=feasible, out=np.zeros_like(prior))
    identity_odds = log_conditional - log_conditional.transpose(1, 0, 2)
    return {"count2": count2, "count3": count3, "joint": count2[:, :, None] + identity_odds}


def _window_sum(values):
    # Pair terms at opposite ends so reversal also negates the floating sums exactly.
    length = values.shape[1]
    half = length // 2
    ends = values[:, :half] + values[:, ::-1][:, :half]
    result = ends.sum(axis=1)
    if length % 2:
        result += values[:, half]
    if result.dtype.kind == "f":
        result[np.abs(result) < TIE_TOLERANCE] = 0.0
    return result


def score(windows, model):
    """Return one signed value per window. Pool residual means across this recording."""
    counts, overlap = _counts_and_overlap(windows)
    a, b = counts[:, :-1], counts[:, 1:]
    difference = a - b
    low, high = np.minimum(a, b), np.maximum(a, b)
    sizes = _histogram(low, high)
    totals = _histogram(low, high, weights=overlap.ravel())
    mean_overlap = np.divide(totals, sizes, where=sizes > 0, out=np.zeros_like(totals, dtype=float))
    return {
        "overlap": _window_sum(overlap * difference),
        "uniform_count": _window_sum(a * b * difference),
        "count2": _window_sum(model["count2"][a, b]),
        "count3": _window_sum(model["count3"][counts[:, :-2], counts[:, 1:-1], counts[:, 2:]]),
        "joint": _window_sum(model["joint"][a, b, overlap]),
        "residual": _window_sum((overlap - mean_overlap[low, high]) * difference),
    }


def shuffle_masks(windows, rng):
    """Uniformly reassign complete masks among bins of equal count within each window."""
    masks = _masks(windows)
    permuted = rng.permuted(masks, axis=1)
    # Match the randomized masks to their original occupancy strata.
    randomized_order = np.argsort(np.bitwise_count(permuted), axis=1, kind="stable")
    original_order = np.argsort(np.bitwise_count(masks), axis=1, kind="stable")
    result = np.empty_like(masks)
    np.put_along_axis(result, original_order, np.take_along_axis(permuted, randomized_order, axis=1), axis=1)
    return result


def diagnostics(windows):
    """Summarize activity, nonzero raw scores, and matched forward/reverse count support."""
    counts, overlap = _counts_and_overlap(windows)
    a, b = counts[:, :-1], counts[:, 1:]
    table = _histogram(a, b)
    unequal = a != b
    n_unequal = int(unequal.sum())
    both_directions = unequal & (table[b, a] > 0)
    informative = unequal & (overlap > 0)
    return {
        "both_direction_support": float(both_directions.sum() / n_unequal) if n_unequal else 0.0,
        "informative_transition_rate": float(informative.mean()) if informative.size else 0.0,
        "mean_active_count": float(counts.mean()),
    }
