"""Public API boundary for the official detailed-balance statistic."""

import numpy as np


def official_score(paths: list[np.ndarray]) -> float:
    """Score separate two-snapshot episodes using official unconditional JSD."""
    if not isinstance(paths, list) or any(
        not isinstance(path, np.ndarray)
        or path.shape != (2,)
        or path.dtype.kind not in "iu"
        or (path < 0).any()
        for path in paths
    ):
        raise ValueError("expected a list of two-element arrays of nonnegative integer IDs")
    from irreversibility.DiscreteMetrics.DetBalance import GetStatistic

    return float(GetStatistic(paths, conditional=False))


def score_count_tables(tables: np.ndarray) -> np.ndarray:
    """Score each square count table with the official empty-direction convention."""
    from scipy.special import rel_entr

    tables = np.asarray(tables)
    if (tables.ndim != 3 or tables.shape[1] != tables.shape[2]
            or tables.dtype.kind not in "iu" or np.any(tables < 0)):
        raise ValueError("expected a batch of square nonnegative integer count tables")

    outgoing = np.ascontiguousarray(tables, dtype=np.float64)
    incoming = np.ascontiguousarray(outgoing.swapaxes(1, 2))
    rows = outgoing.sum(axis=2, keepdims=True)
    columns = incoming.sum(axis=2, keepdims=True)
    p = np.divide(outgoing, rows, out=np.zeros_like(outgoing), where=rows != 0)
    q = np.divide(incoming, columns, out=np.zeros_like(incoming), where=columns != 0)
    midpoint = (p + q) / 2
    divergence = (rel_entr(p, midpoint) + rel_entr(q, midpoint)).sum(axis=2) / 2
    weight = (rows + columns)[..., 0]
    active = (rows[..., 0] > 0) & (columns[..., 0] > 0)
    return (np.where(active, weight * divergence, 0)).sum(axis=1)


ADAPTER_RTOL = 1e-11


def check_equivalence(official: float, adapted: float) -> float:
    """Validate a paired score and return its signed adapter-minus-official error."""
    difference = adapted - official
    if not np.isfinite(difference) or abs(difference) > ADAPTER_RTOL * max(1, abs(official)):
        raise ArithmeticError(f"detailed-balance scores differ: official={official}, adapter={adapted}")
    return difference
