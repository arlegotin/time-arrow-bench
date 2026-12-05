"""Frozen 32-reading schedules, orientation scores, and whole-path reversal tests."""

import itertools

import numpy as np

from .circular import oriented_increment, oriented_sum, phase_sectors


def phase_schedule(name):
    """Return exact relative frames and pairs of indices into the retained 32 readings."""
    if name == "sparse":
        runs = np.arange(16)[:, None]*925 + np.array([0, 75])
    elif name == "burst":
        runs = np.arange(4)[:, None]*4475 + np.arange(8)*75
    elif name == "regular":
        runs = (np.arange(32)*450)[None, :]
    else:
        raise ValueError(f"unknown schedule {name!r}")
    idx = np.arange(32).reshape(runs.shape)
    pairs = np.stack([idx[:, :-1], idx[:, 1:]], axis=-1).reshape(-1, 2)
    return runs.ravel(), pairs


def signed_sine(phase, pairs):
    """Mean signed sine on declared pairs; increasing phase is positive."""
    phase, pairs = np.asarray(phase), np.asarray(pairs)
    steps = oriented_increment(phase[..., pairs[:, 1]]-phase[..., pairs[:, 0]])
    return oriented_sum(np.sin(steps)) / len(pairs)


def principal_current(phase):
    """Sum principal increments over successive reads, including long gaps."""
    return oriented_sum(oriented_increment(np.diff(phase, axis=-1)))


def sector_current(phase, origin=0.0):
    """Positive-neighbor count minus negative-neighbor count on eight uniform sectors."""
    steps = np.diff(phase_sectors(phase, 8, origin), axis=-1) % 8
    return (steps == 1).sum(axis=-1) - (steps == 7).sum(axis=-1)


def transition_tables(phase, pairs):
    """Eight-sector oriented tables, one per path, using just the declared pairs."""
    sectors, pairs = phase_sectors(phase), np.asarray(pairs)
    edges = 8*sectors[..., pairs[:, 0]] + sectors[..., pairs[:, 1]]
    flat = edges.reshape(-1, len(pairs))
    row_ids = np.arange(len(flat))[:, None]
    counts = np.bincount((flat+64*row_ids).ravel(), minlength=len(flat)*64)
    return counts.reshape(*sectors.shape[:-1], 8, 8)


_FLIPS = np.array(list(itertools.product([-1., 1.], repeat=8)))
_EDGE_I, _EDGE_J = np.triu_indices(8, k=1)


def _tail(scores):
    """The all-forward mask is last. Include floating-point ties symmetrically."""
    tolerance = 64*np.finfo(float).eps*np.max(scores, axis=-1, keepdims=True)
    return np.mean(scores >= scores[..., -1:]-tolerance, axis=-1)


def additive_flip_pvalue(path_scores):
    """Two-sided test over all 256 whole-path orientations in a group of eight."""
    return _tail(np.abs(np.asarray(path_scores) @ _FLIPS.T))


def bowker_flip_pvalue(tables):
    """Transpose each whole path table. Undirected edge totals stay fixed under flips."""
    tables = np.asarray(tables)
    forward = tables[..., _EDGE_I, _EDGE_J]
    reverse = tables[..., _EDGE_J, _EDGE_I]
    totals = (forward+reverse).sum(axis=-2)
    differences = _FLIPS @ (forward-reverse)
    safe_totals = np.where(totals > 0, totals, 1)
    scores = (np.square(differences) / safe_totals[..., None, :]).sum(axis=-1)
    return _tail(scores)
