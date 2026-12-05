"""Stationary homogeneous drift-diffusion on a circle; times in seconds, phase in radians."""

import math

import numpy as np


TAU = 2*np.pi


def _gaps(times, omega, diffusion):
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or not times.size or not np.isfinite(times).all():
        raise ValueError("times must be a nonempty finite vector")
    gaps = np.diff(times)
    if (gaps <= 0).any() or not (math.isfinite(omega) and math.isfinite(diffusion) and diffusion > 0):
        raise ValueError("times must increase strictly and diffusion must be positive and finite")
    return gaps


def simulate_phase(times, omega, diffusion, rng, *, size=()):
    """Sample independent stationary paths on their shared time grid (time is the last axis)."""
    gaps = _gaps(times, omega, diffusion)
    initial = rng.uniform(0, TAU, size=(*size, 1))
    increments = omega*gaps + np.sqrt(2*diffusion*gaps)*rng.normal(size=(*size, len(gaps)))
    return np.concatenate([initial, initial+np.cumsum(increments, axis=-1)], axis=-1) % TAU


def _alias(angle):
    nearest = np.rint(angle / np.pi)*np.pi
    return abs(angle-nearest) <= 2*np.spacing(abs(angle))


def mean_signed_sine(h, omega, diffusion):
    """First sine moment exp(-D h) sin(omega h), with exact zeros at integer half turns."""
    _gaps([0, h], omega, diffusion)
    angle = omega*h
    return 0.0 if _alias(angle) else math.exp(-diffusion*h)*math.sin(angle)


def wrapped_log_density(angle, dh):
    """Log wrapped-normal density with unwrapped variance 2 D h.

    For Dh < 1 sum images in log space. For Dh >= 1 use rapidly decaying
    Fourier harmonics. In either branch the omitted terms decay beyond exp(-45).
    """
    if not math.isfinite(dh) or dh <= 0:
        raise ValueError("Dh must be finite and positive")
    x = (np.asarray(angle) + np.pi) % TAU - np.pi
    if dh < 1:
        images = math.ceil((math.sqrt(180*dh)+np.pi)/TAU)
        log_sum = -(x*x)/(4*dh)
        for k in range(1, images+1):
            for shift in (-TAU*k, TAU*k):
                log_sum = np.logaddexp(log_sum, -(x+shift)**2/(4*dh))
        return log_sum - .5*math.log(4*np.pi*dh)
    density_adjustment = np.zeros_like(x)
    for k in range(1, math.ceil(math.sqrt(45/dh))+1):
        density_adjustment += 2*math.exp(-k*k*dh)*np.cos(k*x)
    return np.log1p(density_adjustment) - math.log(TAU)


def oriented_increment(delta):
    # Wrap unsigned magnitude first so reflecting a difference exactly negates the answer.
    magnitude = np.remainder(np.abs(delta), TAU)
    step = np.where(magnitude > np.pi, magnitude-TAU, magnitude)
    return np.sign(delta)*np.where(magnitude == np.pi, 0., step)


def oriented_sum(terms):
    """Sum current contributions, resolving machine-scale cancellation to zero."""
    total = terms.sum(axis=-1)
    bound = 8*np.finfo(float).eps*np.abs(terms).sum(axis=-1)
    return np.where(np.abs(total) <= bound, 0., total)[()]


def direction_log_lr(phase, times, omega, diffusion):
    """Log likelihood ratio of drift +omega to -omega at all elapsed gaps.

    Arrays with leading axes score batches of independent trajectories. Exact
    aliases contribute zero. A uniform stationary initial density cancels.
    """
    gaps = _gaps(times, omega, diffusion)
    phase = np.asarray(phase, dtype=float)
    if not phase.ndim or phase.shape[-1] != len(times) or not np.isfinite(phase).all():
        raise ValueError("a finite phase is required at every time")
    delta = oriented_increment(np.diff(phase, axis=-1))
    terms = np.zeros_like(delta)
    for h in np.unique(gaps):
        drift = omega*h
        if _alias(drift):
            continue
        indices = gaps == h
        step = np.abs(delta[..., indices])
        plus = wrapped_log_density(step-drift, diffusion*h)
        minus = wrapped_log_density(step+drift, diffusion*h)
        terms[..., indices] = np.sign(delta[..., indices])*(plus-minus)
    return oriented_sum(terms)


def phase_sectors(phase, bins=8, origin=0.0):
    """Left-closed uniform sectors, counting upward in the positive x direction."""
    if not isinstance(bins, (int, np.integer)) or bins < 1:
        raise ValueError("bins must be a positive integer")
    angle = np.asarray(phase)-origin
    if not np.isfinite(angle).all():
        raise ValueError("angles and bin origin must be finite")
    # A tiny negative angle may round up to TAU under floating remainder.
    return np.minimum(np.floor(np.remainder(angle, TAU)/(TAU/bins)).astype(int), bins-1)
