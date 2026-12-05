import numpy as np
import pytest
from scipy.integrate import quad

from time_arrow_challenge import circular


def fourier(angle, dh):
    n = np.arange(1, 150)
    return (1 + 2 * np.sum(np.exp(-dh*n**2) * np.cos(n*angle))) / (2*np.pi)


@pytest.mark.parametrize("h", [3, 18, 34, 158])
def test_wrapped_kernel_matches_fourier_and_integrates_to_one(h):
    dh = h / 15
    grid = np.linspace(-np.pi, np.pi, 137)
    density = np.exp(circular.wrapped_log_density(grid, dh))
    np.testing.assert_allclose(density, [fourier(x, dh) for x in grid], atol=1e-12)
    total, _ = quad(lambda x: np.exp(circular.wrapped_log_density(x, dh)), -np.pi, np.pi)
    assert total == pytest.approx(1, abs=1e-12)


def test_likelihood_uses_elapsed_times_and_changes_sign_under_both_reflections():
    t = np.array([3, 6, 40, 58, 216])
    phase = np.array([1.2, 1.65, 1.5, 1.3, 2.2])
    w, d = .10/3, .2/3
    expected = sum(np.log(fourier(delta-w*h, d*h)/fourier(delta+w*h, d*h))
                   for delta, h in zip(np.diff(phase), np.diff(t)))
    score = circular.direction_log_lr(phase, t, w, d)
    assert score == pytest.approx(expected, abs=1e-10)
    assert circular.direction_log_lr(phase[::-1], -t[::-1], w, d) == pytest.approx(-score)
    assert circular.direction_log_lr(-phase, t, w, d) == pytest.approx(-score)
    assert circular.direction_log_lr(phase+2.7, t, w, d) == pytest.approx(score)
    assert abs(circular.direction_log_lr([1, 2], [0, 1000], w, d)) < 1e-12


def test_half_turn_zero_and_off_alias_moment():
    assert circular.mean_signed_sine(3, 0, 1/15) == 0
    assert circular.mean_signed_sine(3, np.pi/3, 1/15) == 0
    assert circular.mean_signed_sine(34, np.pi/3, 1/15) == pytest.approx(
        -np.sqrt(3)/2*np.exp(-34/15))
    phi = [.3, 2.1, 1.2]
    assert circular.direction_log_lr(phi, [0, 18, 36], np.pi/3, 1/15) == 0
    assert abs(circular.direction_log_lr(phi, [0, 3, 37], np.pi/3, 1/15)) > .01


def test_uniform_start_and_reflection_coupling():
    t = [2, 5, 39]
    omega, diff = .17, .24
    rng = np.random.default_rng(16)
    initial = rng.uniform(0, 2*np.pi)
    noise = rng.normal(size=2)
    increments = omega*np.diff(t) + np.sqrt(2*diff*np.diff(t))*noise
    phi = circular.simulate_phase(t, omega, diff, np.random.default_rng(16))
    expected = np.r_[initial, initial+np.cumsum(increments)] % (2*np.pi)
    np.testing.assert_allclose(phi, expected)
    # (-initial mod tau, -noise) has the same joint driving law.
    reflected = np.r_[-initial, -initial+np.cumsum(-increments)]
    np.testing.assert_allclose(np.cos(phi), np.cos(reflected))


def test_quantization_uses_left_closed_bins_and_periodic_origin():
    edge = np.pi/2
    angles = np.array([0, np.nextafter(edge, 0), edge, 2*np.pi, -edge])
    assert circular.phase_sectors(angles, 4).tolist() == [0, 0, 1, 0, 3]
    assert circular.phase_sectors([edge, np.pi], 4, origin=edge).tolist() == [0, 1]


@pytest.mark.parametrize("times,diffusion", [([0, 0], 1), ([1, 0], 1), ([0, 1], 0)])
def test_invalid_time_or_diffusion_rejected(times, diffusion):
    with pytest.raises(ValueError):
        circular.simulate_phase(times, .2, diffusion, np.random.default_rng(1))
    with pytest.raises(ValueError):
        circular.direction_log_lr([1, 2], times, .2, diffusion)


def test_self_reversing_coarse_path_has_exact_zero_oracle_credit():
    # Coarse sensitivity commonly produces exact cancellations among nonzero contributions.
    half = np.pi/2*np.array([0, 3, 0, 1, 0, 2, 1, 3, 2, 1, 0, 3, 2, 0, 1, 2])
    path = np.r_[half, half[::-1]]
    times = (np.arange(16)[:, None]*37 + [0, 3]).ravel()
    assert circular.direction_log_lr(path, times, .1/3, 1/15) == 0
