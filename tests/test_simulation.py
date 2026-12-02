from dataclasses import fields
from math import log, sqrt

import numpy as np
import pytest

from time_arrow_challenge.models import C4, P3


UNIT_C4 = (1,) * 4
TAU = log(4 / 3)


class Clocks:
    """Supply ages or waiting times while checking the requested sample shape."""

    def __init__(self, ages=(), vertices=(), uniforms=()):
        self.ages = iter(ages)
        self.vertices = iter(vertices)
        self.uniforms = iter(uniforms)

    def exponential(self, scale, size=None):
        value = np.asarray(next(self.ages), dtype=float)
        if size is not None:
            assert value.shape == size
        return value

    def choice(self, count, p):
        assert len(p) == count
        return next(self.vertices)

    def random(self, size=None):
        value = np.asarray(next(self.uniforms), dtype=float)
        if size is not None:
            assert value.shape == (size,)
        return value


def test_age_step_keeps_state_at_zero_or_when_no_clock_arrives():
    from time_arrow_challenge.simulate import advance_dsp

    assert advance_dsp(5, 0, C4, UNIT_C4, Clocks()) == 5
    assert advance_dsp(5, .25, C4, UNIT_C4, Clocks([[.25, .6, .3, .7]])) == 5


def test_age_step_erases_both_neighbors_simultaneously():
    from time_arrow_challenge.simulate import advance_dsp

    assert advance_dsp(5, .45, C4, UNIT_C4, Clocks([[.11, .05, .2, .8]])) == 2


def test_stationary_draw_uses_strict_local_minima():
    from time_arrow_challenge.simulate import stationary_draw

    assert stationary_draw(C4, UNIT_C4, Clocks([[.1, .5, .3, .9]])) == 5


@pytest.mark.parametrize("fail", [False, True])
def test_exact_age_ties_are_logged_and_redrawn_at_most_three_attempts(fail, caplog):
    from time_arrow_challenge.simulate import SampleCounts, stationary_draw

    tied = [.1, .2, .1, .4]  # Even a tie between nonadjacent vertices redraws the row.
    third = tied if fail else [.1, .2, .3, .4]
    counts = SampleCounts()
    clocks = Clocks([tied, tied, third])
    if fail:
        with pytest.raises(ArithmeticError, match="three"):
            stationary_draw(C4, UNIT_C4, clocks, counts=counts)
    else:
        assert stationary_draw(C4, UNIT_C4, clocks, counts=counts) == 1
    assert counts.age_redraws == (3 if fail else 2)
    assert len(caplog.records) == counts.age_redraws


def test_reference_applies_categorical_events_in_time_order_including_nulls():
    from time_arrow_challenge.simulate import SampleCounts, advance_dsp_reference

    counts = SampleCounts()
    clocks = Clocks([.1, .1, .1, 1.], [0, 1, 2])
    assert advance_dsp_reference(5, .4, C4, UNIT_C4, clocks, counts=counts) == 4
    assert counts.events == 3
    assert counts.null_events == 1


def test_refresh_zero_holds_and_positive_step_can_hold_or_replace():
    from time_arrow_challenge.simulate import advance_refresh

    assert advance_refresh(5, 0, 3, C4, UNIT_C4, Clocks()) == 5
    assert advance_refresh(5, .1, 3, C4, UNIT_C4, Clocks(uniforms=[.5])) == 5
    replacement = Clocks(ages=[[.8, .2, .9, .3]], uniforms=[.99])
    assert advance_refresh(5, .1, 3, C4, UNIT_C4, replacement) == 10


@pytest.mark.parametrize("state", [-1, 16, 3, 1., float("nan"), True])
def test_generator_rejects_bad_initial_masks(state):
    from time_arrow_challenge.simulate import advance_dsp

    with pytest.raises(ValueError):
        advance_dsp(state, 0, C4, UNIT_C4, Clocks())


@pytest.mark.parametrize("rates", [(1, 1), (0, 1, 1), (-1, 1, 1), (np.nan, 1, 1), (True, 1, 1)])
def test_generator_rejects_invalid_vertex_rates(rates):
    from time_arrow_challenge.simulate import advance_dsp

    with pytest.raises(ValueError):
        advance_dsp(1, 0, P3, rates, Clocks())


@pytest.mark.parametrize("rate", [0, np.nan, -1, True])
def test_generator_rejects_invalid_refresh_rate(rate):
    from time_arrow_challenge.simulate import advance_refresh

    with pytest.raises(ValueError):
        advance_refresh(1, 0, rate, P3, (1,) * 3, Clocks())


@pytest.mark.parametrize("delta", [-1, np.inf, np.nan, True])
def test_generator_rejects_invalid_time_increment(delta):
    from time_arrow_challenge.simulate import advance_dsp_reference

    with pytest.raises(ValueError):
        advance_dsp_reference(1, delta, P3, (1,) * 3, Clocks())


def test_observation_binary_round_trip_and_model_blind_interface():
    from time_arrow_challenge.simulate import Observations

    obs = Observations.from_binary([[0, 1, 0], [1, 0, 1]], [[1, 1, 0], [1, 0, 0]],
                                   ("a", "b", "c"), (7, 8), [0, 0], [.2, .2])
    np.testing.assert_array_equal(obs.start_masks, [2, 5])
    np.testing.assert_array_equal(obs.end_masks, [3, 1])
    np.testing.assert_array_equal(obs.x0, [[0, 1, 0], [1, 0, 1]])
    np.testing.assert_array_equal(obs.x1, [[1, 1, 0], [1, 0, 0]])
    assert not {field.name for field in fields(obs)} & {"process", "graph", "rates"}


@pytest.mark.parametrize("start", [[2], [np.nan], ["1"], [.5], [[1]]])
def test_observation_rejects_nonbinary_or_malformed_arrays(start):
    from time_arrow_challenge.simulate import Observations

    with pytest.raises(ValueError):
        Observations.from_binary([start], [[0]], ("a",), (0,), [0], [1])


@pytest.mark.parametrize("overrides", [
    {"start_masks": [-1, 1]}, {"start_masks": [1., 1.]}, {"start_masks": [np.nan, 1]},
    {"end_masks": [4, 1]}, {"start_masks": [True, 1]}, {"channel_order": ("a", "a")},
    {"channel_order": 4}, {"end_masks": np.ma.array([1, 0], mask=[False, True])},
    {"end_channel_order": ("b", "a")}, {"ids": [0, 0]},
    {"start_times": None}, {"end_times": [1, np.nan]}, {"start_times": [2, 0]},
    {"end_times": [1, 0]}, {"end_times": [2, 1]}, {"end_times": [1]},
])
def test_observation_rejects_invalid_masks_identities_or_timestamps(overrides):
    from time_arrow_challenge.simulate import Observations

    data = dict(start_masks=[0, 1], end_masks=[1, 0], n=2, channel_order=("a", "b"),
                ids=[0, 1], start_times=[0, 0], end_times=[1, 1])
    with pytest.raises(ValueError):
        Observations(**(data | overrides))


def test_independent_pairs_draw_a_stationary_start_and_fresh_increment_per_episode():
    from time_arrow_challenge.simulate import generate_pairs

    starts = Clocks(ages=[[[.1, .5, .3, .9], [.5, .1, .9, .3]]])
    increments = Clocks(ages=[[[.8, .05, .9, .3], [.05, .8, .09, .3]]])
    obs, oracle = generate_pairs({"graph_id": "c4_unit", "tau": TAU, "pairs": 2},
                                 (starts, increments))
    np.testing.assert_array_equal(obs.start_masks, [5, 10])
    np.testing.assert_array_equal(obs.end_masks, [2, 5])
    np.testing.assert_array_equal(obs.ids, [0, 1])
    np.testing.assert_array_equal(obs.start_times, [0, 0])
    np.testing.assert_array_equal(obs.end_times, [TAU, TAU])
    assert oracle["stationary_starts"] == oracle["transition_draws"] == 2


def test_sequential_windows_carry_window_end_forward_through_gap():
    from time_arrow_challenge.simulate import generate_sequential_windows

    starts = Clocks(ages=[[.1, .5, .3, .9]])
    increments = Clocks(ages=[[.8, .05, .9, .3], [20, 21, 22, 23], [.05, .8, .09, .3]])
    obs, oracle = generate_sequential_windows({"graph_id": "c4_unit", "tau": TAU, "pairs": 2},
                                              (starts, increments))
    np.testing.assert_array_equal(obs.start_masks, [5, 2])
    np.testing.assert_array_equal(obs.end_masks, [2, 5])
    assert oracle["stationary_starts"] == oracle["gap_transitions"] == 1
    assert oracle["transition_draws"] == 3


def test_c4_sequential_reference_design_has_511_gaps_and_declared_horizon():
    from itertools import repeat

    from time_arrow_challenge.simulate import generate_sequential_windows

    starts = Clocks(ages=[[.1, .5, .3, .9]])
    increments = Clocks(ages=repeat([20, 21, 22, 23], 1023))
    obs, oracle = generate_sequential_windows({"tau": TAU, "pairs": 512}, (starts, increments))
    assert oracle["gap_transitions"] == 511
    assert oracle["transition_draws"] == 1023
    assert np.all(obs.end_times[:-1] < obs.start_times[1:])
    assert obs.end_times[-1] == pytest.approx(3014.5149575, abs=1e-7, rel=0)
    assert oracle["horizon"] == obs.end_times[-1]
    assert oracle["tv_bound"] <= 1e-4
    assert oracle["cutoff"] == .05 - 1e-4


def test_validation_cache_checks_matching_evidence_without_sampling():
    from pathlib import Path

    from time_arrow_challenge.sampler_validation import load_sampler_validation

    root = Path(__file__).resolve().parents[1]
    artifact = load_sampler_validation(root / "config.json")
    if artifact is None:
        pytest.skip("no matching stochastic evidence for this runtime")
    assert artifact["outcome"] == "passed"
    assert artifact["draws"] == 176_000
    assert len(artifact["cells"]) == 52
    assert artifact["counts"]["event_reference"]["events"] > 0
    assert artifact["max_standardized_residual"] < 7
    for stratum in artifact["cells"]:
        n = stratum["samples"]
        endpoints = stratum["endpoints"]
        assert sum(cell["observed_count"] for cell in endpoints) == n
        for cell in endpoints:
            p, observed = cell["expected"], cell["observed_count"]
            assert p > 0 or observed == 0
            assert abs(observed / n - p) <= 7 * sqrt(p * (1 - p) / n) + 7 / n


def test_validation_allocation_is_fixed_and_within_ceiling():
    from collections import Counter

    from time_arrow_challenge.sampler_validation import panel

    counts = Counter()
    for cell in panel():
        counts[cell.sampler] += cell.samples
    assert counts == {"age_transition": 64_000, "event_reference": 64_000,
                      "stationary": 16_000, "refresh": 32_000}


@pytest.mark.parametrize("delta,expected", [
    (.02, [0, 2, 2, 10]),
    (TAU, [5, 10, 2, 4]),
    (5.611001441099927, [5, 10, 1, 5]),
])
def test_bridge_scalar_and_independent_batch_use_the_same_interval_rule(delta, expected):
    from time_arrow_challenge.simulate import AgeSampler

    sampler = AgeSampler(C4, UNIT_C4)
    ages = [[.08, .22, .18, .5], [.61, .01, .25, .08], [.7, .8, .9, 1.], [.63, .88, .19, .91]]
    states = np.array([0, 5, 2, 10], dtype=np.uint64)
    scalar = [
        sampler.advance(state, delta, Clocks(ages=[age]))
        for state, age in zip(states, ages, strict=True)
    ]
    batch = sampler.advance(states, delta, Clocks(ages=[ages]))
    assert scalar == expected
    np.testing.assert_array_equal(batch, expected)


def test_tied_age_rows_alone_are_redrawn_and_keep_their_positions():
    from time_arrow_challenge.simulate import AgeSampler, SampleCounts

    sampler = AgeSampler(C4, UNIT_C4)
    counts = SampleCounts()
    clocks = Clocks(ages=[[[.1, .2, .1, .4], [.4, .1, .5, .3]], [[.1, .9, .2, .8]]])
    np.testing.assert_array_equal(sampler.stationary(clocks, size=2, counts=counts), [5, 10])
    assert counts.age_vectors == 3
    assert counts.age_redraws == 1
