from math import log

import numpy as np
import pytest

from time_arrow_challenge.exact import exact_joint
from time_arrow_challenge.models import benchmark_graphs
from time_arrow_challenge.simulate import Observations
from time_arrow_challenge.tests_of_reversal import score_dataset


@pytest.mark.parametrize("pairs,horizon,dense_pairs", [
    (128, 690.4847623016421, 4799),
    (512, 3014.514957497375, 20956),
])
def test_schedules_share_lag_and_are_centered_in_the_bridge_horizon(pairs, horizon, dense_pairs):
    from scripts.dense_recording_acquisition import make_schedule

    schedule = make_schedule(pairs)
    tau = log(4 / 3)
    sparse = schedule.times[schedule.sparse]
    dense = schedule.times[schedule.dense]
    assert schedule.tau == tau
    assert schedule.horizon == pytest.approx(horizon)
    assert sparse.shape == (pairs, 2)
    assert dense.shape == (dense_pairs, 2)
    assert sparse[0, 0] == 0
    assert sparse[-1, 1] == schedule.horizon
    assert 0 <= dense[0, 0] < tau / 4
    np.testing.assert_allclose(np.diff(sparse[:, 0]), (horizon - tau) / (pairs - 1))
    np.testing.assert_allclose(np.diff(dense[:, 0]), tau / 2)
    np.testing.assert_array_equal(schedule.dense[2:, 0], schedule.dense[:-2, 1])
    for endpoints in (sparse, dense):
        np.testing.assert_allclose(endpoints[:, 1] - endpoints[:, 0], tau)
        np.testing.assert_allclose(endpoints + endpoints[::-1, ::-1], horizon)
    np.testing.assert_array_equal(schedule.times, np.unique(np.concatenate((sparse, dense))))


def test_shared_pair_uses_identical_states_in_both_schedules():
    from scripts.dense_recording_acquisition import make_schedule, simulate_tables

    schedule = make_schedule(1)
    np.testing.assert_array_equal(schedule.times, [0, schedule.tau])
    tables = simulate_tables(schedule, "dsp", 16, np.random.default_rng(42))
    np.testing.assert_array_equal(tables[:, 0], tables[:, 1])


@pytest.mark.parametrize("process", ["dsp", "refresh"])
def test_simulated_tables_reproduce_and_match_exact_joint(process):
    from scripts.dense_recording_acquisition import make_schedule, simulate_tables

    schedule = make_schedule(3)
    tables = simulate_tables(schedule, process, 4096, np.random.default_rng(1729))
    np.testing.assert_array_equal(
        tables, simulate_tables(schedule, process, 4096, np.random.default_rng(1729)),
    )
    assert tables.shape == (4096, 2, 6, 6)
    assert tables.dtype.kind in "iu"
    pair_counts = np.array([3, len(schedule.dense)])
    np.testing.assert_array_equal(tables.sum(axis=(2, 3)), np.broadcast_to(pair_counts, (4096, 2)))
    _, _, _, joint = exact_joint(*benchmark_graphs()["c4_unit"], schedule.tau, process=process)
    frequencies = tables.mean(axis=0) / pair_counts[:, None, None]
    np.testing.assert_allclose(frequencies, np.broadcast_to(joint, frequencies.shape), atol=.008)
    # Each dense pair spans two ticks, so the two boundary ticks on each side
    # are the only ones that can contribute to the imbalance of the margins.
    dense = tables[:, 1]
    assert np.abs(dense.sum(axis=1) - dense.sum(axis=2)).max() <= 2


def test_scores_agree_with_benchmark_observed_statistics():
    from scripts.dense_recording_acquisition import score_tables

    masks = np.array([1, 2, 4, 8, 5, 10])
    pairs = np.array([[0, 4]] * 4 + [[4, 1]] * 2 + [[1, 0]] * 3 + [[0, 1]] + [[3, 3]] * 2)
    table = np.zeros((6, 6), dtype=int)
    np.add.at(table, (pairs[:, 0], pairs[:, 1]), 1)
    symmetric = table + table.T
    tables = np.array([[table, symmetric], [symmetric, table.T]])
    observations = Observations(masks[pairs[:, 0]], masks[pairs[:, 1]], 4, tuple(range(4)),
                                tuple(range(len(pairs))), np.zeros(len(pairs)), np.ones(len(pairs)))
    results = score_dataset(observations, .05, 7, 0,
                            methods=("overlap", "bowker", "detailed_balance"))
    expected = [result.statistic for result in results]
    np.testing.assert_allclose(score_tables(tables), [[expected, [0, 0, 0]], [[0, 0, 0], expected]])
