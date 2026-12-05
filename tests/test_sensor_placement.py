from fractions import Fraction
from itertools import product
from math import log

import numpy as np
import pytest

from scripts import run_sensor_placement as sensors
from time_arrow_challenge.models import C4, K23, P3, Graph


def test_canonical_full_graph_witness_and_priority():
    assert sensors.sensor_witness(P3, (1, 1, 1), [2, 0]) == ("distance_two", (0, 2))
    assert sensors.sensor_witness(C4, (1, 2, 1, 2), [3, 1, 2, 0]) == ("distance_two", (0, 2))
    assert sensors.sensor_witness(P3, (1, 1, 1), [1, 0]) == ("unequal_total_edge", (0, 1))
    for sites in ([], [0], [1, 0]):
        assert sensors.sensor_witness(C4, (1, 1, 1, 1), sites) == ("reversible", ())
    assert sensors.sensor_witness(K23, (2, 2, 1, 1, 1), [0, 2]) == ("reversible", ())


def test_exact_totals_and_disconnected_cliques():
    graph = Graph(6, ((0, 1), (0, 2), (1, 2), (3, 4)))
    rates = (1, Fraction(2, 3), 4, Fraction(1, 2), 3, 9)
    assert sensors.sensor_witness(graph, rates, range(6)) == ("reversible", ())
    # Equal binary64 representations of two different erasure rates.
    rates = (1, 1, 1, 1 + Fraction(1, 2**80))
    assert sensors.sensor_witness(C4, rates, (0, 1)) == ("unequal_total_edge", (0, 1))


def test_stationary_support_and_flux_from_projected_clock_actions():
    graph = Graph(4, ((0, 1), (2, 3)))
    masses, fluxes = sensors.projected_fluxes(graph, (1, 2, 1, 3), (0, 1, 2))
    assert masses == {1: Fraction(1, 4), 2: Fraction(1, 2),
                      5: Fraction(1, 12), 6: Fraction(1, 6)}
    assert all(value == fluxes[y, x] for (x, y), value in fluxes.items())
    assert sensors.projected_fluxes(graph, (1, 2, 1, 3), ()) == ({0: Fraction(1)}, {})
    masses, fluxes = sensors.projected_fluxes(P3, (1, 1, 1), (0, 2))
    assert masses[5] == masses[0] == Fraction(1, 3)
    assert fluxes[5, 0] == Fraction(1, 3)
    assert (0, 5) not in fluxes


def test_exhaustive_cartesian_coverage_small():
    result = sensors.exhaustive(3)
    assert sum(r["cases"] for r in result["by_order_and_rates"]) == 2 * (1 + 2 * 3 + 8 * 7)
    assert result["disagreements"] == []


@pytest.mark.parametrize("graph,rates,pair,tv", [
    (C4, (1, 1, 1, 1), (0, 1), 0.),
    (C4, (1, 1, 1, 1), (0, 2), .10546875),
    (P3, (1, 1, 1), (0, 1), .0703125),
])
def test_reference_lag_and_projection(graph, rates, pair, tv):
    table, distance, kl = sensors.sensor_tables(graph, rates, log(4 / 3))[pair]
    assert distance == pytest.approx(tv, abs=1e-12)
    assert table.sum() == pytest.approx(1., abs=1e-12)
    if pair == (0, 2):
        assert kl == pytest.approx(.02065475, abs=1e-8)


def test_compressed_conditional_bowker_against_complete_sign_enumeration():
    # State 0 -> 1 twice and 2 -> 0 three times. Bowker is 2 + 3.
    table = np.zeros((1, 4, 4), dtype=int)
    table[0, 0, 1] = 2
    table[0, 2, 0] = 3
    table[0, 3, 3] = 123
    draws = 50_000
    extreme = sensors.conditional_bowker(table, np.random.default_rng(42), draws)[0]
    full = [sum(bits[:2]) ** 2 / 2 + sum(bits[2:]) ** 2 / 3
            for bits in product((-1, 1), repeat=5)]
    assert sum(x >= 5 for x in full) / len(full) == 1 / 8
    assert (1 + extreme) / (1 + draws) == pytest.approx(1 / 8, abs=.005)
    # Any orientation on a singleton edge contributes one. Include all ties.
    table[0, 0, 1], table[0, 2, 0] = 1, 1
    assert sensors.conditional_bowker(table, np.random.default_rng(1), 999).tolist() == [999]


def test_integral_rates_preserve_unequal_totals_past_machine_limits():
    graph = Graph(5, ((0, 1), (0, 2), (0, 3), (0, 4)))
    largest = 2**63 - 1
    rates = np.array([1, 1, largest, largest, 2], dtype=np.int64)
    assert sensors.sensor_witness(graph, rates, (0, 1)) == ("unequal_total_edge", (0, 1))
    huge = 10**400
    assert sensors.sensor_witness(C4, (huge, huge, huge, huge + 1), (0, 1)) == (
        "unequal_total_edge", (0, 1))


def test_output_refuses_to_replace_existing_study(tmp_path):
    (tmp_path / "exhaustive.json").mkdir()
    with pytest.raises(FileExistsError):
        sensors.run(tmp_path)


def test_integer_bowker_agrees_with_general_table_scorer_for_shared_draws():
    from time_arrow_challenge.tests_of_reversal import _bowker

    # Feed the specialized scorer the six binomial counts from independently
    # permuting each of the 11 individual episode orientations.
    upper = np.triu_indices(4, 1)
    totals = np.array([4, 2, 1, 1, 1, 2])
    bits = np.array(list(product((0, 1), repeat=11)))
    oriented = np.add.reduceat(bits, np.cumsum([0, *totals[:-1]]), axis=1)
    draws = len(oriented)

    class EnumeratedCounts:
        def __init__(self):
            self.cells = iter(oriented.T)

        def binomial(self, n, p, size):
            assert p == .5 and size == (1, draws)
            return next(self.cells)[None, :]

    tables = np.zeros((draws, 4, 4), dtype=int)
    tables[:, *upper] = oriented
    tables[:, *upper[::-1]] = totals - oriented
    chosen = 293
    observed = tables[chosen:chosen+1]
    reference = _bowker(observed[0])
    scores = reference.null_scores(tables)
    expected = np.count_nonzero(scores >= reference.observed - 1e-12)
    assert 0 < expected < draws
    assert sensors.conditional_bowker(observed, EnumeratedCounts(), draws).tolist() == [expected]


def test_saved_counts_and_conditional_tails_replay_and_detect_a_changed_decision(tmp_path, monkeypatch):
    exhaustive = sensors.exhaustive
    monkeypatch.setattr(sensors, "exhaustive", lambda: exhaustive(2))
    monkeypatch.setattr(sensors, "LAGS", (.02,))
    monkeypatch.setattr(sensors, "EPISODES", (8,))
    monkeypatch.setattr(sensors, "REPETITIONS", 3)
    monkeypatch.setattr(sensors, "DRAWS", 19)
    directory = tmp_path / "study"
    sensors.run(directory)
    sensors.verify(directory)
    archive = directory / "replicates.npz"
    with np.load(archive) as saved:
        data = dict(saved)
    data["extremes_0_0_0_1_8_0"][0] ^= 1
    np.savez_compressed(archive, **data)
    with pytest.raises(ValueError, match="conditional p-values"):
        sensors.verify(directory)


def test_clique_decimal_float_sums_are_identical():
    triangle = Graph(3, ((0, 1), (0, 2), (1, 2)))
    assert sensors.sensor_witness(triangle, (.1, .2, .3), (0, 1, 2)) == ("reversible", ())


@pytest.mark.parametrize("left,right", [
    (.1, Fraction(1, 10)),
    (np.float32(.1), np.nextafter(np.float32(.1), np.float32(1))),
])
def test_distinct_external_clock_rates_survive_exact_float_comparison(left, right):
    assert sensors.sensor_witness(C4, (1e20, 1e20, left, right), (0, 1)) == (
        "unequal_total_edge", (0, 1))
