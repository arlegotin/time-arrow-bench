from math import log

import numpy as np
import pytest


def test_paths_are_separate():
    from time_arrow_challenge.external import official_score

    # Joining the paths creates a false 1 -> 2 and closes a directed cycle.
    paths = [np.array([0, 1]), np.array([2, 0])]
    assert official_score(paths) == pytest.approx(2 * log(2))


def test_official_empty_direction_and_cycle():
    from time_arrow_challenge.external import official_score

    assert official_score([np.array([0, 1])]) == 0
    cycle_paths = [np.array([0, 1]), np.array([1, 2]), np.array([2, 0])]
    assert official_score(cycle_paths) == pytest.approx(6 * log(2))


def test_adapter_handles_empty_rows_and_chunk_boundaries():
    from time_arrow_challenge.external import score_count_tables

    tables = np.zeros((4, 5, 5), dtype=np.int64)
    tables[0, 0, 4] = 1
    tables[1, [0, 2, 4], [2, 4, 0]] = 1
    tables[2, 2, 2] = 6
    tables[3, [0, 4], [4, 0]] = [3, 2]
    all_scores = score_count_tables(tables)
    np.testing.assert_array_equal(all_scores, np.concatenate([score_count_tables(tables[:1]),
                                                              score_count_tables(tables[1:])]))
    np.testing.assert_allclose(all_scores, [0, 6 * log(2), 0, 0])


def test_ranking_ties_use_adapter_score_even_with_official_rounding(monkeypatch):
    from time_arrow_challenge import external, tests_of_reversal as inference
    from time_arrow_challenge.simulate import Observations

    data = Observations([1, 2, 4], [2, 4, 1], 3, (0, 1, 2), (0, 1, 2), [0] * 3, [1] * 3)
    official = external.official_score
    monkeypatch.setattr(external, "official_score", lambda paths: official(paths) + 1e-12)

    def tied_tables(table, B, seed, *, chunk_size):
        yield np.stack([table, table.T])

    monkeypatch.setattr(inference, "conditional_tables", tied_tables)
    [result] = inference.score_dataset(data, .05, 2, 0, methods=("detailed_balance",))
    assert result.p == 1
    assert result.statistic == result.diagnostics["adapter_score"]
    assert result.diagnostics["official_score"] - result.statistic == pytest.approx(1e-12, abs=1e-14)
