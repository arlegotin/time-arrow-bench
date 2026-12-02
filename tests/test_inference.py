from itertools import product

import numpy as np
import pytest

from time_arrow_challenge import tests_of_reversal as inference
from time_arrow_challenge.simulate import Observations


def observations(pairs, n=4, *, start_times=None, end_times=None):
    starts, ends = zip(*pairs, strict=True)
    size = len(pairs)
    return Observations(starts, ends, n, tuple(range(n)), tuple(range(size)),
                        np.zeros(size) if start_times is None else start_times,
                        np.ones(size) if end_times is None else end_times)


def explicit_tables(data, flips, chunk_size):
    alphabet, _ = inference.encode_counts(data)
    index = {mask: i for i, mask in enumerate(alphabet)}
    pairs = [(index[s], index[t]) for s, t in zip(data.start_masks, data.end_masks, strict=True)]
    tables = []
    for outcome in flips:
        table = np.zeros((len(alphabet), len(alphabet)), dtype=np.int64)
        for (start, end), flip in zip(pairs, outcome, strict=True):
            table[(end, start) if flip else (start, end)] += 1
        tables.append(table)
    return (np.stack(tables[i:i + chunk_size]) for i in range(0, len(tables), chunk_size))


def score_with_flips(monkeypatch, data, flips):
    def tables(counts, B, seed, *, chunk_size):
        assert counts.sum() == len(data)
        assert B == len(flips)
        yield from explicit_tables(data, flips, chunk_size)

    monkeypatch.setattr(inference, "conditional_tables", tables)
    accounting = {}
    results = inference.score_dataset(data, .05, len(flips), 0, chunk_size=3, accounting=accounting)
    assert accounting == {"scored_datasets": 1, "null_tables": len(flips)}
    return {result.method: result for result in results}


def test_elementary_flips_weight_duplicate_edges(monkeypatch):
    pairs = [(1, 5), (1, 5), (3, 7), (0, 0)]
    flips = [bits + (0,) for bits in product((0, 1), repeat=3)]
    data = observations(pairs)
    alphabet, table = inference.encode_counts(data)
    np.testing.assert_array_equal(alphabet, [0, 1, 3, 5, 7])
    assert table.sum() == 4
    tables = np.concatenate(list(explicit_tables(data, flips, 3)))
    np.testing.assert_array_equal(np.bincount(tables[:, 1, 3]), [2, 4, 2])
    np.testing.assert_array_equal(tables.sum(axis=(1, 2)), 4)
    results = score_with_flips(monkeypatch, data, flips)
    assert set(results) == {"overlap", "bowker", "detailed_balance", "two_bit", "count_bowker"}
    assert inference.overlap_scores([1, 5])[0, 1] == -1
    assert (results["overlap"].statistic, results["overlap"].signed_mean) == (4, -1)
    assert results["bowker"].statistic == 3
    assert results["detailed_balance"].statistic == 0
    # Undo the finite Monte Carlo +1 convention to compare the exhaustive tails.
    for name, exact_tail in (("overlap", 1 / 4), ("bowker", 1 / 2), ("detailed_balance", 1)):
        assert (results[name].p * 9 - 1) / 8 == exact_tail


def test_reversal_and_vertex_relabeling_couple_physical_flips(monkeypatch):
    data = observations([(1, 5), (1, 5), (5, 3), (3, 1), (3, 7), (0, 0)])
    flips = [(0, 1, 0, 1, 0, 0), (1, 0, 1, 0, 1, 0), (1, 1, 0, 1, 1, 0)]
    original = score_with_flips(monkeypatch, data, flips)
    reverse = inference.reverse_observations(data)
    np.testing.assert_array_equal(reverse.start_times, data.start_times)
    np.testing.assert_array_equal(reverse.end_times, data.end_times)
    np.testing.assert_array_equal(reverse.start_masks, data.end_masks)
    reversed_results = score_with_flips(monkeypatch, reverse, flips)
    relabeled = Observations.from_binary(data.x0[:, [2, 1, 3, 0]], data.x1[:, [2, 1, 3, 0]],
                                         (2, 1, 3, 0), data.ids, data.start_times, data.end_times)
    relabeled_results = score_with_flips(monkeypatch, relabeled, flips)
    assert original["overlap"].signed_mean == -reversed_results["overlap"].signed_mean
    assert original["overlap"].signed_mean == relabeled_results["overlap"].signed_mean
    for name, result in original.items():
        assert reversed_results[name].statistic == pytest.approx(result.statistic)
        assert relabeled_results[name].statistic == pytest.approx(result.statistic)
        assert relabeled_results[name].p == reversed_results[name].p == result.p


def test_sequential_reversal_reflects_slots_and_reindexes_episode_ids():
    data = observations([(1, 5), (3, 7), (0, 0)], start_times=[2, 5, 8], end_times=[3, 7, 9])
    reverse = inference.reverse_observations(data, sequential=True)
    np.testing.assert_array_equal(reverse.start_times, [2, 4, 8])
    np.testing.assert_array_equal(reverse.end_times, [3, 6, 9])
    np.testing.assert_array_equal(reverse.start_masks, [0, 7, 5])
    np.testing.assert_array_equal(reverse.end_masks, [0, 3, 1])
    assert reverse.ids == data.ids


@pytest.mark.parametrize("pairs", [[(1, 1)] * 3, [(1, 5), (1, 4), (5, 4)]])
def test_constant_bowker_skips_draws(pairs):
    accounting = {}
    [result] = inference.score_dataset(observations(pairs), .05, 999, 0,
                                       methods=("bowker",), accounting=accounting)
    assert result.p == 1
    assert result.statistic == (0 if all(s == t for s, t in pairs) else 3)
    assert accounting == {"scored_datasets": 1}


def test_count_projection_with_three_sizes(monkeypatch):
    pairs = [(0, 1), (0, 2), (1, 2), (2, 3), (1, 3), (3, 0)]
    masks, table = inference.encode_counts(observations(pairs))
    sizes, projected = inference.project_count_tables(masks, table[None])
    np.testing.assert_array_equal(sizes, [0, 1, 2])
    np.testing.assert_array_equal(projected[0], [[0, 2, 0], [0, 1, 2], [1, 0, 0]])
    flips = list(product((0, 1), repeat=len(pairs)))
    result = score_with_flips(monkeypatch, observations(pairs), flips)["count_bowker"]
    assert result.statistic == 5
    assert (result.p * 65 - 1) / 64 == 1 / 4
    assert result.diagnostics["null_tables"] == 64


def test_restricted_two_bit_one_channel_and_signed_nonzero_table():
    [one] = inference.score_dataset(observations([(0, 1)] * 7, n=1), .05, 999, 0,
                                    methods=("two_bit",))
    [two] = inference.score_dataset(observations([(1, 2)] * 7, n=2), .05, 999, 0,
                                    methods=("two_bit",))
    assert (one.statistic, one.p, one.rejected) == (0, 1, False)
    assert (two.statistic, two.p, two.rejected) == (7, 1 / 64, True)
    assert two.diagnostics["pairs"][0]["signed_mean"] == 1


def test_equal_overlap_and_two_count_sizes_use_exact_sign_p():
    results = inference.score_dataset(observations([(1, 5)] * 7), .05, 999, 0,
                                      methods=("overlap", "count_bowker"))
    assert [row.p for row in results] == [1 / 64, 1 / 64]
    assert [row.rejected for row in results] == [True, True]
    assert results[0].diagnostics["wrong_sign_detection"] is False


def test_persisted_audit_has_nontrivial_exact_tails():
    from time_arrow_challenge.inference_validation import elementary_audit

    audit = elementary_audit()
    assert len(audit["flips"]) == 32
    assert audit["exact_tails"] == {"overlap": .5, "bowker": .5, "detailed_balance": .125}
    assert audit["duplicate_edge_multiplicities"] == [8, 16, 8]
    assert audit["checks"]["coupled_relabeling"] == "passed"


def test_invalid_adapter_inputs_and_equivalence_failure():
    from time_arrow_challenge import external

    with pytest.raises(ValueError, match="nonnegative integer"):
        external.score_count_tables(np.array([[[-1]]]))
    with pytest.raises(ArithmeticError, match="scores differ"):
        external.check_equivalence(official=4, adapted=4 + 1e-10)
    adjacent = np.array([4. - 2e-14, 4. - 4e-14])
    np.testing.assert_array_equal(inference.at_least_as_extreme(adjacent, 4.), [True, False])


def test_deterministic_gate_edge_checks():
    from time_arrow_challenge.inference_validation import _deterministic_edge_checks

    checks = _deterministic_edge_checks()
    assert checks["restricted_one_channel"] == "passed"
    assert checks["tied_scores_with_official_rounding_offset"] == "passed"


def test_cached_inference_evidence_counts_tables_without_resampling():
    from pathlib import Path
    from time_arrow_challenge.inference_validation import load_inference_validation

    root = Path(__file__).resolve().parents[1]
    result = load_inference_validation(root / "config.json")
    if result is None:
        pytest.skip("no matching inference evidence for this runtime")
    assert result["outcome"] == "passed"
    assert result["orientation_histogram"]["draws"] == 4_000
    assert len(result["observed_fixtures"]) >= 20
    assert len(result["conditional_fixtures"]) >= 20
    assert result["null_tables"] == 4_000 + 99 + len(result["conditional_fixtures"])
