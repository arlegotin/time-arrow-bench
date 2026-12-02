"""Reproduce the supplied tiny subset and verify it by independent calculations."""

from fractions import Fraction
from hashlib import sha256
from itertools import combinations, product
import json
from math import exp, expm1, log
from pathlib import Path
from runpy import run_path
from statistics import median

import numpy as np
from threadpoolctl import threadpool_limits

from .budget import record_job
from .cli import verify_inputs, write_json
from .exact import (
    ATOL, assert_reference, count_generator, exact_joint, exact_transition, independent_states,
    joint_kl, late_bound, overlap_power, overlap_scores, pair_projection, project_table,
    rational_generator, stationary_rational, total_variation,
)
from .models import Graph, benchmark_graphs, neighborhood_rates


REFERENCE_LAG = log(4 / 3)
BENCHMARK_LAGS = (.02, REFERENCE_LAG, 2.)
SOURCE_LAGS = (.03, .2, 1.)
EXPECTED_EXHAUSTIVE = {
    "labeled_graphs": 75, "positive_rate_cases": 150, "nonadjacent_pair_checks": 410,
    "nonzero_cubic_derivatives": 174,
}
VERIFIER = "research/learning/verify_time_arrow.py"
DELIVERED_RESULTS = "research/learning/time_arrow_results.json"


def _require(condition, detail):
    if not condition:
        raise ArithmeticError(detail)


def _small_graphs():
    for n in range(1, 5):
        possible = tuple(combinations(range(n), 2))
        for encoded in range(1 << len(possible)):
            yield Graph(n, tuple(edge for i, edge in enumerate(possible) if encoded & (1 << i)))


def _coordinates(states, n):
    return np.array([[(state >> v) & 1 for v in range(n)] for state in states])


def _cubic(current, x, u, v):
    return (x[:, u] * x[:, v]) @ current @ x[:, u]


def _rate_terms(graph, rates, neighborhoods, u, v):
    alpha, beta = rates[u], rates[v]
    a, b = neighborhoods[u], neighborhoods[v]
    common = set(graph.neighbors[u]).intersection(graph.neighbors[v])
    c = sum(rates[w] for w in common)
    return alpha, beta, a, b, c, a + b - c


def _rational_checks(graph, rates, counts):
    states = independent_states(graph)
    pi = np.array(stationary_rational(graph, rates), dtype=object)
    q = rational_generator(graph, rates, states)
    flow = pi[:, None] * q
    off_diagonal = q[~np.eye(len(states), dtype=bool)]
    _require(np.all(q.sum(axis=1) == 0) and np.all(off_diagonal >= 0), "invalid exact generator")
    _require(pi.sum() == 1 and np.all(pi @ q == 0), "invalid exact stationary law")
    x = _coordinates(states, graph.n)
    means = pi @ x
    neighborhoods = neighborhood_rates(graph, rates)
    _require(all(means[v] == rates[v] / neighborhoods[v] for v in range(graph.n)),
             "stationary marginal formula failed")
    current = flow - flow.T
    ordered_derivative = Fraction(0)
    has_induced_path = False
    second_order_symmetric = True
    for u, v in combinations(range(graph.n), 2):
        alpha, beta, a, b, c, d = _rate_terms(graph, rates, neighborhoods, u, v)
        observed_moment = pi @ (x[:, u] * x[:, v])
        covariance = observed_moment - means[u] * means[v]
        second_order_symmetric &= covariance * (a - b) == 0
        if v in graph.neighbors[u]:
            _require(observed_moment == 0 and _cubic(current, x, u, v) == 0,
                     "adjacent pair has a nonzero joint moment")
            continue
        counts["nonadjacent_pair_checks"] += 1
        has_induced_path |= c > 0
        _require(observed_moment == alpha * beta * (a + b) / (a * b * d),
                 "nonadjacent pair moment formula failed")
        _require(covariance == alpha * beta * c / (a * b * d), "covariance formula failed")
        direct_uv = _cubic(current, x, u, v)
        direct_vu = _cubic(current, x, v, u)
        _require(direct_uv == -alpha * beta * c / (b * d)
                 and direct_vu == -alpha * beta * c / (a * d), "cubic derivative formula failed")
        counts["nonzero_cubic_derivatives"] += bool(direct_uv)
        ordered_derivative += direct_uv + direct_vu

    balanced = all(neighborhoods[u] == neighborhoods[v] for u, v in graph.edges)
    _require(second_order_symmetric == balanced, "two-bit balance classification failed")
    reversible = bool(np.all(current == 0))
    _require(reversible == (not has_induced_path), "detailed balance classification failed")
    counts["reversible_cases"] += reversible
    direct_aggregate = (flow * overlap_scores(states)).sum()
    decay_aggregate = Fraction(0)
    for vertex, neighbors in enumerate(graph.neighbors):
        active_neighbors = x[:, neighbors].sum(axis=1)
        collisions = active_neighbors * (active_neighbors - 1) // 2
        decay_aggregate -= rates[vertex] * (pi @ collisions)
    _require(direct_aggregate == ordered_derivative == decay_aggregate,
             "aggregate derivative and ordered sum disagree")
    return reversible


def _exponential_difference(rate, combined, lag):
    return exp(-rate * lag) * -expm1(-(combined - rate) * lag)


def _finite_checks(graph, rates, lag, reversible, counts, diagnostics):
    states, pi, _, f = exact_joint(graph, rates, lag, "dsp", diagnostics=diagnostics)
    x = _coordinates(states, graph.n)
    means = pi @ x
    centered = x - means
    covariance = centered.T @ (pi[:, None] * centered)
    direct_covariance = centered.T @ f @ centered
    neighborhoods = neighborhood_rates(graph, rates)
    expected_covariance = covariance * np.exp(-lag * np.array(neighborhoods))
    assert_reference(direct_covariance, expected_covariance, "lagged covariance (3)")
    counts["two_bit_covariance_checks"] += graph.n**2
    counts["max_covariance_abs_error"] = max(
        counts["max_covariance_abs_error"], float(np.max(np.abs(direct_covariance - expected_covariance)))
    )

    ordered_h = 0.
    current = f - f.T
    for u, v in product(range(graph.n), repeat=2):
        direct = float(_cubic(current, x, u, v))
        if u == v or v in graph.neighbors[u]:
            assert_reference(direct, 0, "diagonal or adjacent cubic")
            continue
        alpha, beta, a, b, c, d = _rate_terms(graph, rates, neighborhoods, u, v)
        expected = -alpha * beta * c / (a * b * d) * (
            (a - alpha) / (b - c) * _exponential_difference(a, d, lag)
            + alpha / (a - c) * _exponential_difference(b, d, lag)
        )
        assert_reference(direct, expected, "ordered cubic (1)")
        counts["ordered_nonadjacent_checks"] += 1
        counts["max_pair_abs_error"] = max(counts["max_pair_abs_error"], abs(direct - expected))
        ordered_h += expected
    aggregate = float((f * overlap_scores(states)).sum())
    assert_reference(aggregate, ordered_h, "aggregate cubic (2)")
    counts["aggregate_checks"] += 1
    counts["max_aggregate_abs_error"] = max(counts["max_aggregate_abs_error"], abs(aggregate - ordered_h))
    tv = total_variation(f, f.T)
    if reversible:
        assert_reference((aggregate, tv), (0, 0), "reversible full table")
    else:
        _require(aggregate < 0 and tv > 0, "irreversible table lost its negative overlap mean")


def _independent_subset(diagnostics):
    exhaustive = dict.fromkeys((*EXPECTED_EXHAUSTIVE, "reversible_cases"), 0)
    lag_template = {
        "ordered_nonadjacent_checks": 0, "aggregate_checks": 0, "two_bit_covariance_checks": 0,
        "max_pair_abs_error": 0., "max_aggregate_abs_error": 0., "max_covariance_abs_error": 0.,
    }
    benchmark = {**lag_template, "lags": BENCHMARK_LAGS}
    source_aligned = {**lag_template, "lags": SOURCE_LAGS}
    for graph in _small_graphs():
        exhaustive["labeled_graphs"] += 1
        for integer_rates in ((1,) * graph.n, tuple(range(1, graph.n + 1))):
            rates = tuple(map(Fraction, integer_rates))
            try:
                reversible = _rational_checks(graph, rates, exhaustive)
                exhaustive["positive_rate_cases"] += 1
                for counts in (benchmark, source_aligned):
                    for lag in counts["lags"]:
                        _finite_checks(graph, integer_rates, lag, reversible, counts, diagnostics)
            except ArithmeticError as exc:
                raise ArithmeticError(f"n={graph.n}, edges={graph.edges}, rates={integer_rates}: {exc}") from exc
    for key, expected in EXPECTED_EXHAUSTIVE.items():
        _require(exhaustive[key] == expected, f"independent coverage mismatch for {key}")
    for counts in (benchmark, source_aligned):
        _require(counts["ordered_nonadjacent_checks"] == 2460 and counts["aggregate_checks"] == 450,
                 "independent finite-lag coverage mismatch")
    return exhaustive, benchmark, source_aligned


def _fixture_checks(alpha, diagnostics):
    fixtures = {}
    for graph_id, (graph, rates) in benchmark_graphs().items():
        neighborhoods = neighborhood_rates(graph, rates)
        normalized_lag = 3 * REFERENCE_LAG / median(neighborhoods)
        lags = BENCHMARK_LAGS if graph_id == "c4_unit" else (normalized_lag,)
        records = []
        for lag in lags:
            states, pi, q, f = exact_joint(graph, rates, lag, "dsp", diagnostics=diagnostics)
            states0, pi0, q0, f0 = exact_joint(graph, rates, lag, "refresh", diagnostics=diagnostics)
            _require(states == states0, "refresh state order differs")
            assert_reference(pi, pi0, "equal stationary full-snapshot law")
            assert_reference(pi0[:, None] * q0, q0.T * pi0[None, :], "refresh generator detailed balance")
            assert_reference(f0, f0.T, "refresh table detailed balance")
            balanced = len(set(neighborhoods)) == 1
            _check_coordinate_generators(states, q, graph, rates, neighborhoods)
            if balanced:
                _check_coordinate_generators(states, q0, graph, rates, neighborhoods)
            two_bit_match_error, two_bit_reversal_error = _check_two_bits(graph, states, f, f0, balanced)
            _require(balanced or two_bit_reversal_error > ATOL,
                     "unbalanced fixture should restore two-bit asymmetry")
            projections = [(0, 1), (2, 3), (0, 2)] if graph_id == "k23_balanced" else [(0, 2)]
            record = {
                "lag": lag, "states": states, "pi": pi.tolist(),
                "aggregate": float((f * overlap_scores(states)).sum()),
                "tv_full": total_variation(f, f.T), "refresh_kl_nats": joint_kl(f, f0),
                "max_two_bit_match_error": two_bit_match_error,
                "max_two_bit_reversal_error": two_bit_reversal_error,
                "projections": {
                    f"{u},{v}": dict(zip(("h", "tv3", "tv4"), pair_projection(states, f, u, v), strict=True))
                    for u, v in projections
                },
            }
            if graph_id in ("c4_unit", "c5_unit"):
                expected = [[-1, 1], [2, -2]] if graph_id == "c4_unit" else [[-2, 2], [1, -1]]
                assert_reference(count_generator(states, q), expected, "DSP count generator")
                assert_reference(count_generator(states, q0), expected, "refresh count generator")
                record["count_generator"] = count_generator(states, q).tolist()
            if graph_id == "c4_unit":
                h = -_exponential_difference(3, 4, lag) / 6
                assert_reference(tuple(record["projections"]["0,2"].values()), (h, -4 * h, -6 * h),
                                 "C4 three- and four-bit projections")
                assert_reference((record["aggregate"], record["tv_full"]), (4 * h, -8 * h),
                                 "C4 full labeled table")
            if graph_id == "c4_unit" and lag == REFERENCE_LAG:
                _check_c4_reference(states, f, f0, record, alpha)
                full_states, full_pi, _, p = exact_transition(graph, rates, lag, "dsp", diagnostics=diagnostics)
                _require(full_states[0] == 0 and full_pi[0] == 0, "empty C4 must be transient")
                assert_reference(p[0, 0], exp(-4 * lag), "empty C4 holding probability")
                record["empty_initial_transition_row"] = dict(zip(full_states, p[0].tolist(), strict=True))
                record["dsp_generator"] = q.tolist()
                record["refresh_generator"] = q0.tolist()
                record["dsp_joint"] = f.tolist()
                record["refresh_joint"] = f0.tolist()
            if graph_id == "c4_unit" and lag == 2.:
                assert_reference(record["refresh_kl_nats"], 2.0672304562112625e-5, "late C4 KL")
                assert_reference(record["aggregate"], -.0014288596991759162, "late C4 overlap")
                record["power_upper_bounds"] = {m: late_bound(f, f0, m, alpha) for m in (128, 512, 2048)}
                record["dsp_joint"] = f.tolist()
                record["refresh_joint"] = f0.tolist()
            if graph_id == "k23_balanced":
                anchors = {
                    "0,1": (-.02111311043646, .08445244174584, .12667866261876),
                    "2,3": (-.00891751730149, .03567006920595, .05350510380893),
                    "0,2": (0, 0, 0),
                }
                for pair, expected in anchors.items():
                    assert_reference(tuple(record["projections"][pair].values()), expected, f"K23 pair {pair}")
            records.append(record)
        fixtures[graph_id] = {"neighborhood_rates": neighborhoods, "lags": records}
    return fixtures


def _check_coordinate_generators(states, q, graph, rates, neighborhoods):
    x = _coordinates(states, graph.n)
    for vertex, rate in enumerate(rates):
        one = x[:, vertex] == 1
        assert_reference(q[~one][:, one].sum(axis=1), rate, "coordinate birth")
        assert_reference(q[one][:, ~one].sum(axis=1), neighborhoods[vertex] - rate, "coordinate death")


def _check_two_bits(graph, states, f, f0, balanced):
    match_error = reversal_error = 0.
    for u, v in product(range(graph.n), repeat=2):
        bits = ((0, u), (1, v))
        actual = project_table(states, f, bits)
        expected = project_table(states, f0, bits)
        reversed_table = project_table(states, f.T, bits)
        match_error = max(match_error, float(np.max(np.abs(actual - expected))))
        reversal_error = max(reversal_error, float(np.max(np.abs(actual - reversed_table))))
        if balanced:
            assert_reference(actual, expected, "balanced refresh two-bit match")
            assert_reference(actual, reversed_table, "balanced two-bit symmetry")
    return match_error, reversal_error


def _check_c4_reference(states, f, f0, record, alpha):
    assert_reference(tuple(record["projections"]["0,2"].values()), (-9 / 512, 9 / 128, 27 / 256),
                     "C4 three- and four-bit projections")
    assert_reference((record["aggregate"], record["tv_full"]), (-9 / 128, 9 / 64), "C4 full table")
    scores = overlap_scores(states)
    minus, plus = (float(f[scores == sign].sum()) for sign in (-1, 1))
    assert_reference((minus, plus), (229 / 2304, 67 / 2304), "C4 signed score probabilities")
    q, r = minus + plus, minus / (minus + plus)
    assert_reference([f0[scores == sign].sum() for sign in (-1, 1)], (q / 2, q / 2),
                     "refresh overlap magnitudes and signs")
    powers = {m: overlap_power(m, q, r, alpha) for m in (128, 256, 512, 2048)}
    if alpha == .05:
        assert_reference((powers[128], powers[512]), (.534499192567, .994854169175), "C4 sign-test power")
    record["overlap_law"] = {"minus": minus, "plus": plus, "q": q, "r": r, "power": powers}


def _source_hashes(input_dir, work_dir):
    paths = {
        "delivered_zip": input_dir / "revisable_memory_research.zip",
        "extracted_verifier": work_dir / VERIFIER,
        "extracted_delivered_json": work_dir / DELIVERED_RESULTS,
    }
    return {name: sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}


def _source_subset(input_dir, out, ledger, independent):
    work_dir = out.parent / "source_work"
    with record_job("1", "verify_source_inputs", ledger_path=ledger) as job:
        verify_inputs(input_dir, work_dir, job)
        before = _source_hashes(input_dir, work_dir)
        delivered = json.loads((work_dir / DELIVERED_RESULTS).read_bytes())
        source = run_path(str(work_dir / VERIFIER))
    with record_job("1", "verify_source_exhaustive", ledger_path=ledger) as job:
        job["input_sizes"]["max_vertices"] = 4
        exhaustive = source["exhaustive"](max_n=4)
        for key in (*EXPECTED_EXHAUSTIVE, "reversible_cases"):
            _require(exhaustive[key] == independent["exhaustive"][key], f"source coverage differs for {key}")
    with record_job("1", "verify_source_lags", ledger_path=ledger) as job:
        job["input_sizes"]["max_vertices"] = 4
        general_lag = source["general_rate_lag_checks"](max_n=4)
        aligned = independent["source_aligned_finite_lag"]
        fields = {
            "graph_rate_cases": independent["exhaustive"]["positive_rate_cases"],
            "pair_lag_checks": aligned["ordered_nonadjacent_checks"],
            "aggregate_lag_checks": aligned["aggregate_checks"],
            "positive_aggregate_violations": 0,
        }
        for key, expected in fields.items():
            _require(general_lag[key] == delivered["general_rate_lag"][key] == expected,
                     f"source finite-lag coverage differs for {key}")
        residuals = {}
        for key in ("max_pair_abs_error", "max_aggregate_abs_error"):
            assert_reference(general_lag[key], aligned[key], f"source residual {key}")
            assert_reference(general_lag[key], delivered["general_rate_lag"][key], f"delivered residual {key}")
            residuals[key] = {"independent": aligned[key], "rerun": general_lag[key],
                              "delivered": delivered["general_rate_lag"][key]}
        after = _source_hashes(input_dir, work_dir)
        _require(before == after, "original ZIP or extracted source bytes changed during verification")
        result = {
            "exhaustive": exhaustive, "general_rate_lag": general_lag, "hashes_before": before,
            "hashes_after": after, "general_rate_lag_residual_comparison": residuals,
            "delivered_exhaustive_labeled_graphs": delivered["exhaustive"]["labeled_graphs"],
        }
        job["bytes_written"] += write_json(out / "source_subset.json", result)


def run_verification(config_path: Path, out: Path, *, ledger_path=None) -> None:
    """Write independent and supplied-source checks to a correctness directory."""
    config_path, out = Path(config_path), Path(out)
    ledger = ledger_path if ledger_path is not None else out.parent / "budget_ledger.jsonl"
    with threadpool_limits(limits=1):
        with record_job("1", "verify_oracles", ledger_path=ledger) as job:
            config_bytes = config_path.read_bytes()
            job["input_sizes"]["config_bytes"] = len(config_bytes)
            config = json.loads(config_bytes)
            diagnostics = {}
            exhaustive, finite_lag, source_aligned = _independent_subset(diagnostics)
            result = {
                "config_sha256": sha256(config_bytes).hexdigest(),
                "exhaustive": exhaustive, "finite_lag": finite_lag, "source_aligned_finite_lag": source_aligned,
                "fixtures": _fixture_checks(config["alpha"], diagnostics), "numeric_diagnostics": diagnostics,
            }
            job["bytes_written"] += write_json(out / "oracles.json", result)
        _source_subset(config_path.parent / "inputs", out, ledger, result)
