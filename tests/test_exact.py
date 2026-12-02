from fractions import Fraction
from itertools import product
from math import comb, log

import numpy as np
import pytest

from time_arrow_challenge.models import C4, C5, K23, Graph


def test_c4_update_rows():
    from time_arrow_challenge.exact import C4_STATES, generator
    from time_arrow_challenge.models import C4, update_mask

    assert C4_STATES == (1, 2, 4, 8, 5, 10)
    assert update_mask(5, 1, (0, 2)) == 2
    np.testing.assert_array_equal(
        generator(C4, (1, 1, 1, 1), C4_STATES),
        [
            [-3, 1, 0, 1, 1, 0],
            [1, -3, 1, 0, 0, 1],
            [0, 1, -3, 1, 1, 0],
            [1, 0, 1, -3, 0, 1],
            [0, 1, 0, 1, -2, 0],
            [1, 0, 1, 0, 0, -2],
        ],
    )


def test_c4_refresh_rows():
    from time_arrow_challenge.exact import refresh_generator

    q = refresh_generator(np.full(6, 1 / 6), 3)
    np.testing.assert_array_equal(q[~np.eye(6, dtype=bool)], 0.5)
    np.testing.assert_array_equal(q.diagonal(), -2.5)


@pytest.mark.parametrize("process", ["dsp", "refresh"])
def test_full_c4_retains_transient_empty_state(process):
    from time_arrow_challenge.exact import exact_joint, exact_transition, stationary_rational

    states, pi, q, p = exact_transition(C4, (1,) * 4, .02, process)
    assert states == (0, 1, 2, 4, 8, 5, 10)
    assert stationary_rational(C4, (1,) * 4) == (Fraction(0),) + (Fraction(1, 6),) * 6
    assert pi[0] == 0
    assert p[0, 0] == pytest.approx(np.exp(-(.08 if process == "dsp" else .06)))
    assert not p[1:, 0].any()
    np.testing.assert_allclose(pi @ q, 0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-12, rtol=0)
    recurrent, stationary, recurrent_q, f = exact_joint(C4, (1,) * 4, .02, process)
    assert recurrent == states[1:]
    np.testing.assert_allclose(f.sum(axis=0), stationary, atol=1e-12, rtol=0)
    np.testing.assert_allclose(f, pi[1:, None] * p[1:, 1:], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(recurrent_q, q[1:, 1:])


@pytest.mark.parametrize("graph,expected", [
    (C4, [[-1, 1], [2, -2]]),
    (C5, [[-2, 2], [1, -1]]),
])
@pytest.mark.parametrize("process", ["dsp", "refresh"])
def test_unit_cycle_count_generator_is_lumpable(graph, expected, process):
    from time_arrow_challenge.exact import exact_joint, count_generator

    states, _, q, _ = exact_joint(graph, (1,) * graph.n, .02, process)
    np.testing.assert_allclose(count_generator(states, q), expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("tau", [.02, log(4 / 3), 2])
def test_c4_matches_refresh_for_every_two_bit_observation(tau):
    from time_arrow_challenge.exact import exact_joint, project_table

    states, _, _, f = exact_joint(C4, (1,) * 4, tau, "dsp")
    _, _, _, f0 = exact_joint(C4, (1,) * 4, tau, "refresh")
    for u, v in product(range(4), repeat=2):
        bits = ((0, u), (1, v))
        actual = project_table(states, f, bits)
        np.testing.assert_allclose(actual, project_table(states, f.T, bits), rtol=0, atol=1e-12)
        np.testing.assert_allclose(actual, project_table(states, f0, bits), rtol=0, atol=1e-12)


def test_rational_stationary_law_accepts_numpy_integer_rates():
    from time_arrow_challenge.exact import stationary_rational

    rates = (100003, 100019, 100043, 100049)
    expected = stationary_rational(C4, rates)
    assert stationary_rational(C4, np.array(rates, dtype=np.int64)) == expected


def test_c4_projection_and_overlap_anchors():
    from time_arrow_challenge.exact import exact_joint, overlap_scores, pair_projection, total_variation

    states, _, _, f = exact_joint(C4, (1,) * 4, log(4 / 3), "dsp")
    h, tv3, tv4 = pair_projection(states, f, 0, 2)
    assert h == pytest.approx(-9 / 512, abs=1e-12)
    assert tv3 == pytest.approx(9 / 128, abs=1e-12)
    assert tv4 == pytest.approx(27 / 256, abs=1e-12)
    assert total_variation(f, f.T) == pytest.approx(9 / 64, abs=1e-12)
    scores = overlap_scores(states)
    assert (scores * f).sum() == pytest.approx(-9 / 128, abs=1e-12)
    assert f[scores == -1].sum() == pytest.approx(229 / 2304, abs=1e-12)
    assert f[scores == 1].sum() == pytest.approx(67 / 2304, abs=1e-12)


@pytest.mark.parametrize("u,v,h,tv3,tv4", [
    (0, 1, -.02111311043646, .08445244174584, .12667866261876),
    (2, 3, -.00891751730149, .03567006920595, .05350510380893),
    (0, 2, 0, 0, 0),
])
def test_normalized_k23_projections(u, v, h, tv3, tv4):
    from time_arrow_challenge.exact import exact_joint, pair_projection

    states, _, _, f = exact_joint(K23, (2, 2, 1, 1, 1), 3 * log(4 / 3) / 5, "dsp")
    assert pair_projection(states, f, u, v) == pytest.approx((h, tv3, tv4), abs=1e-12)


def test_power_and_late_kl_anchors():
    from time_arrow_challenge.exact import exact_joint, joint_kl, late_bound, overlap_power

    assert overlap_power(128, 37 / 288, 229 / 296, .05) == pytest.approx(.534499192567, abs=1e-12)
    assert overlap_power(512, 37 / 288, 229 / 296, .05) == pytest.approx(.994854169175, abs=1e-12)
    _, _, _, f = exact_joint(C4, (1,) * 4, 2, "dsp")
    _, _, _, f0 = exact_joint(C4, (1,) * 4, 2, "refresh")
    kl = joint_kl(f, f0)
    assert kl == pytest.approx(2.0672304562112625e-5, abs=1e-12, rel=0)
    raw = .05 + np.sqrt(2048 * kl / 2)
    assert raw < late_bound(f, f0, 2048, .05) <= raw + 2e-10
    assert joint_kl(np.array([1., 0.]), np.array([1., 0.])) == 0


def test_overlap_power_includes_exact_null_tail_at_alpha():
    from time_arrow_challenge.exact import overlap_power

    alpha = sum(comb(30, k) for k in range(10)) / 2**29
    below_boundary = sum(comb(30, k) for k in range(9)) / 2**29
    # With all 30 signs active and fair, power equals the null rejection mass.
    assert overlap_power(30, 1, .5, alpha) == pytest.approx(alpha, abs=1e-14, rel=0)
    assert overlap_power(30, 1, .5, np.nextafter(alpha, 0)) == pytest.approx(
        below_boundary, abs=1e-14, rel=0
    )


@pytest.mark.parametrize("graph,rates,tau,process", [
    (C4, (0, 1, 1, 1), .2, "dsp"),
    (C4, (1, -1, 1, 1), .2, "dsp"),
    (C4, (1,) * 4, float("nan"), "dsp"),
    (C4, (1,) * 4, -.1, "dsp"),
    (C4, (1,) * 4, .2, "null"),
    (Graph(9, ()), (1,) * 9, .2, "dsp"),
    (Graph(8, ((0, 1),)), (1,) * 8, .2, "dsp"),  # 192 full states, only two recurrent
])
def test_invalid_or_over_cap_models(graph, rates, tau, process):
    from time_arrow_challenge.exact import exact_joint

    if graph.n == 8:  # The limit applies to recurrent states only.
        assert len(exact_joint(graph, rates, tau, process)[0]) == 2
    else:
        with pytest.raises(ValueError):
            exact_joint(graph, rates, tau, process)


def test_verify_records_independent_and_supplied_results(tmp_path):
    import json
    from pathlib import Path

    from time_arrow_challenge.verification import run_verification

    root = Path(__file__).resolve().parents[1]
    out = tmp_path / "correctness"
    run_verification(root / "config.json", out)
    oracle = json.loads((out / "oracles.json").read_text())
    source = json.loads((out / "source_subset.json").read_text())
    assert oracle["exhaustive"]["positive_rate_cases"] == 150
    assert oracle["exhaustive"]["nonzero_cubic_derivatives"] == 174
    assert oracle["finite_lag"]["ordered_nonadjacent_checks"] == 2460
    assert oracle["finite_lag"]["aggregate_checks"] == 450
    assert source["exhaustive"]["nonadjacent_pair_checks"] == 410
    assert source["general_rate_lag"]["pair_lag_checks"] == 2460
    assert source["general_rate_lag"]["aggregate_lag_checks"] == 450
    assert source["hashes_before"] == source["hashes_after"]
    jobs = [json.loads(row) for row in (tmp_path / "budget_ledger.jsonl").read_text().splitlines()]
    assert all(row["outcome"] == "passed" for row in jobs)
    assert {row["job_id"] for row in jobs} >= {"verify_oracles", "verify_source_exhaustive", "verify_source_lags"}
