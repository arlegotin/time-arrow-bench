import itertools

import numpy as np
import pytest

from time_arrow_challenge import acquisition as ac
from time_arrow_challenge import circular
from scripts import run_phase_benchmark as benchmark


@pytest.mark.parametrize("name,n,gaps", [
    ("sparse", 16, {75, 850}), ("burst", 28, {75, 3950}), ("regular", 31, {450})])
def test_schedules_are_integer_mirrors_with_declared_indices(name, n, gaps):
    frames, pairs = ac.phase_schedule(name)
    assert frames.dtype.kind == "i" and len(np.unique(frames)) == 32
    assert [int(frames[0]), int(frames[-1])] == [0, 13950]
    assert np.array_equal(frames + frames[::-1], np.full(32, 13950))
    assert set(np.diff(frames)) == gaps
    assert pairs.shape == (n, 2)
    assert np.all(frames[pairs[:, 1]] - frames[pairs[:, 0]] == (450 if name=="regular" else 75))
    assert np.array_equal(pairs, 31-pairs[::-1, ::-1])


def test_signed_scores_all_gaps_bins_and_antipodes():
    phase = np.pi/4 * np.array([.1, 1.1, 2.1, 6.1, 7.1, .1])
    pairs = np.array([[0, 1], [4, 5]])
    assert ac.signed_sine(phase, pairs) == pytest.approx(np.sqrt(.5))
    assert ac.sector_current(phase) == 4
    assert ac.principal_current([0, np.pi, np.pi+.2]) == pytest.approx(.2)
    assert ac.signed_sine([0, np.pi], [[0, 1]]) == 0
    assert ac.principal_current(phase[::-1]) == pytest.approx(-ac.principal_current(phase))
    assert ac.sector_current(phase[::-1]) == -ac.sector_current(phase)
    table = ac.transition_tables(phase, pairs)
    assert table.sum() == 2 and table[0, 1] == table[7, 0] == 1
    assert ac.sector_current([.1, .8], origin=np.pi/8) == 1


def test_finite_orbit_pvalues_are_super_uniform_including_ties():
    signs = np.array(list(itertools.product([-1, 1], repeat=8)))
    values = np.array([0, 1, -2, 1, 2, 0, 3, 1])
    paths = signs * values
    p = ac.additive_flip_pvalue(paths)
    sums = np.abs(paths.sum(axis=1))
    np.testing.assert_array_equal(p, [(sums >= s).mean() for s in sums])
    assert np.all(np.sort(p) >= np.arange(1, 257)/256)
    # Two distinct undirected edges, coincident ties and multiple transitions per path.
    base = np.zeros((8, 8, 8), dtype=int)
    base[:, 0, 1] = np.arange(8) % 4
    base[:, 0, 2] = 2
    base[:, 2, 0] = np.arange(8) % 3
    orbit = np.where(signs[:, :, None, None] > 0, base, base.transpose(0, 2, 1))
    pooled = orbit.sum(axis=1)
    stat = ((pooled[:, 0, 1]-pooled[:, 1, 0])**2 / (pooled[0, 0, 1]+pooled[0, 1, 0]) +
            (pooled[:, 0, 2]-pooled[:, 2, 0])**2 / (pooled[0, 0, 2]+pooled[0, 2, 0]))
    p = ac.bowker_flip_pvalue(orbit)
    np.testing.assert_array_equal(p, [(stat >= s).mean() for s in stat])
    assert np.all(np.sort(p) >= np.arange(1, 257)/256)


def test_alias_short_pairs_and_all_gap_information_differ():
    for schedule, intergap in [('sparse', 34), ('burst', 158), ('regular', 18)]:
        frames, pairs = ac.phase_schedule(schedule)
        times = frames/25
        phase = np.arange(32)*.37
        common = np.unique(np.diff(times))
        assert intergap in common
        assert circular.mean_signed_sine(times[pairs[0, 1]]-times[pairs[0, 0]], np.pi/3, 1/15) == 0
        score = circular.direction_log_lr(phase, times, np.pi/3, 1/15)
        assert abs(score) > 1e-8 if schedule != 'regular' else score == 0


def test_clean_increment_variance_and_shared_noisy_covariance():
    # Contrast the two schedules using exact Gaussian moments from their overlap geometry.
    means = []
    noisy = []
    for name in ['sparse', 'burst']:
        frames, pairs = ac.phase_schedule(name)
        incidence = np.eye(32)[pairs[:,1]]-np.eye(32)[pairs[:,0]]
        for sigma, results in [(0, means), (.05, noisy)]:
            cov = .4*np.eye(len(pairs)) + sigma**2 * incidence@incidence.T
            v = np.diag(cov)
            outer = np.exp(-(v[:,None]+v[None,:])/2)
            sine_cov = outer*((np.exp(cov)-np.cos(.2)*np.exp(-cov))/2 - np.sin(.1)**2)
            results.append(sine_cov.mean())
    assert means[1]/means[0] == pytest.approx(16/28, abs=1e-15)
    assert abs(noisy[1]/noisy[0] - 16/28) > .001


def test_small_benchmark_replays_decisions_with_locked_group_flip_rule(tmp_path):
    protocol = benchmark.read_protocol('protocols/phase_budget_v1.json')
    benchmark.run(protocol, tmp_path, groups=4)
    assert benchmark.verify(tmp_path, protocol)
    decisions = np.load(tmp_path/'decisions.npz')
    np.testing.assert_array_equal(decisions['rejected'], decisions['pvalues'] <= .05)
    assert np.isnan(decisions['pvalues']).sum() == 0
    assert not __import__('json').loads((tmp_path/'summary.json').read_text())['gate']['passed']
    with (tmp_path/'decisions.npz').open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError, match='checksum'):
        benchmark.verify(tmp_path, protocol)
