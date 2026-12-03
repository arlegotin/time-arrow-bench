import json
from math import log

import numpy as np
import pytest


def test_fixed_budget_preserves_the_horizon_lag_and_unique_readings():
    from scripts.run_fixed_budget import make_schedule

    schedule = make_schedule()
    sparse = schedule.times[schedule.sparse]
    bursts = schedule.times[schedule.dense]
    burst_frames = np.unique(bursts.reshape(16, 14, 2)[0])
    assert schedule.tau == log(4 / 3)
    assert schedule.horizon == pytest.approx(690.4847623016421)
    assert sparse.shape == (128, 2)
    assert bursts.shape == (224, 2)
    assert len(np.unique(sparse)) == len(np.unique(bursts)) == 256
    assert len(schedule.times) == 508
    np.testing.assert_array_equal(sparse[[0, -1]], bursts[[0, -1]])
    assert sparse[0, 0] == bursts[0, 0] == 0
    assert sparse[-1, 1] == bursts[-1, 1] == schedule.horizon
    for endpoints in (sparse, bursts):
        np.testing.assert_allclose(endpoints[:, 1] - endpoints[:, 0], schedule.tau)
    np.testing.assert_allclose(np.diff(sparse[:, 0]), (schedule.horizon - schedule.tau) / 127)
    np.testing.assert_allclose(np.diff(burst_frames), schedule.tau / 2)
    np.testing.assert_allclose(np.diff(bursts[::14, 0]),
                               (schedule.horizon - 15 * schedule.tau / 2) / 15)
    grouped = schedule.dense.reshape(16, 14, 2)
    np.testing.assert_array_equal(grouped[:, 2:, 0], grouped[:, :-2, 1])


def test_both_reversible_generators_have_the_stationary_packing_count_process():
    from scripts.run_fixed_budget import model_inputs

    masks, stationary, generators, count_q = model_inputs()
    assert masks == (1, 2, 4, 8, 5, 10)
    np.testing.assert_array_equal(stationary, np.full(6, 1 / 6))
    np.testing.assert_array_equal(generators["refresh"], np.full((6, 6), .5) - 3 * np.eye(6))
    packing = generators["dsp"]
    additive = generators["reversibilized"]
    assert not np.array_equal(packing, packing.T)
    assert not np.array_equal(additive, generators["refresh"])
    np.testing.assert_array_equal(additive, (packing + packing.T) / 2)
    np.testing.assert_array_equal(count_q, [[-1, 1], [2, -2]])
    counts = np.array([[1, 0]] * 4 + [[0, 1]] * 2)
    for law, q in generators.items():
        np.testing.assert_allclose(stationary @ q, 0, atol=1e-14)
        np.testing.assert_array_equal(q @ counts, counts @ count_q)
        if law != "dsp":
            np.testing.assert_array_equal(stationary[:, None] * q, stationary[None, :] * q.T)


def test_intersection_uses_both_ranks_and_reports_cross_calibration(monkeypatch):
    from scripts import run_fixed_budget as fixed

    monkeypatch.setattr(fixed, "CALIBRATION_REPLICATES", 3)
    monkeypatch.setattr(fixed, "EVALUATION_REPLICATES", 4)
    monkeypatch.setattr(fixed, "TOP_RANKS", 1)

    def counts_with_scores(scores):
        tables = np.zeros((len(scores), 2, 6, 6), dtype=int)
        # A disjoint singleton to doubleton move has score one only for C4.
        tables[..., 0, 5] = scores
        tables[..., 0, 0] = [128, 224] - tables[..., 0, 5]
        return tables

    summary, evidence = fixed.analyze({
        "refresh_calibration_counts": counts_with_scores([[1, 3]] * 3),
        "reversibilized_calibration_counts": counts_with_scores([[3, 1]] * 3),
        "refresh_counts": counts_with_scores([[0, 0], [2, 2], [4, 2], [0, 4]]),
        "reversibilized_counts": counts_with_scores([[2, 2], [4, 4], [2, 0], [0, 4]]),
        "dsp_counts": counts_with_scores([[2, 2], [4, 4], [4, 0], [0, 0]]),
    })
    np.testing.assert_array_equal(evidence["dsp_scores"][..., 0], np.zeros((4, 2)))
    np.testing.assert_array_equal(evidence["dsp_scores"][..., 1], [[2, 2], [4, 4], [4, 0], [0, 0]])
    np.testing.assert_array_equal(evidence["dsp_both_nulls_rejections"][..., 1],
                                  [[False, False], [True, True], [True, False], [False, False]])
    held_out = summary["methods"]["c4_sign"]["held_out"]
    assert held_out["reversibilized"]["refresh_only"]["sparse"]["rejections"] == 3
    assert held_out["reversibilized"]["both_nulls"]["sparse"]["rejections"] == 1
    assert held_out["refresh"]["reversibilized_only"]["bursts"]["rejections"] == 3
    assert held_out["dsp"]["both_nulls"]["burst_minus_sparse"]["difference"] == -.25
    assert held_out["dsp"]["refresh_only_minus_both_nulls"]["sparse"]["difference"] == .25


def test_saved_counts_replay_and_detect_a_changed_decision(tmp_path, monkeypatch):
    from scripts import run_fixed_budget as fixed

    monkeypatch.setattr(fixed, "CALIBRATION_REPLICATES", 4)
    monkeypatch.setattr(fixed, "EVALUATION_REPLICATES", 3)
    monkeypatch.setattr(fixed, "TOP_RANKS", 1)
    output = tmp_path / "fixed"
    fixed.run(output)
    fixed.verify(output)
    summary = json.loads((output / fixed.SUMMARY).read_text())
    assert summary["master_seed"] == 2561282026
    assert summary["target_false_positive"] == .20
    spawn_keys = summary["seed_recipe"]["spawn_keys"]
    assert len({tuple(key) for stream in spawn_keys.values() for key in stream.values()}) == 10
    with np.load(output / fixed.EVIDENCE, allow_pickle=False) as archive:
        saved = dict(archive.items())
    saved["dsp_both_nulls_rejections"][0, 0, 0] ^= True
    np.savez_compressed(output / fixed.EVIDENCE, **saved)
    with pytest.raises(ValueError, match="saved scores or decisions do not reproduce"):
        fixed.verify(output)
