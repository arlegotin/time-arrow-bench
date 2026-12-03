import json

import numpy as np
import pytest

from time_arrow_challenge.simulate import Observations
from time_arrow_challenge.tests_of_reversal import score_dataset


def test_c4_count_scoring_matches_original_baselines_and_exact_sign():
    from scripts.run_c4_frontier import score_tables

    masks = (1, 2, 4, 5, 8, 10)
    table = np.zeros((6, 6), dtype=np.int64)
    table[0, 3], table[0, 5], table[3, 0] = 7, 2, 1
    scores, pvalues = score_tables(table[None], masks, .02, "primary", "dsp")

    observations = Observations(np.array([1] * 9 + [5]), np.array([5] * 7 + [10] * 2 + [1]),
                                4, (0, 1, 2, 3), tuple(range(10)), np.zeros(10), np.full(10, .02))
    seed = np.random.SeedSequence(1732192026, spawn_key=(0, 0, 2, 0))
    expected = score_dataset(observations, .05, 999, seed,
                             methods=("overlap", "bowker", "detailed_balance"))
    np.testing.assert_array_equal(scores[0], [*(row.statistic for row in expected), 4])
    np.testing.assert_array_equal(pvalues[0], [*(row.p for row in expected), .34375])


def test_c4_seed_streams_are_distinct_and_addressable():
    from scripts.run_c4_frontier import seed_for

    keys = [(setting, law, purpose, replicate)
            for setting in ("primary", "secondary", "weak")
            for law in ("dsp", "matched_null")
            for purpose in ("observation", "validation", "conditional")
            for replicate in (0, 1)]
    seed_states = {tuple(seed_for(*key).generate_state(4)) for key in keys}
    assert len(seed_states) == len(keys)
    np.testing.assert_array_equal(seed_for(*keys[-1]).generate_state(4),
                                  np.random.SeedSequence(1732192026, spawn_key=(2, 1, 2, 1)).generate_state(4))


@pytest.fixture
def small_c4_run(tmp_path, monkeypatch):
    from scripts import run_c4_frontier as c4

    monkeypatch.setattr(c4, "SETTINGS", {"primary": (.02, 16)})
    monkeypatch.setattr(c4, "REPLICATES", 4)
    destination = tmp_path / "c4"
    c4.run(destination)
    return c4, destination


def test_c4_evidence_replays_counts_scores_and_summary(small_c4_run):
    c4, destination = small_c4_run

    c4.verify(destination)
    summary = json.loads((destination / c4.SUMMARY).read_text())
    assert summary["methods"] == ["overlap", "bowker", "detailed_balance", "all_directions"]
    primary = summary["settings"]["primary"]
    assert primary["exact"]["conditional_null_size"]["all_directions"] <= .05
    assert primary["power"]["all_directions"]["replicates"] == 4
    assert primary["matched_null"]["all_directions"]["replicates"] == 4
    assert summary["primary_screen"]["passed"] is False


@pytest.mark.parametrize("field", ["counts", "scores", "pvalues", "rejections", "summary"])
def test_c4_replay_detects_tampering(small_c4_run, field):
    c4, destination = small_c4_run

    if field == "summary":
        summary = json.loads((destination / c4.SUMMARY).read_text())
        summary["primary_screen"]["passed"] = not summary["primary_screen"]["passed"]
        (destination / c4.SUMMARY).write_text(json.dumps(summary))
    else:
        file = destination / c4.EVIDENCE
        with np.load(file, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        changed = arrays[f"primary_dsp_{field}"]
        if field == "counts":
            # Move one observed pair without changing the table's total or dtype.
            table = changed[0].ravel()
            occupied = np.flatnonzero(table)[0]
            table[occupied] -= 1
            table[(occupied + 1) % table.size] += 1
        elif field == "rejections":
            changed[0, 0] = not changed[0, 0]
        else:
            changed[0, 0] += .125
        np.savez_compressed(file, **arrays)

    with pytest.raises(ValueError, match=field):
        c4.verify(destination)
