from types import SimpleNamespace

import numpy as np
import pytest


def test_scores_use_presentation_and_label_separately():
    from scripts import run_signed_drive_battery as study

    times = np.arange(10., 104., 3.)
    values = 4. - times * 0.001
    for method, v, expected in [('endpoints', values[[0, -1]], -0.093),
                                ('slope', values, -0.001)]:
        forward = study.response_score(method, v)
        assert forward == pytest.approx(expected)
        assert study.response_score(method, v[::-1]) == -forward
        assert study.credits(forward, -1) == {
            'command': 1., 'opposite': 0., 'rise': 0., 'fair_sign': 0.5}
        assert set(study.credits(study.response_score(method, v * 0 + 3.9), 1).values()) == {0.5}


def test_read_eligibility_is_method_specific_and_ties_choose_earlier():
    from scripts import run_signed_drive_battery as study

    times = np.array([9.875, 10.125, 103.15])
    assert study.nearest_indices(times, np.array([10., 103.])).tolist() == [0, 2]
    with pytest.raises(ValueError):
        study.nearest_indices(times, np.array([10., 13., 103.]))
    with pytest.raises(ValueError):
        study.nearest_indices(np.array([10., 10., 103.]), np.array([10., 103.]))


def test_first_occurrence_has_no_outcome_substitution_and_rest_is_adjacent():
    from scripts import run_signed_drive_battery as study

    def rec(comment, typ, t):
        data = np.asarray(t, dtype=float)
        return SimpleNamespace(comment=comment, type=typ, relativeTime=data,
                               voltage=np.full(len(data), 3.), current=np.full(len(data), 1.))
    protocol = {'series': {'reference_charge': ['pulse', 'C', 1],
                            'random_discharge': ['walk', 'D', -1]}}
    steps = [rec('pulse', 'C', [10., 103.]), rec('wrong rest', 'R', [10., 103.]),
             rec('walk', 'C', [10., 103.]), rec('walk', 'D', [10., 103.])]
    rows, audit = study.evaluate_cell('X', steps, protocol)
    lookup = {(r['series'], r['method']): r for r in rows}
    assert lookup['reference_charge', 'endpoints']['credits']['command'] == 0.5
    assert lookup['reference_charge', 'slope']['eligible'] is False
    assert lookup['rest_charge', 'endpoints']['eligible'] is False
    assert lookup['random_discharge', 'endpoints']['step_1based'] == 3
    assert lookup['random_discharge', 'endpoints']['eligible'] is False
    assert len(audit) == 1


def test_macro_counts_complete_cells_and_exposes_one_sided_data():
    from scripts import run_signed_drive_battery as study

    rows = []
    for cell, sign, score in [('A', 1, 0), ('A', -1, -3), ('B', 1, 3), ('B', -1, None)]:
        rows.append(dict(cell=cell, group='random', method='endpoints', command_sign=sign,
                         eligible=score is not None, credits=None if score is None else study.credits(score, sign)))
    out = study.summarize(rows, ['A', 'B'])['random']['endpoints']
    assert out['eligible_traces'] == 3
    assert out['complete_cells'] == 1
    assert out['planned_cells'] == 2
    assert out['cells']['B']['balanced_accuracy'] is None
    assert out['macro']['command'] == 0.75
