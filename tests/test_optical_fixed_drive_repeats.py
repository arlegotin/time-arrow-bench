import numpy as np

from scripts import run_optical_fixed_drive_repeats as study


def leg_vectors(n=120):
    rng = np.random.default_rng(42)
    values = rng.normal(size=(n, 2, 66))
    values[:, 0, 32] += 2
    values[:, 0, 64:] += 1
    return values


def test_model_training_and_calibration_do_not_depend_on_other_test_legs():
    dev = leg_vectors()
    model = study.develop(dev)
    test = dev[:3].copy()
    first = study.apply(model, test)
    test[1:] = 1e4
    second = study.apply(model, test)
    for name in first:
        np.testing.assert_array_equal(first[name][0], second[name][0])


def test_fusion_uses_only_training_scaling_and_credits_ties():
    train = np.ones(10)
    assert np.array_equal(study.standardize(np.array([1., 99.]), study.location_scale(train)), [0., 0.])
    assert study.optical.rank(np.array([3.]), np.array([3.]))["auc"] == .5


def test_screen_requires_all_ten_versions_plus_no_duplicate_cycles():
    rows = [{"status": "complete", "gain": g} for g in [.10]*8 + [-.01]*2]
    assert study.screen(rows, 0)["passes"]
    assert not study.screen(rows[:-1], 0)["passes"]
    assert not study.screen(rows, 1)["passes"]
    rows[0] = {"status": "incomplete", "reason": "missing"}
    assert not study.screen(rows, 0)["passes"]


def test_model_selection_uses_time_order_and_declared_tiebreak():
    dev = leg_vectors()
    dev[:,:,:64] = 0.
    model = study.develop(dev)
    assert model["selected"] == "timing"
    assert model["selection_auc"] == {"timing": .5, "power_timing": .5}
