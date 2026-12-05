import numpy as np

from scripts import check_optical_waveform as waveform
from scripts.run_signed_drive_optical import Transition, rank


def test_constant_features_drop_even_when_float_mean_is_inexact():
    up = np.full((100, 4), .1)
    down = up.copy()
    model = waveform.fit(up, down)
    assert model["keep"].sum() == 0
    assert rank(waveform.predict(model, up), waveform.predict(model, down))["auc"] == .5


def test_standardization_and_covariance_only_use_the_labelled_training_legs():
    up = np.array([[1., 1., 4.], [3., 1., 5.]])
    down = np.array([[0., 1., 2.], [2., 1., 4.]])
    model = waveform.fit(up, down)
    np.testing.assert_array_equal(model["keep"], [True, False, True])
    raw = np.concatenate((up, down))[:, [0, 2]]
    center, sd = raw.mean(axis=0), raw.std(axis=0)
    standardized = (raw - center) / sd
    a, b = standardized[:2], standardized[2:]
    pooled = (np.cov(a, rowvar=False) + np.cov(b, rowvar=False)) / 2
    expected_w = np.linalg.solve((np.eye(2)+pooled)/2, a.mean(axis=0)-b.mean(axis=0))
    point = np.array([[.25, 99., 4.1]])
    np.testing.assert_allclose(waveform.predict(model, point), ((point[:, [0, 2]]-center)/sd) @ expected_w)
    with_outlier = np.r_[point, [[-2000., -1e45, 6000.]]]
    assert waveform.predict(model, point)[0] == waveform.predict(model, with_outlier)[0]


def test_elapsed_features_keep_positive_gaps_and_remove_order():
    # Up and reversed-down share all presentation features despite different
    # absolute times, opposite chronological directions and different signs.
    u = Transition(4, 43, True, 6 + np.arange(32))
    d = Transition(102, 141, False, 137 - np.arange(32))
    smooth = np.zeros(150)
    smooth[u.indices] = smooth[d.indices] = np.linspace(.1, .9, 32)
    np.testing.assert_array_equal(waveform.features(u, smooth, 4.), waveform.features(d, smooth, 4.))
    assert len(waveform.features(u, smooth, 4.)) == 65
    np.testing.assert_array_equal(waveform.features(u, smooth, 4.)[-3:], [1., 39., 4.])
