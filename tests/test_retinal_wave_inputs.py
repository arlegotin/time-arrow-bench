import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_farthest_first_ties_and_first_train_at_each_electrode():
    from retinal_wave_inputs import select_panel

    # (0, 0) first, then (2, 2). Of the corners tied at distance 2, (0, 2) wins.
    positions = np.array([[2, 0, 2, 0, 0, 1], [0, 2, 2, 0, 0, 1]])
    assert list(select_panel(positions, size=5)) == [3, 2, 1, 0, 5]
    with pytest.raises(ValueError, match='electrodes'):
        select_panel(positions, size=6)


def test_binary_masks_use_absolute_half_open_decimal_bins_and_deduplicate_spikes():
    from retinal_wave_inputs import binary_masks

    trains = [np.array([]) for _ in range(16)]
    trains[0] = [59.99, 60., 60.03, np.nextafter(60.1, 0), 60.2, 899.99, 900.]
    trains[15] = [60.1, 60.2, 900., 900.01]
    masks = binary_masks(np.concatenate(trains), np.array([len(t) for t in trains]), range(16))
    assert masks.shape == (8400,)
    assert masks.dtype == np.uint16
    assert masks[:3].tolist() == [1, 32768, 32769]
    assert masks[-1] == 1
    assert np.count_nonzero(masks) == 4


def test_loader_verifies_bytes_before_interpreting_hdf5(tmp_path):
    import retinal_wave_inputs as io

    with io.MANIFEST.open() as stream:
        entry = next(csv.DictReader(stream))
    destination = tmp_path / entry['path']
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b'wrong file')
    with pytest.raises(ValueError, match='SHA-256'):
        next(io.load_recordings(tmp_path))


def test_load_recordings_keeps_disk_train_indices_and_acquisition_groups(tmp_path, monkeypatch):
    import retinal_wave_inputs as io

    h5py = pytest.importorskip('h5py')
    source = tmp_path / 'fixture.h5'
    with h5py.File(source, 'w') as archive:
        # 17 trains across 16 sites. Only the earlier of the two trains on site 0 is observed.
        archive['epos'] = np.array([list(range(16)) + [0], [0] * 17])
        archive['sCount'] = [1] + [0] * 14 + [1, 1]
        archive['spikes'] = [60., 60.1, 61.]
    manifest = tmp_path / 'fixture.csv'
    with manifest.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=['study', 'group', 'recording', 'path', 'sha256'])
        writer.writeheader()
        writer.writerow(dict(study='fixture-study', group='group', recording='recording', path=source.name,
                             sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
    monkeypatch.setattr(io, 'MANIFEST', manifest)
    (study, group, name, masks), = io.load_recordings(tmp_path)
    assert (study, group, name) == ('fixture-study', 'group', 'recording')
    assert masks[:2].tolist() == [1, 2]
    assert np.count_nonzero(masks) == 2
