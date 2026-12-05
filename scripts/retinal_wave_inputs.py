"""Verify and bin wild-type retinal-wave spike trains from GigaDB 10.5524/100089.

The dataset is CC0-1.0. The archive study is Eglen et al. (2014), and the
recording studies are Xu et al. (2011) and Kirkby & Feller (2013). See
https://doi.org/10.1186/2047-217X-3-3 for units, HDF5 schema, and defaults.

Xu recording dates and Kirkby recording numbers identify acquisition groups.
Neither archive supplies a mouse ID. Xu omits meta/cond, which the archive
specifies defaults to control. Kirkby explicitly marks control, with no light
epoch label. summary/duration is ceil(last spike - first spike) for these
files. The observation window uses absolute archived seconds in both studies.
"""

import argparse
import csv
import hashlib
import io
from pathlib import Path
import subprocess
import tempfile

import numpy as np


MANIFEST = Path(__file__).resolve().parents[1] / 'inputs' / 'retinal_waves_v1.csv'
MIRROR = 'sje30/waverepo'
# Manifest blob IDs were resolved from commit a1be18b93979fa2861c8e206472b57500bb7fb92.
PANEL_SIZE = 16
# Dividing integer tenths independently represents the same decimal edge as
# archived timestamps (e.g. 60.3). Repeated floating-point additions drift.
BIN_EDGES_S = np.arange(600, 9001) / 10


def select_panel(epos, size=PANEL_SIZE):
    """Return archived train indices, in deterministic farthest-first order."""
    positions, indices = np.unique(np.asarray(epos, dtype=float).T, axis=0, return_index=True)
    if len(positions) < size:
        raise ValueError(f'panel needs {size} distinct electrodes, found {len(positions)}')
    # np.unique sorts (x, y) lexicographically and keeps the first train at each
    # position. argmax therefore resolves ties by (x, y), including at the seed.
    nearest = np.full(len(positions), np.inf)
    chosen = []
    for _ in range(size):
        i = int(np.argmax(nearest))
        chosen.append(indices[i])
        distances = np.sum((positions - positions[i]) ** 2, axis=1)
        nearest = np.minimum(nearest, distances)
    return chosen


def binary_masks(spikes, counts, panel):
    """Encode each bin's set of firing units in a recording-local uint16 mask."""
    offsets = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
    if offsets[-1] != len(spikes):
        raise ValueError('sCount does not partition the spikes array')
    masks = np.zeros(len(BIN_EDGES_S) - 1, dtype=np.uint16)
    for bit, train in enumerate(panel):
        times = spikes[offsets[train]:offsets[train + 1]]
        bins = np.searchsorted(BIN_EDGES_S, times, side='right') - 1
        occupied = np.unique(bins[(bins >= 0) & (bins < len(masks))])
        masks[occupied] |= np.uint16(1 << bit)
    return masks


def _entries():
    with MANIFEST.open(newline='') as stream:
        yield from csv.DictReader(stream)


def _verified_bytes(cache, entry, fetch=False):
    dest = Path(cache) / entry['path']
    download = fetch and not dest.exists()
    if download:
        endpoint = f"repos/{MIRROR}/git/blobs/{entry['git_blob_sha1']}"
        data = subprocess.check_output(['gh', 'api', '-H', 'Accept: application/vnd.github.raw+json', endpoint])
    else:
        data = dest.read_bytes()
    if hashlib.sha256(data).hexdigest() != entry['sha256']:
        raise ValueError(f'{dest}: SHA-256 mismatch')
    if download:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            partial = Path(tmp) / 'recording.h5'
            partial.write_bytes(data)
            partial.replace(dest)
    return data


def load_recordings(cache):
    """Yield (study, group, recording, masks) from a previously fetched cache."""
    for entry in _entries():
        data = _verified_bytes(cache, entry)
        try:
            import h5py
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError('Reading retinal recordings requires h5py (pip install h5py).') from exc
        with h5py.File(io.BytesIO(data), 'r') as archive:
            panel = select_panel(archive['epos'][()])
            masks = binary_masks(archive['spikes'][()], archive['sCount'][()], panel)
        yield entry['study'], entry['group'], entry['recording'], masks


def main():
    parser = argparse.ArgumentParser(description='Verify the 24 pinned retinal-wave recordings.')
    parser.add_argument('--cache', type=Path, required=True, help='Directory containing the hdf5/ study folders')
    parser.add_argument('--fetch', action='store_true', help='Fetch missing files from the pinned mirror using gh')
    args = parser.parse_args()
    for entry in _entries():
        _verified_bytes(args.cache, entry, fetch=args.fetch)
        print(f"{entry['sha256']}  {entry['path']}")


if __name__ == '__main__':
    main()
