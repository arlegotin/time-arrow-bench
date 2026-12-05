"""Read archived optical particle tracks and acquire a common movie-centered window."""

from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal
import hashlib
from io import BytesIO
from pathlib import Path
import tempfile

import numpy as np


_COLUMNS = np.dtype([("x", "f8"), ("y", "f8"), ("frame", "i8"), ("id", "i8")])
_READ_BYTES = 4 << 20
_PERIOD_UM = 4.135
_EDGE_BAND_UM = 3.0


@dataclass
class Track:
    recording: str
    particle_id: int
    frames: np.ndarray
    x_um: np.ndarray
    y_um: np.ndarray
    reason: str


def _integer_token(token):
    """Accept integer-valued decimal/scientific notation without float rounding."""
    number = Decimal(token.decode("ascii"))
    if (not number.is_finite() or number != number.to_integral_value()
            or not -(2 ** 63) <= number < 2 ** 63):
        raise ValueError(f"invalid integer field {token!r}")
    return int(number)


def _parse_block(data):
    options = dict(dtype=_COLUMNS, comments=None, ndmin=1, encoding="bytes")
    try:
        # The published files use ordinary integers. Native int handles these
        # faster than Decimal. NumPy's default integer parser can truncate floats.
        return np.loadtxt(BytesIO(data), converters={2: int, 3: int}, **options)
    except (ValueError, OverflowError):
        return np.loadtxt(BytesIO(data), converters={2: _integer_token, 3: _integer_token},
                          **options)


def _check_units(metadata):
    if (list(metadata["coordinate_units"]) != ["pixel", "pixel"]
            or metadata["frame_unit"] != "frame"
            or not np.isfinite(metadata["um_per_pixel"]) or metadata["um_per_pixel"] <= 0
            or not np.isfinite(metadata["frame_rate_hz"]) or metadata["frame_rate_hz"] <= 0):
        raise ValueError("invalid or mixed source units/calibration")
    if metadata["first_frame"] > metadata["last_frame"]:
        raise ValueError("empty movie frame range")


@contextmanager
def _partition(path, metadata):
    """Hash the unmodified bytes and spill per-particle runs to bounded disk storage."""
    _check_units(metadata)
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with tempfile.TemporaryDirectory(prefix="colloid-tracks-") as directory:
        files = {}
        byte_count = 0
        with Path(path).open("rb") as source:
            while data := source.read(_READ_BYTES):
                if not data.endswith(b"\n"):
                    data += source.readline()
                sha.update(data)
                md5.update(data)
                byte_count += len(data)
                rows = _parse_block(data)
                if not rows.size:
                    continue
                ids = rows["id"]
                if np.any(ids[1:] < ids[:-1]):
                    rows = rows[np.argsort(ids, kind="stable")]
                    ids = rows["id"]
                breaks = np.flatnonzero(ids[1:] != ids[:-1]) + 1
                for run in np.split(rows, breaks):
                    particle = int(run["id"][0])
                    slot = files.setdefault(particle, Path(directory) / str(particle))
                    with slot.open("ab") as dest:
                        run.tofile(dest)
        hashes = {"sha256": sha.hexdigest(), "md5": md5.hexdigest()}
        if (any(metadata.get(k) and metadata[k] != value for k, value in hashes.items())
                or ("bytes" in metadata and metadata["bytes"] != byte_count)):
            raise ValueError(f"{path}: source checksum or size differs from manifest")
        yield files, hashes


def _tracks(files, metadata):
    scale = metadata["um_per_pixel"]
    for particle, slot in sorted(files.items()):
        rows = np.fromfile(slot, dtype=_COLUMNS)
        if np.any(rows["frame"][1:] < rows["frame"][:-1]):
            rows = rows[np.argsort(rows["frame"], kind="stable")]
        frames = rows["frame"]
        reason = ""
        if np.any(frames[1:] == frames[:-1]):
            reason = "duplicate_frame"
        elif frames[0] < metadata["first_frame"] or frames[-1] > metadata["last_frame"]:
            reason = "outside_movie_frames"
        elif not np.isfinite(rows["x"]).all() or not np.isfinite(rows["y"]).all():
            reason = "nonfinite_coordinate"
        yield Track(metadata["recording"], particle, frames, rows["x"] * scale,
                    rows["y"] * scale, reason)


def iter_tracks(path, file_metadata):
    """Yield identified, frame-sorted tracks in µm, retaining a reason for invalid tracks."""
    with _partition(path, file_metadata) as (files, _):
        yield from _tracks(files, file_metadata)


def _thirds(first, last):
    edges = [first + ((last - first + 1) * i) // 3 for i in range(4)]
    return [dict(third=label, first_frame=a, last_frame=b - 1, phase_counts=np.zeros(8, int),
                 observed_rows=0, n_tracks_present=0, velocities=[])
            for label, a, b in zip(("early", "middle", "late"), edges, edges[1:])]


def _diagnose(track, meta, thirds, counts):
    frames, x, y = track.frames, track.x_um, track.y_um
    width, height = np.asarray(meta["field_pixels"]) * meta["um_per_pixel"]
    outside = (x < 0) | (x > width) | (y < 0) | (y > height)
    counts["n_coordinates_outside_field"] += int(np.count_nonzero(outside))
    # Endpoints near a nominal boundary are a proxy. Archived data contain no
    # raw video, detections of discarded tracks, or cause-of-loss annotations.
    for side, index, boundary in [("left", 0, "first_frame"), ("right", -1, "last_frame")]:
        near = min(x[index], width-x[index], y[index], height-y[index]) <= _EDGE_BAND_UM
        counts["n_endpoints_near_edge"] += int(near)
        if frames[index] != meta[boundary]:
            counts[f"n_{side}_censored"] += 1
            counts[f"n_{side}_censored_near_edge"] += int(near)
    for third in thirds:
        lo = frames.searchsorted(third["first_frame"])
        hi = frames.searchsorted(third["last_frame"], side="right")
        if hi <= lo:
            continue
        third["n_tracks_present"] += 1
        third["observed_rows"] += int(hi - lo)
        bins = np.floor((x[lo:hi] % _PERIOD_UM) * (8 / _PERIOD_UM)).astype(int) % 8
        third["phase_counts"] += np.bincount(bins, minlength=8)
        if hi > lo + 1:
            velocity = (x[hi-1] - x[lo]) * meta["frame_rate_hz"] / (frames[hi-1] - frames[lo])
            third["velocities"].append(float(velocity))


def extract_movie(path, metadata, offsets, coin):
    """Return coordinates at the union of schedule offsets plus a recording-level ledger.

    Movie bounds are metadata. The independent coin chooses between the two
    equally centered starts; its complement gives the exactly reflected window.
    Every schedule must use the same returned eligible tracks and start.
    """
    offsets = np.asarray(offsets)
    if (offsets.ndim != 1 or offsets.dtype.kind not in "iu" or not len(offsets)
            or offsets[0] != 0 or np.any(offsets[1:] <= offsets[:-1])):
        raise ValueError("union offsets must be increasing integers starting at zero")
    if coin not in (0, 1):
        raise ValueError("centering coin must be zero or one")
    first, last = metadata["first_frame"], metadata["last_frame"]
    slack = last - first - int(offsets[-1])
    if slack < 0:
        raise ValueError("schedule exceeds movie frame range")
    start = first + slack // 2 + (slack % 2) * int(coin)
    requested = start + offsets
    records, velocities = [], []
    observed_first, observed_last = None, None
    thirds = _thirds(first, last)
    diagnostics = dict(n_invalid_tracks=0, n_left_censored=0, n_right_censored=0,
                       n_left_censored_near_edge=0, n_right_censored_near_edge=0,
                       n_endpoints_near_edge=0, n_coordinates_outside_field=0,
                       edge_band_um=_EDGE_BAND_UM)
    with _partition(path, metadata) as (files, hashes):
        for track in _tracks(files, metadata):
            frames = track.frames
            lo, hi = int(frames[0]), int(frames[-1])
            observed_first = min(lo, observed_first) if observed_first is not None else lo
            observed_last = max(hi, observed_last) if observed_last is not None else hi
            indices = np.searchsorted(frames, requested)
            matched = frames[np.minimum(indices, frames.size - 1)] == requested
            n_match = int(matched.sum())
            reason = track.reason
            if reason:
                diagnostics["n_invalid_tracks"] += 1
            else:
                _diagnose(track, metadata, thirds, diagnostics)
                if len(frames) > 1:
                    velocities.append((track.x_um[-1] - track.x_um[0])
                                      * metadata["frame_rate_hz"] / (hi - lo))
                if n_match < len(requested):
                    reason = "missing_union_frames"
            records.append(dict(particle_id=track.particle_id, first_frame=lo, last_frame=hi,
                                source_rows=len(frames), observed_union_frames=n_match,
                                eligible=not reason, reason=reason,
                                x_um=[] if reason else track.x_um[indices].tolist()))
    n_valid = len(records) - diagnostics["n_invalid_tracks"]
    for third in thirds:
        expected = n_valid * (third["last_frame"] - third["first_frame"] + 1)
        n_observed = third["observed_rows"]
        counts = third["phase_counts"]
        v = third.pop("velocities")
        third.update(expected_rows=expected, phase_counts=counts.tolist(),
                     phase_fraction=(counts / n_observed).tolist() if n_observed else [None]*8,
                     dropout_fraction=(expected - n_observed)/expected if expected else None,
                     mean_track_velocity_um_s=float(np.mean(v)) if v else None,
                     n_tracks_with_velocity=len(v))
    diagnostics.update(thirds=thirds,
                       mean_full_track_velocity_um_s=float(np.mean(velocities)) if velocities else None,
                       n_full_track_velocities=len(velocities),
                       observed_first_frame=observed_first, observed_last_frame=observed_last,
                       expected_tracks=metadata.get("expected_tracks"))
    return dict(**hashes, start_frame=start, union_offsets=offsets.tolist(), n_tracks=len(records),
                n_eligible=sum(r["eligible"] for r in records), tracks=records, diagnostics=diagnostics)
