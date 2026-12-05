import hashlib

import numpy as np
import pytest


def test_download_verifies_existing_bytes_without_network(tmp_path):
    from scripts.fetch_colloids import fetch
    data = b"pinned file"
    path = tmp_path / "example.dat"
    path.write_bytes(data)
    expected = hashlib.sha256(data).hexdigest()
    entry = dict(name=path.name, bytes=len(data), md5=hashlib.md5(data).hexdigest(),
                 sha256=expected, url="https://zenodo.org/api/records/13908799/files/example.dat/content")
    assert fetch(entry, tmp_path) == expected
    path.write_bytes(b"edited file")
    with pytest.raises(ValueError, match="checksum"):
        fetch(entry, tmp_path)


@pytest.fixture
def metadata():
    return dict(recording="a", first_frame=1, last_frame=10, um_per_pixel=.24,
                coordinate_units=["pixel", "pixel"], frame_unit="frame",
                frame_rate_hz=25., field_pixels=[1280, 1024])


def save_rows(tmp_path, rows):
    path = tmp_path / "movie.dat"
    path.write_text("".join(f"{x} {y} {t} {i}\n" for x, y, t, i in rows))
    return path


def test_interleaved_unsorted_ids_and_fractional_syntax(tmp_path, metadata, monkeypatch):
    from time_arrow_challenge import colloids
    from time_arrow_challenge.colloids import iter_tracks
    # Multiple chunks contain the same IDs in out-of-order frame ranges.
    monkeypatch.setattr(colloids, "_READ_BYTES", 13)
    rows = [(24, 5, "6.0", "7.0"), (12, 4, 1, 3), (0, 8, 1, 7), (22, 6, 3, 3)]
    path = save_rows(tmp_path, rows)
    tracks = list(iter_tracks(path, metadata))
    assert [(t.recording, t.particle_id) for t in tracks] == [("a", 3), ("a", 7)]
    assert tracks[1].frames.tolist() == [1, 6]
    np.testing.assert_allclose(tracks[1].x_um, np.array([0,24]) * .24)
    np.testing.assert_allclose(tracks[1].y_um, np.array([8,5]) * .24)
    assert list(iter_tracks(path, dict(metadata, recording="b")))[0].recording == "b"


@pytest.mark.parametrize("value", ["6.1", "3.000000000000000000001", "nan", "7e40"])
@pytest.mark.parametrize("column", [2,3])
def test_bad_integer_never_rounded(tmp_path, metadata, value, column):
    from time_arrow_challenge.colloids import iter_tracks
    row = [12, 0, 6, 1]
    row[column] = value
    with pytest.raises(ValueError):
        list(iter_tracks(save_rows(tmp_path, [row]), metadata))


def test_units_and_source_checksums(tmp_path, metadata):
    from time_arrow_challenge.colloids import extract_movie
    path = save_rows(tmp_path, [(0, 10, i, 1) for i in range(1,11)])
    for changed in [dict(coordinate_units=["pixel","um"]), dict(md5="0" * 32),
                    dict(sha256="0" * 64), dict(frame_unit="s")]:
        with pytest.raises(ValueError):
            extract_movie(path, dict(metadata, **changed), [0,2,4], 0)


def test_common_center_eligibility_dropout_and_velocity(tmp_path, metadata):
    from time_arrow_challenge.colloids import extract_movie
    # 1..10, 4 elapsed intervals -> starts 3 or 4 by a fair external coin.
    rows = [(20+i, 4, i, 1) for i in range(1,11)]
    rows += [(200+i, 200, i, 2) for i in [3,7]]  # cut at both ends, far from boundary
    rows += [(10, 10, i, 3) for i in [3,5,7,9,9]]  # duplicate away from union
    out = extract_movie(save_rows(tmp_path, rows), metadata, [0,2,4], 0)
    assert out["start_frame"] == 3
    assert (out["n_tracks"], out["n_eligible"]) == (3,1)
    first, short, duplicate = out["tracks"]
    assert first["x_um"] == pytest.approx(np.array([23,25,27]) * .24)
    assert short["reason"] == "missing_union_frames" and short["observed_union_frames"] == 2
    assert duplicate["reason"] == "duplicate_frame"
    diag = out["diagnostics"]
    assert diag["n_left_censored"] == diag["n_right_censored"] == 1
    assert diag["n_left_censored_near_edge"] == diag["n_right_censored_near_edge"] == 0
    assert diag["n_invalid_tracks"] == 1
    assert diag["mean_full_track_velocity_um_s"] == pytest.approx(6)
    assert sum(s["observed_rows"] for s in diag["thirds"]) == 12
    assert sum(sum(s["phase_counts"]) for s in diag["thirds"]) == 12
    assert sum(s["expected_rows"] for s in diag["thirds"]) == 20


def test_reflection_commutes_and_axis_is_published(tmp_path, metadata):
    from time_arrow_challenge.colloids import extract_movie
    offsets = [0,2,4]
    rows = [(i**2, 5, i, 1) for i in range(1,11)]
    out = extract_movie(save_rows(tmp_path, rows), metadata, offsets, 0)
    backwards = [(x,y,11-t,p) for x,y,t,p in rows]
    rev = extract_movie(save_rows(tmp_path, backwards), metadata, offsets, 1)
    assert out["start_frame"] == 3 and rev["start_frame"] == 4
    np.testing.assert_array_equal(out["tracks"][0]["x_um"], rev["tracks"][0]["x_um"][::-1])
    reflected = [(1280-x,y,t,p) for x,y,t,p in rows]
    mirrored = extract_movie(save_rows(tmp_path, reflected), metadata, offsets, 0)
    np.testing.assert_allclose(np.diff(out["tracks"][0]["x_um"]), -np.diff(mirrored["tracks"][0]["x_um"]))

def test_completed_partial_is_verified_and_promoted(tmp_path):
    from scripts.fetch_colloids import fetch
    data = b"complete partial"
    partial = tmp_path / "example.dat.part"
    partial.write_bytes(data)
    expected = hashlib.sha256(data).hexdigest()
    entry = dict(name="example.dat", bytes=len(data), md5=hashlib.md5(data).hexdigest(),
                 sha256=expected, url="https://zenodo.org/api/records/13908799/files/example.dat/content")
    assert fetch(entry, tmp_path) == expected
    assert (tmp_path / "example.dat").read_bytes() == data
    assert not partial.exists()


def test_checksum_mismatch_never_promotes_partial(tmp_path):
    from scripts.fetch_colloids import fetch
    data = b"changed bytes"
    (tmp_path / "example.dat.part").write_bytes(data)
    entry = dict(name="example.dat", bytes=len(data), md5="0" * 32,
                 url="https://zenodo.org/api/records/13908799/files/example.dat/content")
    with pytest.raises(ValueError, match="checksum"):
        fetch(entry, tmp_path)
    assert not (tmp_path / "example.dat").exists()
    assert len(list(tmp_path.glob("example.dat.rejected-*"))) == 1


def test_study_manifest_reconciles_source_units_and_workbook_inventory():
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "inputs/colloids_13908799.json").read_bytes())
    files = manifest["files"]
    coords = [f for f in files if f["kind"] == "trajectory"]
    assert sum(f["bytes"] for f in files) == 5697957770
    assert {f["kind"] for f in files} == {"trajectory", "workbook", "format"}
    assert len({f["name"] for f in files}) == 26 and len(coords) == 24
    for condition, source_counts in [("driven", (13,1168)), ("passive", (11,1224))]:
        selected = [f for f in coords if f["condition"] == condition]
        assert (len(selected), sum(f["expected_tracks"] for f in selected)) == source_counts
    matched_dates = {"2811", "2911", "3011", "0112"}
    assert {f["preparation"] for f in coords if f["date"] in matched_dates} == {"2411"}
    assert {f["parent_recording"] for f in coords if f["recording"] in {"464a", "464b"}} == {"464"}
