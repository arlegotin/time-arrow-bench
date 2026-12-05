import csv
import gzip
import hashlib
import json

import pytest

from scripts import colloid_reference as ref
from scripts.run_colloid_transfer import write_rows


def make_stage(out, stage, recordings):
    path = out / stage
    path.mkdir()
    ledger, scores = [], []
    for date, condition, parent, movie, tracks in recordings:
        for i, velocity, sine in tracks:
            ident = dict(date=date, condition=condition, parent_recording=parent, recording=movie, particle_id=i)
            ledger.append(dict(ident, eligible=velocity is not None))
            if velocity is None:
                continue
            for metric in ref.METRICS:
                score = velocity if metric == "unwrapped.velocity" else sine
                scores.append(dict(ident, variant="nominal", metric=metric, score=score, correct=99))
    write_rows(path / "eligibility.csv", ledger, tuple(ledger[0]))
    write_rows(path / "track_scores.csv.gz", scores[::-1], tuple(scores[0]))
    if stage == "develop":
        (path / "freeze.json").write_text('{"development_date":"2811"}')


def records(date):
    return [(date, "driven", "10", "10a", [(1,-2,1), (2,-1,-1), (3,-1,0), (4,None,None)]),
            (date, "driven", "10", "10b", [(1,2,-1), (2,1,1)]),
            (date, "passive", "20", "20", [(1,-2,1), (2,-1,1)])]


def test_hash_selection_excludes_reference_and_keeps_denominators(tmp_path):
    make_stage(tmp_path, "develop", records("2811"))
    study = ref.run_stage("develop", tmp_path)
    ledger = list(csv.DictReader((study / "reference_tracks.csv").open()))
    a = next(r for r in ledger if r["recording"] == "10a")
    anchor = min(range(1,4), key=lambda k: hashlib.sha256(f"time-arrow-reference-v1/10a/{k}".encode()).digest())
    assert int(a["reference_particle_id"]) == anchor
    assert (a["all_tracks"], a["eligible"], a["scored"], a["direction"]) == ("4","3","2","-1")
    rec = list(csv.DictReader((study / "recording_accuracy.csv").open()))
    test = next(r for r in rec if r["recording"] == "10a" and r["metric"] == "sparse.sine")
    assert float(test["accuracy"]) == sum(x for i,x in [(1,0),(2,1),(3,.5)] if i != anchor)/2
    acc = json.loads((study / "accuracy.json").read_text())
    assert acc["2811"]["driven"]["nominal"]["unwrapped.velocity"] == 1
    assert json.loads((study / "freeze.json").read_text())["selected_sparse_comparator"] == "sparse.sine"
    assert ref.verify(tmp_path) == ["develop"]
    with pytest.raises(FileExistsError):
        ref.run_stage("develop", tmp_path)


def test_zero_reference_and_singleton_recordings_invalidate_date_without_dropping_cases(tmp_path):
    make_stage(tmp_path, "develop", records("2811"))
    ref.run_stage("develop", tmp_path)
    held = records("2911") + [
        ("2911","driven","11","11",[(1,0,1),(2,0,-1)]),
        ("2911","passive","21","21",[(1,1,1)])]
    make_stage(tmp_path, "evaluate", held)
    target = ref.run_stage("evaluate", tmp_path)
    date = json.loads((target / "date_status.json").read_text())["2911"]
    assert date["complete"] is False
    assert sorted(date["unscorable_recordings"]) == ["11","21"]
    assert date["all_tracks"] == 11 and date["eligible"] == 10 and date["scored"] == 4
    assert json.loads((target / "accuracy.json").read_text())["2911"] == {}
    assert ref.verify(tmp_path) == ["develop","evaluate"]
    (target/"accuracy.json").write_text("{}")
    with pytest.raises(ValueError, match="replay"):
        ref.verify(tmp_path)
