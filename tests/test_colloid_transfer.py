import json
from pathlib import Path

import numpy as np
import pytest

from scripts import run_colloid_transfer as study


def test_hierarchy_averages_segments_then_parents_and_keeps_dates():
    rows = [
        {"parent_recording": parent, "recording": rec, "date": date, "condition": "driven",
         "variant": "nominal", "metric": "burst.sine", "correct": correct}
        for parent, rec, date, decisions in [
            ("p", "a", "2911", [1., 1., 1.]), ("p", "b", "2911", [0.]),
            ("q", "c", "2911", [0.]), ("s", "d", "3011", [0.5])]
        for correct in decisions
    ]
    table = study.accuracies(rows)
    assert table["2911"]["driven"]["nominal"]["burst.sine"] == 0.25
    assert table["3011"]["driven"]["nominal"]["burst.sine"] == 0.5


def test_all_physical_scores_obey_time_reflection():
    offsets = study.union_frames()
    x = 25. + 0.013 * offsets + 0.2 * np.sin(offsets / 53)
    for variant, metrics in study.measure(x).items():
        reverse = study.measure(x[::-1])[variant]
        assert set(metrics) == set(reverse)
        for key in metrics:
            assert reverse[key] == pytest.approx(-metrics[key], abs=2e-10)
    assert study.measure(x)["nominal"]["unwrapped.velocity"] == pytest.approx((x[-1] - x[0])/558)


def test_ties_and_development_comparator_do_not_use_evaluation():
    assert study.correctness(0, -1) == 0.5
    scores = {"sparse.sine": .76, "sparse.sector": .8, "sparse.principal": .8}
    assert study.select_sparse(scores) == "sparse.principal"


def test_triage_requires_three_paired_dates_and_passive_agreement():
    scores = {d: {condition: {"nominal": {"burst.sine": b, "sparse.sine": s, "sparse.sector": .65}}
                   for condition, b, s in (("driven", .77, .70), ("passive", .5, .52))}
              for d in study.HELDOUT}
    assert study.triage(scores, "sparse.sector")["passes_numerical_screen"]
    scores["2911"]["passive"]["nominal"]["burst.sine"] = .9
    scores["3011"]["passive"]["nominal"]["burst.sine"] = .8
    assert not study.triage(scores, "sparse.sector")["passes_numerical_screen"]
    del scores["0112"]
    assert not study.triage(scores, "sparse.sector")["complete"]


def test_evaluate_requires_frozen_development_and_passing_matching_gate(tmp_path):
    with pytest.raises((ValueError, FileNotFoundError), match="develop|freeze"):
        study.load_freeze(tmp_path)
    protocol = tmp_path / "p.json"
    protocol.write_text("{}")
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps({"passed": True, "protocol_sha256": "not-this-protocol"}))
    with pytest.raises(ValueError):
        study.require_gate(gate, protocol)



def test_full_physical_replay_detects_tampered_scores(tmp_path):
    import hashlib
    offsets = study.union_frames()
    files = []
    for date in (study.DEVELOP, *study.HELDOUT):
        for condition, velocity in (("passive", .001), ("driven", .03)):
            recording = date + condition
            name = recording + ".dat"
            # Single central window, so the midpoint index is integral in either direction.
            frames = np.unique(np.r_[1, 15001, offsets + 526])
            payload = "".join(f"{100 + t*velocity/.24/25:.7f}\t50\t{t}\t1\n" for t in frames).encode()
            (tmp_path / name).write_bytes(payload)
            files.append(dict(name=name, kind="trajectory", recording=recording,
                              parent_recording=recording, date=date, condition=condition,
                              preparation="test", coordinate_units=["pixel","pixel"],
                              frame_unit="frame", um_per_pixel=.24, frame_rate_hz=25.,
                              first_frame=1, last_frame=15001, field_pixels=[1280,1024],
                              expected_tracks=1, bytes=len(payload), md5=hashlib.md5(payload).hexdigest(),
                              sha256=hashlib.sha256(payload).hexdigest()))
    manifest, protocol, gate = [tmp_path / (name + ".json") for name in ("manifest","protocol","gate")]
    manifest.write_text(json.dumps({"files":files}))
    protocol.write_bytes(study.PHASE.read_bytes())
    gate.write_text(json.dumps({"passed":True, "groups_per_condition":1000,
                                "protocol_sha256":study.digest(protocol),
                                "schedules": {s: {"passed":True, "upper_95":.0528711150540179, "rejections":41}
                                              for s in study.SCHEDULES}}))
    out = tmp_path / "out"
    study.study_stage("develop", manifest, protocol, tmp_path, out, gate)
    assert study.load_freeze(out)["direction"] == 1
    study.study_stage("evaluate", manifest, protocol, tmp_path, out, gate)
    assert json.loads((out / "evaluate/triage.json").read_bytes())["complete"]
    assert study.verify(out, manifest, protocol, tmp_path, gate).startswith("Verified")
    (out / "evaluate/accuracy.json").write_text("{}")
    with pytest.raises(ValueError,match="replay differs"):
        study.verify(out, manifest, protocol, tmp_path, gate)
