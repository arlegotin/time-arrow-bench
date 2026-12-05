"""Sensor orientation relative to a reserved track in each physical recording."""

import argparse
import csv
from collections import defaultdict
import gzip
import hashlib
import json
from math import isfinite
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from scripts import run_colloid_transfer as main_study


PROTOCOL = Path(__file__).resolve().parents[1] / "protocols/colloid_reference_v1.json"
METRICS = tuple(json.loads(PROTOCOL.read_bytes())["metrics"])
LABELS = ("date", "condition", "parent_recording", "recording")


def select_reference(recording, ids):
    def rank(particle):
        name = f"time-arrow-reference-v1/{recording}/{particle}".encode()
        return hashlib.sha256(name).digest(), particle
    return min(ids, key=rank, default=None)


def _ident(row):
    raw = row["particle_id"]
    particle = int(raw)
    if str(particle) != raw:
        raise ValueError(f"noncanonical particle ID {raw!r}")
    return tuple(row[k] for k in LABELS), particle


def summarize(main, stage):
    # Finish the entire value-independent selection before opening the score file.
    groups = defaultdict(dict)
    dates = set()
    with (main / "eligibility.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            labels, particle = _ident(row)
            if (labels[0] == "2811") != (stage == "develop"):
                raise ValueError("unexpected date for study stage")
            if particle in groups[labels] or row["eligible"] not in ("True", "False"):
                raise ValueError("duplicate or malformed eligibility entry")
            groups[labels][particle] = row["eligible"] == "True"
            dates.add(labels[0])
    if not groups:
        raise ValueError("empty eligibility ledger")
    anchors = {key: select_reference(key[-1], [i for i, ok in group.items() if ok])
               for key, group in groups.items()}
    scores = defaultdict(dict)
    with gzip.open(main / "track_scores.csv.gz", "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["variant"] != "nominal":
                continue
            labels, particle = _ident(row)
            if not groups.get(labels, {}).get(particle, False):
                raise ValueError("score belongs to a missing or ineligible track")
            track = scores[labels, particle]
            metric, score = row["metric"], float(row["score"])
            if metric not in METRICS or metric in track or not isfinite(score):
                raise ValueError("duplicate, unexpected or nonfinite nominal score")
            track[metric] = score

    ledger, movie_rows, credits = [], [], []
    for labels, group in sorted(groups.items()):
        meta = dict(zip(LABELS, labels, strict=True))
        eligible = [i for i, value in group.items() if value]
        anchor = anchors[labels]
        if any(set(scores[labels, i]) != set(METRICS) for i in eligible):
            raise ValueError("eligible track is missing nominal scores")
        velocity = scores[labels, anchor]["unwrapped.velocity"] if anchor is not None else None
        sign = None if velocity is None else int(velocity > 0) - int(velocity < 0)
        reason = "fewer_than_two_eligible" if len(eligible) < 2 else "zero_reference" if sign == 0 else ""
        others = [i for i in eligible if i != anchor]
        ledger.append(meta | dict(all_tracks=len(group), eligible=len(eligible), nonreference=len(others),
                                  scored=0 if reason else len(others), reference_particle_id=anchor,
                                  reference_velocity_um_s=velocity, direction=sign,
                                  reference_position_reads=2 if anchor is not None else 0,
                                  status=reason or "scored"))
        for metric in METRICS:
            values = [] if reason else [main_study.correctness(scores[labels, i][metric], sign) for i in others]
            movie_rows.append(meta | dict(metric=metric, eligible=len(eligible), nonreference=len(others),
                                          scored=len(values), accuracy=mean(values) if values else None))
            credits.extend(meta | dict(variant="nominal", metric=metric, correct=c) for c in values)
    acc = main_study.accuracies(credits)
    status = {}
    for date in sorted(dates):
        acc.setdefault(date, {})
        recordings = [r for r in ledger if r["date"] == date]
        bad = [r for r in recordings if r["status"] != "scored"]
        for condition in {r["condition"] for r in bad}:
            acc[date].pop(condition, None)
        status[date] = {k: sum(r[k] for r in recordings)
                        for k in ("all_tracks", "eligible", "nonreference", "scored", "reference_position_reads")}
        missing_conditions = (sorted({"driven", "passive"} - {r["condition"] for r in recordings})
                              if date in (main_study.DEVELOP, *main_study.HELDOUT) else [])
        status[date].update(complete=not bad and not missing_conditions, missing_conditions=missing_conditions,
                            recordings=len(recordings), unscorable_recordings=[r["recording"] for r in bad])
    return ledger, movie_rows, status, acc


def fingerprints(out):
    return {"reference_protocol_sha256": main_study.digest(PROTOCOL),
            "reference_analysis_sha256": main_study.digest(Path(__file__)),
            "main_analysis_sha256": main_study.digest(Path(main_study.__file__)),
            "main_freeze_sha256": main_study.digest(out / "develop/freeze.json"),
            "main_development_scores_sha256": main_study.digest(out / "develop/track_scores.csv.gz"),
            "main_development_eligibility_sha256": main_study.digest(out / "develop/eligibility.csv")}


def _compare(actual, expected):
    def files(path):
        return {f.name: f.read_bytes() for f in path.iterdir() if f.is_file()}
    if files(actual) != files(expected):
        raise ValueError(f"supplemental {actual.name} replay differs")


def _generate(stage, out, directory, dev_lock=None):
    main = out / stage
    identity = fingerprints(out)
    if stage == "evaluate" and (dev_lock is None or dev_lock["rules"] != identity):
        raise ValueError("supplemental freeze differs from the current rules or main development evidence")
    ledger, recordings, status, acc = summarize(main, stage)
    main_study.write_rows(directory / "reference_tracks.csv", ledger, tuple(ledger[0]))
    main_study.write_rows(directory / "recording_accuracy.csv", recordings, tuple(recordings[0]))
    main_study.save_json(directory / "date_status.json", status)
    main_study.save_json(directory / "accuracy.json", acc)
    input_hashes = {name: main_study.digest(main / name) for name in ("eligibility.csv", "track_scores.csv.gz")}
    if stage == "develop":
        dev = acc.get("2811", {}).get("driven", {}).get("nominal")
        comparator = main_study.select_sparse(dev) if dev and status["2811"]["complete"] else None
        main_study.save_json(directory / "freeze.json", dict(
            rules=identity, selected_sparse_comparator=comparator, development_date="2811",
            heldout_dates=main_study.HELDOUT, exploratory_on_development=True, primary_inputs=input_hashes))
    else:
        comparator = dev_lock["selected_sparse_comparator"]
        contrasts = {}
        for date in main_study.HELDOUT:
            if date not in status or not status[date]["complete"] or comparator is None:
                contrasts[date] = None
                continue
            active = acc[date]["driven"]["nominal"]
            contrasts[date] = dict(burst_minus_sparse_sine=active["burst.sine"]-active["sparse.sine"],
                                   burst_minus_selected_sparse=active["burst.sine"]-active[comparator],
                                   passive_burst_sine=acc[date]["passive"]["nominal"]["burst.sine"])
        main_study.save_json(directory / "comparisons.json", dict(
            selected_sparse_comparator=comparator, heldout_date_contrasts=contrasts, primary_inputs=input_hashes,
            development_lock_sha256=hashlib.sha256(main_study.json_bytes(dev_lock)).hexdigest()))


def _check_development(out):
    actual = out / "reference/develop"
    with TemporaryDirectory() as tmp:
        _generate("develop", out, Path(tmp))
        _compare(actual, Path(tmp))
    return json.loads((actual / "freeze.json").read_bytes())


def run_stage(stage, out):
    if stage not in ("develop", "evaluate"):
        raise ValueError("unknown supplemental study stage")
    out = Path(out)
    parent = out / "reference"
    parent.mkdir(exist_ok=True)
    target = parent / stage
    if target.exists():
        raise FileExistsError(f"supplemental stage already exists: {target}")
    lock = _check_development(out) if stage == "evaluate" else None
    with TemporaryDirectory(dir=parent) as tmp:
        staging = Path(tmp) / stage
        staging.mkdir()
        _generate(stage, out, staging, lock)
        staging.rename(target)
    return target


def verify(out):
    out = Path(out)
    lock = _check_development(out)
    stages = ["develop"]
    target = out / "reference/evaluate"
    if target.exists():
        with TemporaryDirectory() as tmp:
            _generate("evaluate", out, Path(tmp), lock)
            _compare(target, Path(tmp))
        stages.append("evaluate")
    return stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stage", choices=("develop", "evaluate"))
    mode.add_argument("--verify", type=Path, metavar="OUT")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.verify:
        print("Verified supplemental stages:", ", ".join(verify(args.verify)))
    elif args.out is None:
        parser.error("--stage needs --out")
    else:
        print(run_stage(args.stage, args.out))


if __name__ == "__main__":
    main()
