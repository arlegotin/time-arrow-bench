"""Evaluate retained particle phases with a development-date freeze and raw-data replay."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from statistics import median, mean
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import beta

from time_arrow_challenge.acquisition import phase_schedule, principal_current, sector_current, signed_sine
from time_arrow_challenge.colloids import extract_movie

DEVELOP = "2811"
HELDOUT = ("2911", "3011", "0112")
SCHEDULES = ("sparse", "burst", "regular")
SPARSE_METRICS = ("sparse.sine", "sparse.principal", "sparse.sector")
PERIOD = 4.135
HORIZON_S = 558.
VARIANTS = {
    "nominal": (1., 0.),
    "half_sector": (1., np.pi / 8),
    "short_period": (.99, 0.),
    "long_period": (1.01, 0.),
}
SOURCE = Path(__file__).resolve().parents[1]
PHASE = SOURCE / "protocols/phase_budget_v1.json"
MANIFEST = SOURCE / "inputs/colloids_13908799.json"
GATE = SOURCE / "results/phase_benchmark/gate.json"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def save_json(path, value):
    path.write_bytes(json_bytes(value))


def union_frames():
    return np.unique(np.concatenate([phase_schedule(name)[0] for name in SCHEDULES]))


def layouts():
    union = union_frames()
    result = {}
    for name in SCHEDULES:
        frames, pairs = phase_schedule(name)
        result[name] = np.searchsorted(union, frames), pairs
    return result


def measure(x_um, schedules=None):
    """The classifier only sees retained phase values. Unwrapped velocity is a separate reference."""
    x = np.asarray(x_um, dtype=float)
    schedules = layouts() if schedules is None else schedules
    result = {}
    for variant, (scale, origin) in VARIANTS.items():
        scores = {}
        for name, (idx, pairs) in schedules.items():
            phase = np.remainder((2 * np.pi / (PERIOD * scale)) * x[idx], 2 * np.pi)
            scores[name + ".sine"] = float(signed_sine(phase, pairs))
            scores[name + ".principal"] = float(principal_current(phase))
            scores[name + ".sector"] = float(sector_current(phase, origin=origin))
        if variant == "nominal":
            scores["unwrapped.velocity"] = float((x[-1] - x[0]) / HORIZON_S)
        result[variant] = scores
    return result


def correctness(score, direction):
    return (1 + direction * int(np.sign(score))) / 2


def select_sparse(scores):
    return max(SPARSE_METRICS, key=scores.__getitem__)


def accuracies(rows, field="correct"):
    """Equal weights for tracks within segment, segments within parent, and parents within date."""
    segment = defaultdict(list)
    for r in rows:
        key = tuple(r[k] for k in ("date", "condition", "variant", "metric", "parent_recording", "recording"))
        segment[key].append(r[field])
    parent = defaultdict(list)
    for key, values in segment.items():
        parent[key[:-1]].append(mean(values))
    dates = defaultdict(list)
    for key, values in parent.items():
        dates[key[:-1]].append(mean(values))
    out = {}
    for (date, condition, variant, metric), values in sorted(dates.items()):
        out.setdefault(date, {}).setdefault(condition, {}).setdefault(variant, {})[metric] = mean(values)
    return out


def triage(accuracy, comparator):
    primary, rival, passive = {}, {}, {}
    for date in HELDOUT:
        group = accuracy.get(date, {})
        if not {"driven", "passive"} <= group.keys():
            continue
        a = group["driven"]["nominal"]
        primary[date] = a["burst.sine"] - a["sparse.sine"]
        rival[date] = a["burst.sine"] - a[comparator]
        passive[date] = group["passive"]["nominal"]["burst.sine"]
    complete = len(primary) == len(HELDOUT)
    return {
        "complete": complete, "gain_by_date": primary, "gain_vs_selected_by_date": rival,
        "burst_passive_accuracy_by_date": passive,
        "passes_numerical_screen": bool(complete and median(primary.values()) >= .05
            and sum(v > 0 for v in primary.values()) >= 2 and median(rival.values()) > 0
            and abs(median(passive.values()) - .5) <= .10),
    }


def quality_checks(diagnostics):
    """Fixed descriptive screens for gross nonstationarity or eligibility loss."""
    flagged = {}
    for recording in diagnostics:
        reasons = []
        thirds = recording["diagnostics"]["thirds"]
        if recording["n_eligible"] == 0:
            reasons.append("no eligible tracks")
        if any(t["n_tracks_with_velocity"] == 0 or t["observed_rows"] == 0 for t in thirds):
            reasons.append("incomplete thirds")
        else:
            phase_tv = sum(abs(a-b) for a,b in zip(thirds[0]["phase_fraction"],
                                                  thirds[-1]["phase_fraction"], strict=True)) / 2
            velocity = [t["mean_track_velocity_um_s"] for t in thirds]
            dropout = [t["dropout_fraction"] for t in thirds]
            if phase_tv >= .20:
                reasons.append("early-late phase TV >= 0.20")
            if max(velocity) - min(velocity) >= .028:
                reasons.append("third velocity spread >= 0.028 um/s")
            if max(dropout) - min(dropout) >= .20:
                reasons.append("third dropout spread >= 0.20")
        if reasons:
            flagged[recording["recording"]] = reasons
    return flagged


def recording_rows(rows):
    groups = defaultdict(list)
    fields = ("date", "condition", "parent_recording", "recording", "variant", "metric")
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row["correct"])
    result = []
    for key, credits in sorted(groups.items()):
        result.append(dict(zip(fields, key, strict=True), tracks=len(credits), accuracy=mean(credits)))
    return result


def write_rows(path, rows, columns):
    with ExitStack() as stack:
        if path.suffix == ".gz":
            raw = stack.enter_context(path.open("wb"))
            zipped = stack.enter_context(gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0))
            stream = stack.enter_context(io.TextIOWrapper(zipped, encoding="utf-8", newline=""))
        else:
            stream = stack.enter_context(path.open("w", newline=""))
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def require_gate(path, protocol):
    result = json.loads(path.read_bytes())
    if (result.get("protocol_sha256") != digest(protocol) or result.get("passed") is not True
            or result.get("groups_per_condition") != 1000):
        raise ValueError("synthetic gate failed or protocol/group count differs")
    for name in SCHEDULES:
        check = result.get("schedules", {}).get(name, {})
        k = check.get("rejections")
        if type(k) is not int or not 0 <= k < 1000:
            raise ValueError(f"{name} synthetic null count missing or invalid")
        upper = float(beta.ppf(.95, k+1, 1000-k))
        if (check.get("passed") is not True or upper > .08 or
                not np.isclose(check.get("upper_95", -1), upper, rtol=0, atol=1e-12)):
            raise ValueError(f"{name} synthetic null bound differs or exceeds the protocol")
    return digest(path)


def load_freeze(out):
    path = out / "develop" / "freeze.json"
    if not path.is_file():
        raise ValueError("develop freeze is missing")
    return json.loads(path.read_bytes())


def metadata_fingerprint(manifest):
    # Local SHA-256 values may be added after prefetch. The dated mapping,
    # physical units and the source archive's own MD5 values are fixed here.
    data = json.loads(manifest.read_bytes())
    files = [{k: v for k, v in f.items() if k != "sha256"} for f in data["files"]]
    return hashlib.sha256(json_bytes(files)).hexdigest()


def rules_fingerprint(protocol, manifest):
    settings = json.loads(protocol.read_bytes())
    physical = settings.get("physical", {})
    if (settings.get("fps") != 25 or settings.get("reads") != 32 or
            settings.get("horizon_frames") != 13950 or settings.get("lag_frames") != 75 or
            physical.get("period_um") != PERIOD or physical.get("development_date") != DEVELOP or
            tuple(physical.get("held_out_dates", ())) != HELDOUT):
        raise ValueError("unsupported physical protocol settings")
    return {
        "phase_protocol_sha256": digest(protocol),
        "metadata_sha256": metadata_fingerprint(manifest),
        "analysis_sha256": digest(Path(__file__)),
        "reader_sha256": digest(SOURCE / "src/time_arrow_challenge/colloids.py"),
        "circular_sha256": digest(SOURCE / "src/time_arrow_challenge/circular.py"),
        "acquisition_sha256": digest(SOURCE / "src/time_arrow_challenge/acquisition.py"),
    }


def observe(files, cache):
    offsets, schedule_layouts = union_frames(), layouts()
    scores, ledger, diagnostics = [], [], []
    for entry in files:
        labels = {key: entry[key] for key in ("date", "condition", "parent_recording", "recording")}
        if entry["frame_rate_hz"] != 25 or entry["um_per_pixel"] != .24:
            raise ValueError("unexpected Dieball acquisition units")
        path = cache / entry["name"]
        coin = hashlib.sha256(("time-arrow-20261205/" + entry["name"]).encode()).digest()[0] % 2
        sample = extract_movie(path, entry, offsets, coin)
        diag = {key: value for key, value in sample.items() if key != "tracks"}
        diagnostics.append(diag | labels | {"name": entry["name"], "coin": coin})
        for t in sample["tracks"]:
            track = dict(labels, particle_id=t["particle_id"])
            ledger.append(dict(track, eligible=t["eligible"], reason=t["reason"],
                               observed_union_frames=t["observed_union_frames"]))
            if t["eligible"]:
                for variant, metrics in measure(t["x_um"], schedule_layouts).items():
                    for metric, score in metrics.items():
                        scores.append(dict(track, variant=variant, metric=metric, score=score))
    return scores, ledger, diagnostics


def choose_direction(scores):
    by_condition = accuracies(scores, "score").get(DEVELOP, {})
    if not {"driven", "passive"} <= by_condition.keys():
        raise ValueError("development recordings missing eligible driven/passive tracks")
    drift = {key: vals["nominal"]["unwrapped.velocity"] for key, vals in by_condition.items()}
    active, passive = drift["driven"], drift["passive"]
    # About 12 periods in 30 minutes is ~0.028 um/s. The screen only checks
    # measurement units, coordinate convention and gross separation of the two conditions.
    ok = .007 <= abs(active) <= .10 and abs(passive) < abs(active) / 2
    return (1 if active > 0 else -1), drift, bool(ok)


def study_stage(stage, manifest, protocol, cache, out, gate=GATE):
    if stage not in ("develop", "evaluate"):
        raise ValueError("unknown physical study stage")
    target = out / stage
    if target.exists():
        raise FileExistsError(f"stage output already exists: {target}")
    out.mkdir(parents=True, exist_ok=True)
    identity = rules_fingerprint(protocol, manifest)
    input_files = [f for f in json.loads(manifest.read_bytes())["files"] if f["kind"] == "trajectory"]
    freeze = None
    if stage == "evaluate":
        freeze = load_freeze(out)
        if freeze["rules"] != identity or not freeze["transport_screen"]:
            raise ValueError("development rules changed or transport screen failed")
        gate_sha = require_gate(gate, protocol)
    selected = [f for f in input_files if (f["date"] == DEVELOP) == (stage == "develop")]
    scores, ledger, diagnostics = observe(selected, cache)
    if stage == "develop":
        direction, drift, transport_screen = choose_direction(scores)
    else:
        direction = freeze["direction"]
    for row in scores:
        row["correct"] = correctness(row["score"], direction)
    accuracy = accuracies(scores)
    with TemporaryDirectory(dir=out, prefix=".transfer-") as tmp:
        stage_dir = Path(tmp) / stage
        stage_dir.mkdir()
        common = ("date", "condition", "parent_recording", "recording", "particle_id")
        write_rows(stage_dir / "track_scores.csv.gz", scores, (*common, "variant", "metric", "score", "correct"))
        write_rows(stage_dir / "eligibility.csv", ledger, (*common, "eligible", "reason", "observed_union_frames"))
        write_rows(stage_dir / "recording_accuracy.csv", recording_rows(scores),
                   (*common[:-1], "variant", "metric", "tracks", "accuracy"))
        save_json(stage_dir / "recordings.json", diagnostics)
        save_json(stage_dir / "quality_flags.json", quality_checks(diagnostics))
        save_json(stage_dir / "accuracy.json", accuracy)
        if stage == "develop":
            comparator = select_sparse(accuracy[DEVELOP]["driven"]["nominal"])
            save_json(stage_dir / "freeze.json", {
                "development_date": DEVELOP, "heldout_dates": HELDOUT, "rules": identity,
                "direction": direction, "transport_screen": transport_screen, "development_velocity_um_s": drift,
                "selected_sparse_comparator": comparator,
                "development_file_sha256": {d["name"]: d["sha256"] for d in diagnostics},
            })
        else:
            result = triage(accuracy, freeze["selected_sparse_comparator"])
            result["large_between_date_spread"] = (max(result["gain_by_date"].values()) -
                min(result["gain_by_date"].values()) > .20) if result["complete"] else None
            result["flagged_matched_recordings"] = quality_checks(
                [r for r in diagnostics if r["date"] in HELDOUT])
            result.update(gate_sha256=gate_sha, freeze_sha256=digest(out / "develop/freeze.json"))
            save_json(stage_dir / "triage.json", result)
        stage_dir.rename(target)
    return target


def verify(out, manifest, protocol, cache, gate):
    with TemporaryDirectory(prefix="colloid-replay-") as temp:
        rebuilt = Path(temp)
        for stage in ("develop", "evaluate"):
            study_stage(stage, manifest, protocol, cache, rebuilt, gate)
            actual = {f.name: digest(f) for f in (out / stage).iterdir() if f.is_file()}
            expected = {f.name: digest(f) for f in (rebuilt / stage).iterdir() if f.is_file()}
            if actual != expected:
                raise ValueError(f"{stage} physical replay differs")
    return "Verified both study stages from the pinned coordinate files"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stage", choices=("develop", "evaluate"))
    mode.add_argument("--verify", type=Path, metavar="OUT")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--protocol", type=Path, default=PHASE)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--gate", type=Path, default=GATE)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.verify:
        print(verify(args.verify, args.manifest, args.protocol, args.cache, args.gate))
    elif args.out is None:
        parser.error("--stage requires --out")
    else:
        print(study_stage(args.stage, args.manifest, args.protocol, args.cache, args.out, args.gate))


if __name__ == "__main__":
    main()

