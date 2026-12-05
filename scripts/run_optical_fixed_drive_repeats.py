"""Transfer version-zero optical and instrument scores across fixed-drive recordings."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from . import check_optical_waveform as waveform
    from . import run_signed_drive_optical as optical
else:
    import check_optical_waveform as waveform
    import run_signed_drive_optical as optical


ROOT = optical.ROOT
PROTOCOL = ROOT / "protocols/optical_fixed_drive_repeats_v1.json"
MANIFEST = ROOT / "inputs/optical_fixed_drive_repeats.json"
PROTOCOL_HASH = "e1171849a7f359cea6d3262064ea37b6b7caecf331afe0e721af1344603bd0e4"
MANIFEST_HASH = "1f8138d778ee5b75fa4faf4323040111996bcc18a2251c2dbea2af09c86d343b"
INSTRUMENTS = {"timing": slice(32, 64), "power_timing": slice(0, 64)}
OUT = ROOT / "results/optical_fixed_drive_repeats"


def location_scale(x):
    return float(np.mean(x)), 0.0 if np.max(x) == np.min(x) else float(np.std(x))


def standardize(values, parameters):
    mean, sd = parameters
    return (values - mean) / sd if sd else np.zeros_like(values)


def instrument_score(model, pairs, cols):
    rows = pairs[:, :, cols]
    return waveform.predict(model, rows.reshape(-1, rows.shape[-1])).reshape(len(pairs), 2)


def develop(pairs):
    split = len(pairs) // 2
    if split < 2:
        raise ValueError("insufficient development pairs")
    candidates, validation = {}, {}
    for name, cols in INSTRUMENTS.items():
        fit, assess = pairs[:split], pairs[split:]
        trial = waveform.fit(fit[:, 0, cols], fit[:, 1, cols])
        scores = instrument_score(trial, assess, cols)
        validation[name] = optical.rank(*scores.T)["auc"]
        candidates[name] = waveform.fit(pairs[:, 0, cols], pairs[:, 1, cols])
    chosen = max(INSTRUMENTS, key=validation.get)
    drive = instrument_score(candidates[chosen], pairs, INSTRUMENTS[chosen])
    return {"selected": chosen, "selection_auc": validation, "fits": candidates,
            "scales": {"instrument": location_scale(drive), "bead32": location_scale(pairs[:, :, 64]),
                       "bead2": location_scale(pairs[:, :, 65])}}


def apply(model, pairs):
    scores = {name: instrument_score(model["fits"][name], pairs, cols)
              for name, cols in INSTRUMENTS.items()}
    drive = scores[model["selected"]]
    scaled = standardize(drive, model["scales"]["instrument"])
    for column, bead, combined in ((64, "bead32", "combined32"), (65, "bead2", "combined2")):
        scores[bead] = pairs[:, :, column]
        scores[combined] = scaled + standardize(scores[bead], model["scales"][bead])
    return scores


def screen(rows, duplicates):
    complete = [row for row in rows if row["status"] == "complete"]
    gain = float(np.mean([row["gain"] for row in complete])) if complete else None
    positive = sum(row["gain"] > 0 for row in complete)
    return {"files_complete": len(complete), "positive_files": positive, "mean_gain": gain,
            "duplicate_cycle_segments": duplicates,
            "passes": len(complete) == 10 and duplicates == 0 and gain > .05 and positive >= 8}


def read_record(cache, member, training_cal, seen):
    data = np.load(cache / member["name"], mmap_mode="r", allow_pickle=False)
    if list(data.shape) != member["shape"] or data.dtype.str != member["dtype"]:
        raise ValueError("source geometry disagrees with manifest")
    bead, power = data[:, 0], data[:, 1]
    if not np.isfinite(bead).all():
        raise ValueError("nonfinite bead position")
    smooth, norm, _, transitions, audit = optical.align(power, .1)
    if not transitions:
        raise ValueError("no aligned pairs")
    cal = training_cal if training_cal is not None else optical.calibrate(bead, power, norm, transitions)
    x, observations, duplicates = [], [], []
    for index, (up, down) in enumerate(transitions):
        raw_hash = hashlib.sha256(memoryview(data[up.start:down.stop+1]).cast("B")).hexdigest()
        key = (member["version"], index)
        if raw_hash in seen:
            duplicates.append({"first": seen[raw_hash], "repeat": key, "sha256": raw_hash})
        else:
            seen[raw_hash] = key
        row = optical.score_pair(bead, smooth, norm, up, down, cal, 10)
        pair = []
        for name, leg in (("up", up), ("down", down)):
            feat = waveform.features(leg, smooth, row[f"primary_{name}"])
            pair.append(np.append(feat, row[f"endpoints_{name}"]))
        x.append(pair)
        observations.append({"version": member["version"], "pair": index, "up_start": up.start,
                             "down_start": down.start, "segment_sha256": raw_hash,
                             "plateau_credit": row["plateau_credit"], "plateau_exclusion": row["plateau_exclusion"]})
    return np.asarray(x), observations, cal, audit, duplicates


def build(cache, destination):
    if (hashlib.sha256(PROTOCOL.read_bytes()).hexdigest() != PROTOCOL_HASH
            or hashlib.sha256(MANIFEST.read_bytes()).hexdigest() != MANIFEST_HASH):
        raise ValueError("protocol or source manifest differs from pinned study")
    members = json.loads(MANIFEST.read_text())["files"]
    if [m["version"] for m in members] != list(range(11)) or len({m["sha256"] for m in members}) != 11:
        raise ValueError("expected eleven distinct pinned source recordings")
    for m in members:
        if not optical.verified(cache / m["name"], m):
            raise ValueError(f"source missing or corrupt: {m['name']}")
    seen = {}
    x, _, cal, audit, duplicates = read_record(cache, members[0], None, seen)
    x = x[optical.TRAIN:]
    old = json.loads((optical.OUTPUT / "summary.json").read_text())["conditions"]
    ref = next(r for r in old if r["amplitude"] == 10 and r["duration_tau_r"] == .1)
    for col, method in ((64, "primary"), (65, "endpoints")):
        if optical.rank(*x[:, :, col].T) != ref["methods"][method]:
            raise ValueError("previous version-zero result did not reproduce")
    model = develop(x)
    fitted = {name: {k: v.tolist() for k, v in fit.items()} for name, fit in model["fits"].items()}
    training = {"version": 0, "sha256": members[0]["sha256"], "pairs_after_calibration": len(x),
                "selection_training_pairs": len(x)//2, "calibration": cal, "alignment": audit,
                "selected": model["selected"], "selection_auc": model["selection_auc"],
                "scales": model["scales"], "fits": fitted}
    rows, evidence = [], []
    for member in members[1:]:
        row = {"version": member["version"], "sha256": member["sha256"]}
        rows.append(row)
        try:
            x, cycles, _, audit, dup = read_record(cache, member, cal, seen)
        except ValueError as exc:
            row.update(status="incomplete", reason=str(exc))
            continue
        duplicates.extend(dup)
        scores = apply(model, x)
        methods = {name: optical.rank(*values.T) for name, values in scores.items()}
        control = [c["plateau_credit"] for c in cycles if c["plateau_credit"] is not None]
        row.update(status="complete", pairs=len(x), alignment=audit, methods=methods,
                   gain=methods["combined32"]["auc"] - methods[model["selected"]]["auc"],
                   plateau=optical.fraction(control))
        for i, cycle in enumerate(cycles):
            for name, values in scores.items():
                cycle[f"{name}_up"], cycle[f"{name}_down"] = (format(v, ".12g") for v in values[i])
            evidence.append(cycle)
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "cycles.csv.gz").open("wb") as stream:
        with gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as zipped:
            with io.TextIOWrapper(zipped, newline="") as output:
                writer = csv.DictWriter(output, fieldnames=list(evidence[0]) if evidence else ["version", "pair"],
                                        lineterminator="\n")
                writer.writeheader()
                writer.writerows(evidence)
    summary = {"protocol_freeze": "ecae8b4", "protocol_sha256": PROTOCOL_HASH, "manifest_sha256": MANIFEST_HASH,
               "training": training, "evaluation": rows, "held_out_pairs": len(evidence), "exact_duplicates": duplicates,
               "screen": screen(rows, len(duplicates))}
    (destination / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=optical.default_cache())
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, default=OUT)
    mode.add_argument("--verify", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as work:
        target = Path(work)
        build(args.cache, target)
        for name in ("summary.json", "cycles.csv.gz"):
            rebuilt = (target / name).read_bytes()
            if args.verify:
                if (args.verify / name).read_bytes() != rebuilt:
                    raise ValueError(f"replay differs: {name}")
            else:
                args.output.mkdir(parents=True, exist_ok=True)
                (args.output / name).write_bytes(rebuilt)
        print("Verified fixed-drive recording transfer." if args.verify else f"Wrote evidence to {args.output}")


if __name__ == "__main__":
    main()
