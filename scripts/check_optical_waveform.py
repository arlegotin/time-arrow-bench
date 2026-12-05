"""Replay the exploratory instrument-waveform sensitivity in the optical study."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import run_signed_drive_optical as primary
else:
    import run_signed_drive_optical as primary


PROTOCOL = primary.ROOT / "protocols/optical_drive_waveform_sensitivity.json"
FREEZE = "7e3940ffffc6b9b6af0ebfec5b81beeef42de039"
DIGEST = "0e18d2cd0b6e19442f4bda1557b87997dc92249a8c22e2d3d23420968bcc2e2e"
OUTPUT = primary.OUTPUT / "waveform.json"
# Each 65-column row contains 32 monitor voltages, 31 unsigned sampling
# intervals, one transition width, and one calibrated bead mean square.
FEATURE_SETS = {"pd": slice(0, 32), "timing": slice(32, 64),
                "pd_timing": slice(0, 64), "pd_timing_bead": slice(0, 65)}


def fit(up, down):
    if up.shape != down.shape or up.shape[0] < 2:
        raise ValueError("two equally sized training classes of at least two records required")
    train = np.concatenate((up, down))
    # Repeated identical floats can have a tiny nonzero computed standard
    # deviation when their arithmetic mean rounds. Test exact constancy first.
    keep = train.max(axis=0) != train.min(axis=0)
    varied = train[:, keep]
    center, sd = varied.mean(axis=0), varied.std(axis=0)
    if not keep.any():
        return {"keep": keep, "center": center, "sd": sd, "weights": np.empty(0)}
    a, b = np.split((varied-center)/sd, 2)
    a_mean, b_mean = a.mean(axis=0), b.mean(axis=0)
    residual = np.concatenate((a-a_mean, b-b_mean))
    cov = residual.T @ residual / (len(train)-2)
    weights = np.linalg.solve(.5*cov + .5*np.eye(len(center)), a_mean-b_mean)
    return {"keep": keep, "center": center, "sd": sd, "weights": weights}


def predict(model, data):
    features_z = (data[:, model["keep"]] - model["center"]) / model["sd"]
    return features_z @ model["weights"]


def features(leg, smooth, bead_score):
    return np.r_[smooth[leg.indices], np.abs(np.diff(leg.indices)), leg.stop-leg.start, bead_score]


def read_primary_evidence():
    summary = json.loads((primary.OUTPUT/"summary.json").read_text())
    path = primary.OUTPUT/"decisions.csv.gz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != summary["evidence_csv_gz_sha256"]:
        raise ValueError("primary evidence digest mismatch")
    indexed = {}
    with gzip.open(path, "rt", newline="") as stream:
        for record in csv.DictReader(stream):
            key = (int(record["amplitude"]), float(record["duration_tau_r"]))
            indexed.setdefault(key, []).append(record)
    reference = {(e["amplitude"], e["duration_tau_r"]): e for e in summary["conditions"]}
    return summary, reference, indexed


def evaluate(file, member, reference, evidence):
    amplitude, duration = member["amplitude"], member["duration_tau_r"]
    data = np.load(file, mmap_mode="r", allow_pickle=False)
    if list(data.shape) != member["shape"] or data.dtype.str != member["dtype"]:
        raise ValueError("unrecognized raw trace shape or type")
    smooth, norm, _, pairs, _ = primary.align(data[:, 1], duration)
    calibration = primary.calibrate(data[:, 0], data[:, 1], norm, pairs)
    ntrain = primary.TRAIN
    if calibration != reference["calibration"] or len(pairs) != len(evidence) + ntrain:
        raise ValueError("primary calibration or evaluation population mismatch")
    a, b = [], []
    for i, (up, down) in enumerate(pairs):
        row = primary.score_pair(data[:, 0], smooth, norm, up, down, calibration, amplitude)
        if i >= ntrain:
            checked = evidence[i-ntrain]
            if int(checked["valid_pair_index"]) != i:
                raise ValueError("primary presentation index mismatch")
            for name in ("up", "down"):
                if (row[f"{name}_indices"] != checked[f"{name}_indices"] or
                        row[f"primary_{name}"] != float(checked[f"primary_{name}"]) or
                        any(row[f"{name}_{edge}"] != int(checked[f"{name}_{edge}"]) for edge in ("start", "stop"))):
                    raise ValueError("primary and sensitivity selected different inputs")
        a.append(features(up, smooth, row["primary_up"]))
        b.append(features(down, smooth, row["primary_down"]))
    all_up, all_down = np.stack(a), np.stack(b)
    scores = {}
    for method, columns in FEATURE_SETS.items():
        training_up, training_down = all_up[:ntrain, columns], all_down[:ntrain, columns]
        model = fit(training_up, training_down)
        scores[method] = primary.rank(predict(model, all_up[ntrain:, columns]),
                                      predict(model, all_down[ntrain:, columns]))
        scores[method].update(input_features=training_up.shape[1], retained_features=int(model["keep"].sum()))
    bead = primary.rank(all_up[ntrain:, -1], all_down[ntrain:, -1])
    if reference["methods"]["primary"] != bead:
        raise ValueError("original bead-only ranking did not replay")
    return {"amplitude": amplitude, "duration_tau_r": duration, "bead_group": member["bead_group"],
            "sha256": member["sha256"], "training_pairs": ntrain, "held_out_pairs": len(evidence),
            "held_out_legs_checked_against_primary": 2*len(evidence), "last_training_sample": calibration["last_training_sample"],
            "models": scores, "bead_only": bead,
            "combined_minus_monitor_auc": scores["pd_timing_bead"]["auc"] - scores["pd_timing"]["auc"],
            "combined_minus_monitor_adjacent_accuracy": scores["pd_timing_bead"]["adjacent_accuracy"] - scores["pd_timing"]["adjacent_accuracy"]}


def measure(cache):
    if (hashlib.sha256(PROTOCOL.read_bytes()).hexdigest() != DIGEST or
            hashlib.sha256(primary.PROTOCOL.read_bytes()).hexdigest() != primary.PROTOCOL_HASH):
        raise ValueError("protocol hash differs from frozen specifications")
    summary, reference, evidence = read_primary_evidence()
    manifest = json.loads(primary.MANIFEST.read_text())
    for m in manifest["files"]:
        if not primary.verified(cache/m["name"], m):
            raise ValueError(f"{m['name']}: missing source or SHA-256 mismatch")
    results = []
    for m in manifest["files"]:
        key = (m["amplitude"], m["duration_tau_r"])
        results.append(evaluate(cache/m["name"], m, reference[key], evidence[key]))
    return {"status": "exploratory_after_primary_review", "protocol_commit": FREEZE, "protocol_sha256": DIGEST,
            "source_doi": manifest["doi"], "primary_evidence_digest": summary["evidence_csv_gz_sha256"],
            "conditions": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=primary.default_cache())
    dest = parser.add_mutually_exclusive_group()
    dest.add_argument("--output", type=Path, default=OUTPUT)
    dest.add_argument("--verify", type=Path)
    args = parser.parse_args()
    result = json.dumps(measure(args.cache), indent=2, allow_nan=False) + "\n"
    if args.verify:
        if result != args.verify.read_text():
            raise ValueError("raw replay differs from saved waveform sensitivity")
        print("Verified exploratory optical waveform sensitivity against raw recordings and primary decisions.")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result)
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
