"""Replay the frozen compression versus reversed-expansion optical experiment."""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import gzip
import hashlib
import io
import json
from pathlib import Path
import tempfile

import numpy as np

if __package__:
    from .fetch_optical_drive import MANIFEST, default_cache, verified
else:
    from fetch_optical_drive import MANIFEST, default_cache, verified


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "protocols/signed_drive_optical_v1.json"
FREEZE = "ad8c84725cd6a2adcf2a79add2180a430ac99df9"
PROTOCOL_HASH = "e1a5e1d769d63f26be798442e9e526f8a9104c4da439f1b33e1fcff78aa56737"
OUTPUT = ROOT / "results/signed_drive_optical"
LEVELS = np.linspace(.1, .9, 32)
RATES = {.1: (45, 300, 4240), 2.: (900, 4500, 8800)}
GAIN = {1: (1172500., 3333200.), 10: (604200., 3397900.)}
METHODS = ("primary", "endpoints", "raw_midpoint", "drive_mismatch")
TRAIN = 100


@dataclass
class Transition:
    start: int
    stop: int
    up: bool
    indices: np.ndarray | None


def level_indices(norm, start, stop, levels=LEVELS):
    segment = norm[start:stop + 1]
    # argmin resolves exact ties at the first chronological index on both legs.
    return np.array([start + np.argmin(np.abs(segment - level)) for level in levels])


def align(pd, duration):
    if len(pd) < 11 or not np.isfinite(pd).all():
        raise ValueError("short or nonfinite drive-monitor trace")
    smooth = np.full(len(pd), np.nan)
    smooth[5:-5] = np.convolve(pd, np.ones(11) / 11, mode="valid")
    lo, hi = np.percentile(smooth[5:-5], [10, 90])
    if not hi > lo:
        raise ValueError("drive monitor has zero percentile range")
    norm = (smooth - lo) / (hi - lo)
    hits = np.flatnonzero((norm <= .05) | (norm >= .95))
    high = norm[hits] >= .95
    switches = np.flatnonzero(high[:-1] != high[1:])
    minimum, maximum, period = RATES[duration]
    events, exclusions, pairs, pair_exclusions = [], [], [], []
    for switch in switches:
        start, stop = int(hits[switch]), int(hits[switch + 1])
        up = bool(high[switch + 1])
        indices, reason = None, None
        if not minimum <= stop - start <= maximum:
            reason = "duration"
        else:
            indices = level_indices(norm, start, stop)
            if np.any(np.diff(indices) * (1 if up else -1) <= 0):
                reason, indices = "nonmonotone_or_repeated_indices", None
        if reason:
            exclusions.append({"start": start, "stop": stop, "up": up, "reason": reason})
        events.append(Transition(start, stop, up, indices))
    for j, first in enumerate(events):
        if not first.up:
            if j == 0:
                pair_exclusions.append({"down_start": first.start, "reason": "leading_down"})
            continue
        if j + 1 == len(events):
            pair_exclusions.append({"up_start": first.start, "reason": "trailing_up"})
            continue
        down = events[j + 1]
        separation = ((down.start + down.stop) - (first.start + first.stop)) / 2
        reason = None
        if first.indices is None or down.indices is None:
            reason = "invalid_leg"
        elif not .35 * period <= separation <= .65 * period:
            reason = "center_separation"
        if reason:
            pair_exclusions.append({"up_start": first.start, "down_start": down.start, "reason": reason})
        else:
            pairs.append((first, down))
    audit = {
        "smoothed_pd_p10_v": float(lo), "smoothed_pd_p90_v": float(hi),
        "raw_samples": len(pd), "full_monitor_reads": len(pd), "smoothed_samples": len(pd)-10,
        "transition_count": len(events), "up_transitions": sum(e.up for e in events),
        "transition_exclusions": dict(Counter(e["reason"] for e in exclusions)),
        "pair_exclusions": dict(Counter(e["reason"] for e in pair_exclusions)),
        "excluded_transitions": exclusions, "excluded_pairs": pair_exclusions,
        "valid_pairs": len(pairs),
    }
    return smooth, norm, events, pairs, audit


def calibrate(qpd, pd, norm, pairs):
    if len(pairs) <= TRAIN:
        raise ValueError("need 100 training pairs and at least one held-out pair")
    stop = pairs[TRAIN - 1][1].stop
    cal = {"training_pairs": TRAIN, "last_training_sample": stop}
    cut = norm[:stop + 1]
    for name, mask in (("low", cut <= .05), ("high", cut >= .95)):
        if not mask.any():
            raise ValueError("missing calibration plateau")
        cal[f"{name}_anchor_reads"] = int(mask.sum())
        cal[f"qpd_{name}_v"] = float(qpd[:stop + 1][mask].mean())
        cal[f"pd_{name}_v"] = float(pd[:stop + 1][mask].mean())
    return cal


def credit(a, b):
    return float(a > b) + .5 * float(a == b)


def rank(up, down):
    up, down = np.asarray(up), np.asarray(down)
    if up.shape != down.shape or up.ndim != 1 or not len(up):
        raise ValueError("empty or unmatched pair vectors")
    ordered = np.sort(down)
    less = np.searchsorted(ordered, up, side="left")
    leq = np.searchsorted(ordered, up, side="right")
    wins, ties, n = int(less.sum()), int((leq-less).sum()), len(up)
    adjacent_wins, adjacent_ties = int((up > down).sum()), int((up == down).sum())
    return {"auc": (wins + ties/2)/n**2, "all_comparisons": n**2,
            "all_wins": wins, "all_ties": ties, "adjacent_accuracy": (adjacent_wins + adjacent_ties/2)/n,
            "adjacent_pairs": n, "adjacent_wins": adjacent_wins, "adjacent_ties": adjacent_ties}


def score_pair(qpd, smooth, norm, up, down, cal, amplitude):
    slope, intercept = GAIN[amplitude]
    low, high = cal["qpd_low_v"], cal["qpd_high_v"]
    centers = low + LEVELS * (high - low)
    powers = cal["pd_low_v"] + LEVELS * (cal["pd_high_v"] - cal["pd_low_v"])
    gains = slope * powers + intercept
    high_gain = slope * cal["pd_high_v"] + intercept
    if np.min(gains) <= 0 or high_gain <= 0:
        raise ValueError("nonpositive gain")
    row = {}
    for leg, name in ((up, "up"), (down, "down")):
        indices = leg.indices
        volts, power = qpd[indices], smooth[indices]
        square = ((volts - centers) / gains) ** 2
        row.update({
            f"{name}_start": leg.start, f"{name}_stop": leg.stop,
            f"{name}_indices": " ".join(map(str, indices)),
            f"primary_{name}": float(square.mean()),
            f"endpoints_{name}": float(square[[0, -1]].mean()),
            f"raw_midpoint_{name}": float(((volts - (low+high)/2)**2).mean()),
            f"drive_mismatch_{name}": float(power.mean()),
            # Both vectors are increasing-power presentations. Reversing the
            # expansion produces the opposite chronological slope as required.
            f"response_chronological_{name}_credit": credit(square[:16].mean(), square[16:].mean()),
            f"drive_chronological_{name}_credit": credit(power[16:].mean(), power[:16].mean()),
        })
    for name in METHODS:
        row[f"{name}_adjacent_credit"] = credit(row[f"{name}_up"], row[f"{name}_down"])
    row.update(plateau_earlier=None, plateau_later=None, plateau_credit=None, plateau_exclusion=None)
    start = down.start - 512
    if start <= up.stop:
        row["plateau_exclusion"] = "short_plateau"
    elif not np.all(norm[start:down.start] >= .95):
        row["plateau_exclusion"] = "below_high_threshold"
    else:
        offsets = np.rint(np.linspace(0, 255, 32)).astype(int)
        earlier = ((qpd[start+offsets] - high) / high_gain)**2
        later = ((qpd[start+256+offsets] - high) / high_gain)**2
        row.update(plateau_earlier=float(earlier.mean()), plateau_later=float(later.mean()),
                   plateau_credit=credit(earlier.mean(), later.mean()))
    return row


def fraction(credits):
    return {"n": len(credits), "wins": credits.count(1), "ties": credits.count(.5),
            "accuracy": float(np.mean(credits)) if credits else None}


def evaluate(path, member):
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if list(data.shape) != member["shape"] or data.dtype.str != member["dtype"]:
        raise ValueError("manifest shape or data type mismatch")
    pd, qpd = data[:, 1], data[:, 0]
    smooth, norm, _, pairs, audit = align(pd, member["duration_tau_r"])
    report = {"source_member": member["name"], "sha256": member["sha256"],
              "amplitude": member["amplitude"], "duration_tau_r": member["duration_tau_r"],
              "bead_group": member["bead_group"], "alignment": audit}
    if not np.isfinite(qpd).all():
        report.update(status="incomplete", reason="nonfinite bead-position trace")
        return report, []
    try:
        cal = calibrate(qpd, pd, norm, pairs)
        report["calibration"] = cal
        rows = []
        for n, (up, down) in enumerate(pairs[TRAIN:], start=TRAIN):
            rows.append({"amplitude": member["amplitude"], "duration_tau_r": member["duration_tau_r"],
                         "valid_pair_index": n, **score_pair(qpd, smooth, norm, up, down, cal, member["amplitude"])})
    except ValueError as exc:
        report.update(status="incomplete", reason=str(exc))
        return report, []
    methods = {m: rank([r[f"{m}_up"] for r in rows], [r[f"{m}_down"] for r in rows]) for m in METHODS}
    primary = methods["primary"]["auc"]
    pd_auc = methods["drive_mismatch"]["auc"]
    pd_adv = max(pd_auc, 1.-pd_auc)
    controls = [r["plateau_credit"] for r in rows if r["plateau_credit"] is not None]
    report.update(
        status="complete", held_out_pairs=len(rows), methods=methods, pd_two_sided_auc=pd_adv,
        primary_minus_pd_two_sided_auc=primary-pd_adv, primary_minus_chance=primary-.5,
        primary_minus_endpoints_auc=primary-methods["endpoints"]["auc"],
        primary_minus_raw_midpoint_auc=primary-methods["raw_midpoint"]["auc"],
        retained_signal=primary > max(.5, pd_adv), plateau=fraction(controls),
        plateau_missing_reasons=dict(Counter(r["plateau_exclusion"] for r in rows if r["plateau_exclusion"])),
        chronological={method: {name: fraction([r[f"{method}_chronological_{name}_credit"] for r in rows])
                                for name in ("up", "down")} for method in ("response", "drive")},
        reads={"calibration_qpd": cal["low_anchor_reads"] + cal["high_anchor_reads"],
               "distinct_held_out_ramp_qpd": len(rows)*64, "endpoints_held_out_qpd": len(rows)*4,
               "plateau_qpd": len(controls)*64, "primary_qpd_per_leg": 32, "endpoints_qpd_per_leg": 2})
    return report, rows


def write_run(cache, destination):
    if hashlib.sha256(PROTOCOL.read_bytes()).hexdigest() != PROTOCOL_HASH:
        raise ValueError("frozen protocol SHA-256 mismatch")
    manifest = json.loads(MANIFEST.read_text())
    members = manifest["files"]
    if {(m["amplitude"], m["duration_tau_r"], m["version"]) for m in members} != {
            (a, t, 0) for a in GAIN for t in RATES} or len(members) != 4:
        raise ValueError("source conditions differ from the frozen four-file population")
    for member in members:
        if not verified(cache/member["name"], member):
            raise ValueError(f"{member['name']} missing or failed SHA-256 verification")
    reports, rows = [], []
    for member in members:
        try:
            report, decisions = evaluate(cache/member["name"], member)
        except ValueError as exc:
            report = {"amplitude": member["amplitude"], "duration_tau_r": member["duration_tau_r"],
                      "source_member": member["name"], "sha256": member["sha256"], "bead_group": member["bead_group"],
                      "status": "incomplete", "reason": str(exc)}
            decisions = []
        reports.append(report)
        rows.extend(decisions)
    destination.mkdir(parents=True, exist_ok=True)
    evidence = destination/"decisions.csv.gz"
    with evidence.open("wb") as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as zipped:
        with io.TextIOWrapper(zipped, newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]) if rows else ["amplitude","duration_tau_r","valid_pair_index"], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    summary = {"protocol_commit": FREEZE, "protocol_sha256": PROTOCOL_HASH,
               "source_doi": manifest["doi"], "conditions": reports,
               "evidence_rows": len(rows), "zero_based_indices": True,
               "evidence_csv_gz_sha256": hashlib.sha256(evidence.read_bytes()).hexdigest()}
    (destination/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=default_cache())
    dest = parser.add_mutually_exclusive_group()
    dest.add_argument("--output", type=Path, default=OUTPUT)
    dest.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        with tempfile.TemporaryDirectory() as tmp:
            replay = Path(tmp)
            write_run(args.cache, replay)
            for name in ("summary.json", "decisions.csv.gz"):
                if (replay/name).read_bytes() != (args.verify/name).read_bytes():
                    raise ValueError(f"replay differs: {name}")
        print("Verified optical summary and decisions against all four raw recordings.")
    else:
        write_run(args.cache, args.output)
        print(f"Wrote optical summary and decisions to {args.output}")


if __name__ == "__main__":
    main()
