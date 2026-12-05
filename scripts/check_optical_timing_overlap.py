"""Measure cross-cycle support and ranking after matching optical monitor timings."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import diagnose_optical_ramp_width as width
else:
    import diagnose_optical_ramp_width as width

transfer = width.experiment
optical = width.optical
PROTOCOL = optical.ROOT / "protocols/optical_timing_overlap.json"
PROTOCOL_HASH = "29d8b76f47cc55aa82cc0da1f89990ebd88627fea7a5dce1dc598ef70d7b4467"
EVIDENCE_HASH = "76f56ed51f23928be5773c5e46bf501c1e269776598a08733682e17fdb58057c"
OUTPUT = transfer.OUT / "overlap.json"
TIERS = ("unrestricted", "integer_width", "integer_width_and_31_gaps", "full_integer_and_tenth_tick")
METHODS = ("bead2", "bead32", "timing", "power_timing", "combined32", "shorter_10_90")
COUNT_FIELDS = ("eligible_pairs", "distinct_compressions", "distinct_expansions", "max_disjoint_pairs")
GROUP_FIELDS = ("key", "n_compressions", "n_expansions", "excluded_same_cycle", *COUNT_FIELDS, "wins_ties_by_method")


def keys(integer_width, indices, width_10_90):
    gaps = tuple(int(gap) for gap in np.abs(np.diff(indices)))
    full = (int(integer_width), *gaps)
    return [(), full[:1], full, (*full, int(np.floor(width_10_90 * 10 + .5)))]


def support(n_up, n_down, common):
    count = n_up * n_down - common
    if not count:
        return 0, 0, 0, 0
    # A sole opposite leg cannot be paired to itself. For any other supported
    # key, the complete bipartite graph minus a partial diagonal saturates
    # its smaller side (at least two choices, or a single non-self edge).
    up = n_up - common if n_down == 1 else n_up
    down = n_down - common if n_up == 1 else n_down
    return count, up, down, min(n_up, n_down)


def ranked(wins, ties, denominator):
    return {"wins": wins, "ties": ties, "twice_credit": 2*wins + ties,
            "auc": (2*wins + ties) / (2*denominator) if denominator else None}


def matched_tier(up_keys, down_keys, scores):
    groups = defaultdict(lambda: ([], []))
    for side, leg_keys in enumerate((up_keys, down_keys)):
        for i, key in enumerate(leg_keys):
            groups[key][side].append(i)
    sums = np.zeros(4, dtype=np.int64)
    totals = np.zeros((len(METHODS), 2), dtype=np.int64)
    details = []
    evaluable = 0
    for key in sorted(groups):
        up, down = groups[key]
        same = sorted(set(up).intersection(down))
        counts = support(len(up), len(down), len(same))
        sums += counts
        credits = []
        if counts[0]:
            evaluable += 1
            for i, name in enumerate(METHODS):
                values = scores[name]
                a = values[up, 0]
                b = np.sort(values[down, 1])
                lower = np.searchsorted(b, a, side="left")
                upper = np.searchsorted(b, a, side="right")
                same_up, same_down = values[same, 0], values[same, 1]
                wins = int(lower.sum() - np.count_nonzero(same_up > same_down))
                ties = int((upper-lower).sum() - np.count_nonzero(same_up == same_down))
                credits.append([wins, ties])
                totals[i] += (wins, ties)
        details.append([key, len(up), len(down), len(same), *counts, credits or None])
    counts = dict(zip(COUNT_FIELDS, map(int, sums)))
    methods = {m: ranked(int(w), int(t), counts["eligible_pairs"]) for m, (w, t) in zip(METHODS, totals)}
    return {"status": "evaluable" if evaluable else "unevaluable", "observed_keys": len(groups),
            "evaluable_keys": evaluable, **counts, "methods": methods, "groups": details}


def aggregate(tiers):
    counts = {field: sum(row[field] for row in tiers) for field in COUNT_FIELDS}
    supported = [row for row in tiers if row["eligible_pairs"]]
    methods = {}
    for method in METHODS:
        entries = [r["methods"][method] for r in supported]
        pooled = ranked(sum(r["wins"] for r in entries), sum(r["ties"] for r in entries), counts["eligible_pairs"])
        pooled["pair_weighted_auc"] = pooled.pop("auc")
        pooled["equal_evaluable_file_auc"] = float(np.mean([r["auc"] for r in entries])) if entries else None
        methods[method] = pooled
    return {"status": "evaluable" if supported else "unevaluable", "evaluable_files": len(supported),
            **counts, "methods": methods}


def analyze_file(cache, member, original, evidence, training):
    version = member["version"]
    path = cache / member["name"]
    if not optical.verified(path, member):
        raise ValueError(f"{path}: source digest mismatch")
    raw = np.load(path, mmap_mode="r", allow_pickle=False)
    if list(raw.shape) != member["shape"] or raw.dtype.str != member["dtype"]:
        raise ValueError(f"{path}: source geometry mismatch")
    smooth, norm, _, pairs, _ = optical.align(raw[:, 1], member["duration_tau_r"])
    if len(pairs) != len(evidence) or len(pairs) != original["pairs"]:
        raise ValueError(f"version {version}: unmatched source/evidence cycles")
    up_keys, down_keys, features, lengths = [], [], [], []
    for i, ((up, down), row) in enumerate(zip(pairs, evidence)):
        signature = hashlib.sha256(memoryview(raw[up.start:down.stop+1]).cast("B")).hexdigest()
        if (int(row["pair"]) != i or int(row["up_start"]) != up.start or int(row["down_start"]) != down.start
                or row["segment_sha256"] != signature):
            raise ValueError(f"version {version}, cycle {i}: raw identity mismatch")
        bead = optical.score_pair(raw[:, 0], smooth, norm, up, down, training["calibration"], 10)
        pair_features, pair_lengths = [], []
        for target, leg, side in ((up_keys, up, "up"), (down_keys, down, "down")):
            integer_width, _, analog_width = width.transition_widths(norm, leg)
            target.append(keys(integer_width, leg.indices, analog_width))
            pair_lengths.append(analog_width)
            vector = transfer.waveform.features(leg, smooth, bead[f"primary_{side}"])
            pair_features.append(np.r_[vector, bead[f"endpoints_{side}"]])
        features.append(pair_features)
        lengths.append(pair_lengths)
    scores = transfer.apply(training, np.asarray(features))
    for method, values in scores.items():
        if optical.rank(*values.T) != original["methods"][method]:
            raise ValueError(f"version {version}: raw {method} rankings differ from original evidence")
        for (up, down), row in zip(values, evidence):
            if format(up, ".12g") != row[method+"_up"] or format(down, ".12g") != row[method+"_down"]:
                raise ValueError(f"version {version}: raw {method} scores differ from original evidence")
    scores["shorter_10_90"] = -np.asarray(lengths)
    return {"version": version, "source_sha256": member["sha256"], "cycles": len(pairs),
            "tiers": {name: matched_tier(u, d, scores)
                      for name, u, d in zip(TIERS, zip(*up_keys), zip(*down_keys))}}


def build(cache):
    manifest = transfer.MANIFEST.read_bytes()
    source_digest = hashlib.sha256(manifest).hexdigest()
    if hashlib.sha256(PROTOCOL.read_bytes()).hexdigest() != PROTOCOL_HASH or source_digest != transfer.MANIFEST_HASH:
        raise ValueError("protocol or input catalog differs from the frozen source")
    evidence_path = transfer.OUT / "cycles.csv.gz"
    if hashlib.sha256(evidence_path.read_bytes()).hexdigest() != EVIDENCE_HASH:
        raise ValueError("evidence digest differs from the source inspected at freeze")
    evidence = defaultdict(list)
    with gzip.open(evidence_path, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            evidence[int(row["version"])].append(row)
    summary_bytes = (transfer.OUT / "summary.json").read_bytes()
    original = json.loads(summary_bytes)
    training = original["training"]
    training["fits"] = {name: {k: np.asarray(v) for k, v in model.items()}
                        for name, model in training["fits"].items()}
    reference = {row["version"]: row for row in original["evaluation"]}
    expected = list(range(1, 11))
    if sorted(evidence) != expected or sorted(reference) != expected:
        raise ValueError("source evaluation versions are incomplete")
    output = [analyze_file(cache, m, reference[m["version"]], evidence[m["version"]], training)
              for m in json.loads(manifest)["files"] if m["version"] in expected]
    if [r["version"] for r in output] != expected:
        raise ValueError("each held-out file must be assessed once in numerical order")
    return {"freeze_commit": "835fd7e", "protocol_sha256": PROTOCOL_HASH, "source_manifest_sha256": source_digest,
            "cycle_evidence_sha256": EVIDENCE_HASH, "transfer_summary_sha256": hashlib.sha256(summary_bytes).hexdigest(),
            "group_columns": GROUP_FIELDS, "group_methods": METHODS,
            "group_detail": "Every key observed on either leg is listed. Null wins_ties_by_method denotes zero eligible pairs. Disjoint matching may use separate legs of one cycle in different comparisons.",
            "summary": {name: aggregate([r["tiers"][name] for r in output]) for name in TIERS},
            "files": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=optical.default_cache())
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, default=OUTPUT)
    mode.add_argument("--verify", nargs="?", const=OUTPUT, type=Path)
    args = parser.parse_args()
    result = build(args.cache)
    # Keep one file per physical line to make this large group inventory streamable.
    files = result.pop("files")
    body = json.dumps(result, indent=2, allow_nan=False)[:-1].rstrip() + ',\n  "files": [\n'
    serialized = body + ",\n".join(json.dumps(f, separators=(",", ":"), allow_nan=False) for f in files) + "\n  ]\n}\n"
    if args.verify:
        path = args.verify / OUTPUT.name if args.verify.is_dir() else args.verify
        if path.read_bytes() != serialized.encode():
            raise ValueError(f"raw replay differs from saved result: {path}")
        print(f"Verified timing overlap against the raw files: {path}")
    else:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_bytes(serialized.encode())
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
