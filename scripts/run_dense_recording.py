"""Run or audit the frozen fixed-duration C4 recording comparison."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import binomtest

from time_arrow_challenge.report import wilson


SEED = 7926182026
HORIZONS = (128, 512)
POPULATIONS = ("calibration", "refresh", "dsp")
REPLICATES = (1999, 1000, 1000)
METHODS = ("overlap", "bowker", "detailed_balance")
SCHEDULES = ("sparse", "dense")
TOP_RANKS = 100
EVIDENCE = "counts_scores_decisions.npz"
SUMMARY = "summary.json"


def rank_threshold(scores, ties, top_ranks):
    position = len(scores) - top_ranks
    index = np.lexsort((ties, scores), axis=0)[position:position + 1]
    score = np.take_along_axis(scores, index, axis=0)[0]
    tie = np.take_along_axis(ties, index, axis=0)[0]
    return score, tie


def reject(scores, ties, threshold):
    score, tie = threshold
    return (scores > score) | ((scores == score) & (ties > tie))


def paired_gain(decisions):
    sparse, dense = decisions.T
    dense_only = int((dense & ~sparse).sum())
    sparse_only = int((sparse & ~dense).sum())
    n = len(decisions)
    positive = binomtest(dense_only, n).proportion_ci(confidence_level=.975)
    negative = binomtest(sparse_only, n).proportion_ci(confidence_level=.975)
    return {
        "dense_only": dense_only,
        "sparse_only": sparse_only,
        "gain": (dense_only - sparse_only) / n,
        "interval_95": [positive.low - negative.high, positive.high - negative.low],
    }


def _rng(horizon_index, population_index, purpose):
    return np.random.default_rng(np.random.SeedSequence(
        SEED, spawn_key=(horizon_index, population_index, purpose)))


def _generate_counts():
    from scripts.dense_recording_acquisition import make_schedule, simulate_tables

    counts = {}
    for i, sparse_pairs in enumerate(HORIZONS):
        schedule = make_schedule(sparse_pairs)
        for j, (population, n) in enumerate(zip(POPULATIONS, REPLICATES, strict=True)):
            process = "refresh" if population == "calibration" else population
            counts[f"h{sparse_pairs}_{population}_counts"] = simulate_tables(
                schedule, process, n, _rng(i, j, 0))
            print(f"{sparse_pairs} sparse windows, {population}: {n} trajectories", flush=True)
    return counts


def _rates(decisions):
    n = len(decisions)
    rates = {}
    for schedule, count in zip(SCHEDULES, decisions.sum(axis=0), strict=True):
        k = int(count)
        rates[schedule] = {"rejections": k, "replicates": n, "interval_95": list(wilson(k, n))}
    return rates


def analyze(counts):
    from scripts.dense_recording_acquisition import make_schedule, score_tables

    evidence = {}
    horizons = {}
    for i, sparse_pairs in enumerate(HORIZONS):
        schedule = make_schedule(sparse_pairs)
        pair_counts = [len(schedule.sparse), len(schedule.dense)]
        horizon = {"time": schedule.horizon, "lag": schedule.tau, "pair_counts": pair_counts, "methods": {}}
        prefix = f"h{sparse_pairs}"
        scores = {}
        ties = {}
        for j, (population, n) in enumerate(zip(POPULATIONS, REPLICATES, strict=True)):
            key = f"{prefix}_{population}"
            tables = counts[f"{key}_counts"]
            if (tables.shape != (n, 2, 6, 6) or tables.dtype.kind not in "iu" or (tables < 0).any()
                    or not (tables.sum(axis=(2, 3)) == pair_counts).all()):
                raise ValueError(f"incorrect shape, dtype, or pair totals for {key}")
            scores[population] = score_tables(tables)
            if not np.isfinite(scores[population]).all():
                raise ValueError(f"nonfinite scores for {key}")
            evidence[f"{key}_scores"] = scores[population]
            ties[population] = _rng(i, j, 1).random(scores[population].shape)
        threshold = rank_threshold(scores["calibration"], ties["calibration"], TOP_RANKS)
        decisions = {process: reject(scores[process], ties[process], threshold)
                     for process in ("dsp", "refresh")}
        for process, rows in decisions.items():
            evidence[f"{prefix}_{process}_rejections"] = rows
        for j, method in enumerate(METHODS):
            null = decisions["refresh"][:, :, j]
            alternative = decisions["dsp"][:, :, j]
            null_sparse, null_dense = map(int, null.sum(axis=0))
            n = len(null)
            size_screen = (2 * n <= 100 * null_sparse <= 8 * n
                           and 2 * n <= 100 * null_dense <= 8 * n
                           and 100 * abs(null_dense - null_sparse) <= 3 * n)
            horizon["methods"][method] = {
                "thresholds": {name: {"score": float(threshold[0][k, j]), "tie": float(threshold[1][k, j])}
                               for k, name in enumerate(SCHEDULES)},
                "detection": _rates(alternative),
                "false_positive": _rates(null),
                "paired_gain": paired_gain(alternative),
                "size_screen_passed": size_screen,
            }
        horizons[str(sparse_pairs)] = horizon
    primary = horizons[str(HORIZONS[0])]["methods"][METHODS[0]]
    gain = primary["paired_gain"]
    actionable = (gain["gain"] >= .05 and gain["interval_95"][0] > 0 and primary["size_screen_passed"])
    summary = {
        "master_seed": SEED,
        "schedules": list(SCHEDULES),
        "methods": list(METHODS),
        "replicates_per_horizon": dict(zip(POPULATIONS, REPLICATES, strict=True)),
        "target_false_positive": TOP_RANKS / (REPLICATES[0] + 1),
        "primary_actionable": actionable,
        "horizons": horizons,
    }
    return summary, evidence


def verify(directory):
    with np.load(directory / EVIDENCE, allow_pickle=False) as archive:
        saved = {key: archive[key] for key in archive.files}
    counts = {key: value for key, value in saved.items() if key.endswith("_counts")}
    expected_counts = {f"h{horizon}_{population}_counts" for horizon in HORIZONS for population in POPULATIONS}
    if counts.keys() != expected_counts:
        raise ValueError("unexpected saved count tables")
    summary, evidence = analyze(counts)
    if saved.keys() != counts.keys() | evidence.keys():
        raise ValueError("unexpected saved scores or decisions")
    if any(not np.array_equal(saved[key], value) for key, value in evidence.items()):
        raise ValueError("saved scores or decisions do not reproduce")
    if summary != json.loads((directory / SUMMARY).read_text()):
        raise ValueError("saved summary does not reproduce")
    print(f"Verified {sum(REPLICATES) * len(HORIZONS):,} trajectories and their scores, decisions, and summary")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="write evidence to a new directory")
    mode.add_argument("--verify", type=Path, help="recompute everything from saved count tables")
    args = parser.parse_args()
    if args.verify:
        verify(args.verify)
        return

    output = args.output.resolve()
    if output.exists():
        parser.error(f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="dense-recording-", dir=output.parent) as temp:
        stage = Path(temp) / "completed"
        stage.mkdir()
        counts = _generate_counts()
        summary, evidence = analyze(counts)
        np.savez_compressed(stage / EVIDENCE, **counts, **evidence)
        (stage / SUMMARY).write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        verify(stage)
        stage.rename(output)
    print(f"Evidence written to {output}")


if __name__ == "__main__":
    main()
