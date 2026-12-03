"""Run or audit the fixed-snapshot C4 trajectory comparison."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.dense_recording_acquisition import (
    C4_UNIT,
    index_schedule,
    make_schedule as make_dense_schedule,
    simulate_generator_tables,
)
from scripts.run_dense_recording import paired_gain, rank_threshold, reject
from time_arrow_challenge.exact import (
    C4_STATES,
    assert_reference,
    count_generator,
    generator,
    overlap_scores,
    refresh_generator,
)
from time_arrow_challenge.report import wilson


SEED = 2561282026
CALIBRATION_REPLICATES = 1999
EVALUATION_REPLICATES = 1000
TOP_RANKS = 100
SPARSE_PAIRS = 128
BURSTS = 16
FRAMES_PER_BURST = 16
REFRESH_RATE = 3
NULLS = ("refresh", "reversibilized")
LAWS = (*NULLS, "dsp")
POPULATIONS = (*(f"{law}_calibration" for law in NULLS), *LAWS)
SCHEDULES = ("sparse", "bursts")
METHODS = ("overlap", "c4_sign")
EVIDENCE = "counts_scores_decisions.npz"
SUMMARY = "summary.json"


def make_schedule():
    """Keep the original sparse reads and distribute the same budget over bursts."""
    prior = make_dense_schedule(SPARSE_PAIRS)
    sparse = prior.times[prior.sparse]
    tick = prior.tau / 2
    burst_starts = np.linspace(0, prior.horizon - (FRAMES_PER_BURST - 1) * tick, BURSTS)
    frames = burst_starts[:, None] + np.arange(FRAMES_PER_BURST) * tick
    # Share exact snapshot indices for the first and last pairs despite rounding.
    frames[0, [0, 2]] = sparse[0]
    frames[-1, [-3, -1]] = sparse[-1]
    bursts = np.stack((frames[:, :-2], frames[:, 2:]), axis=-1).reshape(-1, 2)
    return index_schedule(prior.tau, prior.horizon, sparse, bursts)


def model_inputs():
    """Construct and check the stationary full-state and count generators."""
    masks = C4_STATES
    stationary = np.full(len(masks), 1 / len(masks))
    packing = generator(*C4_UNIT, masks)
    # Under the uniform law the adjoint of the packing generator is its transpose.
    generators = {
        "refresh": refresh_generator(stationary, REFRESH_RATE),
        "reversibilized": (packing + packing.T) / 2,
        "dsp": packing,
    }
    count_q = np.array([[-1., 1.], [2., -2.]])
    for law, q in generators.items():
        assert_reference(q.sum(axis=1), 0, f"{law} generator row sums")
        assert_reference(stationary @ q, 0, f"{law} stationarity")
        assert_reference(count_generator(masks, q), count_q, f"{law} count generator")
    for law in NULLS:
        flux = stationary[:, None] * generators[law]
        assert_reference(flux, flux.T, f"{law} detailed balance")
    return masks, stationary, generators, count_q


def _populations():
    return {
        population: CALIBRATION_REPLICATES if population.endswith("_calibration")
        else EVALUATION_REPLICATES for population in POPULATIONS
    }


def _seed_recipe(population, purpose):
    return (POPULATIONS.index(population), purpose)


def _rng(population, purpose):
    return np.random.default_rng(np.random.SeedSequence(
        SEED, spawn_key=_seed_recipe(population, purpose)))


def _generate_counts():
    schedule = make_schedule()
    _, stationary, generators, _ = model_inputs()
    counts = {}
    for population, n in _populations().items():
        law = population.removesuffix("_calibration")
        counts[f"{population}_counts"] = simulate_generator_tables(
            schedule, stationary, generators[law], n, _rng(population, 0))
        print(f"{population}: {n:,} trajectories", flush=True)
    return counts


def _rate(decisions):
    n = len(decisions)
    k = int(decisions.sum())
    return {"rejections": k, "replicates": n, "rate": k / n, "interval_95": list(wilson(k, n))}


def _paired_difference(first, second, first_name, second_name):
    result = paired_gain(np.column_stack((first, second)))
    return {
        f"{first_name}_only": result["sparse_only"],
        f"{second_name}_only": result["dense_only"],
        "difference": result["gain"],
        "interval_95": result["interval_95"],
    }


def _summarize_method(method_index, thresholds, decisions):
    j = method_index
    held_out = {}
    for law, rules in decisions.items():
        results = {}
        for rule, rows in rules.items():
            sparse, bursts = rows[:, :, j].T
            results[rule] = {
                "sparse": _rate(sparse),
                "bursts": _rate(bursts),
                "burst_minus_sparse": _paired_difference(sparse, bursts, "sparse", "bursts"),
            }
        results["refresh_only_minus_both_nulls"] = {
            schedule: _paired_difference(
                rules["both_nulls"][:, i, j], rules["refresh_only"][:, i, j],
                "both_nulls", "refresh_only")
            for i, schedule in enumerate(SCHEDULES)
        }
        held_out[law] = results
    return {
        "thresholds": {
            law: {
                schedule: {"score": int(score[i, j]), "tie": float(tie[i, j])}
                for i, schedule in enumerate(SCHEDULES)
            }
            for law, (score, tie) in thresholds.items()
        },
        "held_out": held_out,
    }


def analyze(counts):
    """Replay the two whole-trajectory ranks and their intersection from counts."""
    from scripts.detectability_oracle import c4_weights

    schedule = make_schedule()
    masks, stationary, generators, count_q = model_inputs()
    weights = np.stack((overlap_scores(masks), c4_weights(masks)))
    pair_indices = (schedule.sparse, schedule.dense)
    pair_counts = [len(indices) for indices in pair_indices]
    populations = _populations()
    if counts.keys() != {f"{population}_counts" for population in populations}:
        raise ValueError("unexpected saved count tables")

    scores = {}
    ties = {}
    evidence = {}
    for population, n in populations.items():
        tables = counts[f"{population}_counts"]
        if (tables.shape != (n, len(SCHEDULES), len(masks), len(masks))
                or tables.dtype.kind not in "iu" or (tables < 0).any()
                or (tables > max(pair_counts)).any()
                or not (tables.sum(axis=(2, 3)) == pair_counts).all()):
            raise ValueError(f"incorrect shape, dtype, or pair totals for {population}")
        values = np.abs(np.einsum("...ij,mij->...m", tables.astype(np.int64), weights))
        scores[population] = evidence[f"{population}_scores"] = values
        ties[population] = _rng(population, 1).random(values.shape)

    thresholds = {
        law: rank_threshold(scores[f"{law}_calibration"], ties[f"{law}_calibration"], TOP_RANKS)
        for law in NULLS
    }
    decisions = {}
    for law in LAWS:
        # Reuse the same held-out tie draw in both components of the intersection.
        rules = {
            f"{null}_only": reject(scores[law], ties[law], threshold)
            for null, threshold in thresholds.items()
        }
        rules["both_nulls"] = rules["refresh_only"] & rules["reversibilized_only"]
        decisions[law] = rules
        for rule, rows in rules.items():
            evidence[f"{law}_{rule}_rejections"] = rows

    summary = {
        "master_seed": SEED,
        "seed_recipe": {
            "generator": "numpy.random.default_rng (PCG64) with SeedSequence",
            "tie_array_axes": ["replicate", "schedule", "method"],
            "shared_held_out_ties_across_nulls": True,
            "spawn_keys": {
                population: {
                    "trajectory": list(_seed_recipe(population, 0)),
                    "ties": list(_seed_recipe(population, 1)),
                }
                for population in populations
            },
        },
        "replicates": populations,
        "top_ranks": TOP_RANKS,
        "target_false_positive": TOP_RANKS / (CALIBRATION_REPLICATES + 1),
        "time": schedule.horizon,
        "lag": schedule.tau,
        "schedule_order": list(SCHEDULES),
        "method_order": list(METHODS),
        "score_weights": {
            method: table.tolist()
            for method, table in zip(METHODS, weights, strict=True)
        },
        "schedules": {
            name: {
                "unique_readings": len(np.unique(indices)),
                "pairs": len(indices),
                "pair_times": schedule.times[indices].tolist(),
            }
            for name, indices in zip(SCHEDULES, pair_indices, strict=True)
        },
        "model": {
            "masks": list(masks),
            "stationary": stationary.tolist(),
            "generators": {law: q.tolist() for law, q in generators.items()},
            "count_generator": count_q.tolist(),
            "refresh_rate": REFRESH_RATE,
        },
        "methods": {
            method: _summarize_method(j, thresholds, decisions)
            for j, method in enumerate(METHODS)
        },
    }
    return summary, evidence


def verify(directory):
    with np.load(directory / EVIDENCE, allow_pickle=False) as archive:
        saved = dict(archive.items())
    counts = {key: value for key, value in saved.items() if key.endswith("_counts")}
    summary, evidence = analyze(counts)
    if saved.keys() != counts.keys() | evidence.keys():
        raise ValueError("unexpected saved scores or decisions")
    if any(saved[key].dtype != value.dtype or not np.array_equal(saved[key], value)
           for key, value in evidence.items()):
        raise ValueError("saved scores or decisions do not reproduce")
    if summary != json.loads((directory / SUMMARY).read_text()):
        raise ValueError("saved summary does not reproduce")
    print(f"Verified {sum(_populations().values()):,} trajectories and their scores, decisions, and summary")


def run(output):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="fixed-budget-", dir=output.parent) as temp:
        stage = Path(temp) / "completed"
        stage.mkdir()
        counts = _generate_counts()
        summary, evidence = analyze(counts)
        np.savez_compressed(stage / EVIDENCE, **counts, **evidence)
        (stage / SUMMARY).write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        verify(stage)
        stage.rename(output)
    print(f"Evidence written to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="write evidence to a new directory")
    mode.add_argument("--verify", type=Path, help="recompute scores and decisions from saved counts")
    args = parser.parse_args()
    if args.verify:
        verify(args.verify)
    else:
        try:
            run(args.output)
        except FileExistsError as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
