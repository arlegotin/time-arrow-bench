"""Run or replay the prespecified C4 independent-pair confirmation."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import binom

from scripts.detectability_oracle import c4_exact, c4_laws, c4_weights
from scripts.run_dense_recording import paired_gain
from time_arrow_challenge.report import wilson
from time_arrow_challenge.simulate import Observations, REFERENCE_LAG
from time_arrow_challenge.tests_of_reversal import METHOD_VERSIONS, score_dataset


MASTER_SEED = 1732192026
SETTINGS = {"primary": (.02, 512), "secondary": (REFERENCE_LAG, 128), "weak": (2., 2048)}
SETTING_IDS = {"primary": 0, "secondary": 1, "weak": 2}
LAW_IDS = {"dsp": 0, "matched_null": 1}
PURPOSE_IDS = {"observation": 0, "validation": 1, "conditional": 2}
SAMPLING_PURPOSE = {"dsp": "observation", "matched_null": "validation"}
REPLICATES = 1000
ALPHA = .05
CONDITIONAL_DRAWS = 999
BASELINES = ("overlap", "bowker", "detailed_balance")
METHODS = (*BASELINES, "all_directions")
EVIDENCE = "counts_scores_decisions.npz"
SUMMARY = "summary.json"


def seed_for(setting, law, purpose, replicate):
    """Address each stream directly by its setting, law, purpose, and replicate."""
    return np.random.SeedSequence(MASTER_SEED, spawn_key=(
        SETTING_IDS[setting], LAW_IDS[law], PURPOSE_IDS[purpose], replicate,
    ))


def score_tables(tables, masks, lag, setting, law):
    """Use the original baseline APIs and exact sign test on the same pair tables."""
    masks = np.asarray(masks, dtype=np.uint64)
    width = len(masks)
    if (tables.ndim != 3 or tables.shape[1:] != (width, width) or not len(tables)
            or tables.dtype.kind not in "iu" or (tables < 0).any()):
        raise ValueError(f"invalid count tables for {setting}/{law}")
    totals = tables.sum(axis=(1, 2))
    pairs = int(totals[0])
    if pairs == 0 or np.any(totals != pairs):
        raise ValueError(f"inconsistent pair totals for {setting}/{law}")
    if np.any(tables > pairs):
        raise ValueError(f"invalid entries for {setting}/{law}")

    weights = c4_weights(masks)
    positive = tables[:, weights == 1].sum(axis=1, dtype=np.int64)
    negative = tables[:, weights == -1].sum(axis=1, dtype=np.int64)
    scores = np.empty((len(tables), len(METHODS)), dtype=np.float64)
    pvalues = np.empty_like(scores)
    scores[:, -1] = np.abs(positive - negative)
    pvalues[:, -1] = np.clip(2 * binom.cdf(np.minimum(positive, negative), positive + negative, .5),
                             np.nextafter(0., 1.), 1.)

    row_masks, col_masks = np.repeat(masks, width), np.tile(masks, width)
    ids, starts, ends = tuple(range(pairs)), np.zeros(pairs), np.full(pairs, lag)
    for replicate, table in enumerate(tables):
        repeats = table.ravel().astype(np.int64)
        observations = Observations(np.repeat(row_masks, repeats), np.repeat(col_masks, repeats),
                                    4, (0, 1, 2, 3), ids, starts, ends)
        results = score_dataset(observations, ALPHA, CONDITIONAL_DRAWS,
                                seed_for(setting, law, "conditional", replicate), methods=BASELINES)
        if any(result.status != "passed" for result in results):
            raise ArithmeticError(f"baseline scoring failed for {setting}/{law}/{replicate}")
        scores[replicate, :-1] = [result.statistic for result in results]
        pvalues[replicate, :-1] = [result.p for result in results]
    if not np.isfinite(scores).all() or not np.isfinite(pvalues).all():
        raise ArithmeticError(f"nonfinite scores or p-values for {setting}/{law}")
    return scores, pvalues


def _draw_counts(setting, law, pairs, probabilities):
    tables = np.empty((REPLICATES, *probabilities.shape), dtype=np.int64)
    flat = probabilities.ravel()
    for replicate in range(REPLICATES):
        rng = np.random.default_rng(seed_for(setting, law, SAMPLING_PURPOSE[law], replicate))
        tables[replicate] = rng.multinomial(pairs, flat).reshape(probabilities.shape)
    return tables


def _rates(decisions):
    n = len(decisions)
    rates = {}
    for method, rejections in zip(METHODS, decisions.sum(axis=0), strict=True):
        k = int(rejections)
        rates[method] = {"rejections": k, "replicates": n, "rate": k / n,
                         "interval_95": list(wilson(k, n))}
    return rates


def _gains(decisions):
    gains = {}
    for i, method in enumerate(BASELINES):
        comparison = paired_gain(decisions[:, [i, -1]])
        gains[method] = {"all_directions_only": comparison["dense_only"],
                         "baseline_only": comparison["sparse_only"],
                         "gain": comparison["gain"], "interval_95": comparison["interval_95"]}
    return gains


def _primary_screen(primary):
    lower_endpoint = primary["power"]["all_directions"]["interval_95"][0]
    power_pass = lower_endpoint >= .80
    gain_pass = {name: result["interval_95"][0] > 0
                 for name, result in primary["paired_gains"].items()}
    size_pass = {name: result["rate"] <= .08 for name, result in primary["matched_null"].items()}
    return {"minimum_power_lower_endpoint": .80, "maximum_matched_null_rate": .08,
            "power_passed": power_pass, "gains_passed": gain_pass, "size_passed": size_pass,
            "passed": power_pass and all(gain_pass.values()) and all(size_pass.values())}


def _require_same_array(saved, expected, key):
    if saved.dtype != expected.dtype or not np.array_equal(saved, expected):
        raise ValueError(f"saved {key} do not reproduce")


def _analyze(archived=None):
    evidence, descriptions = {}, {}
    for setting, (lag, pairs) in SETTINGS.items():
        masks, dsp, matched_null, refresh = c4_laws(lag)
        laws = {"dsp": dsp, "matched_null": matched_null}
        decisions = {}
        for law, probabilities in laws.items():
            prefix = f"{setting}_{law}"
            key = f"{prefix}_counts"
            counts = _draw_counts(setting, law, pairs, probabilities)
            if archived is not None:
                _require_same_array(archived[key], counts, key)
                counts = archived[key]
            scores, pvalues = score_tables(counts, masks, lag, setting, law)
            rejections = pvalues <= ALPHA
            decisions[law] = rejections
            evidence.update({key: counts, f"{prefix}_scores": scores, f"{prefix}_pvalues": pvalues,
                             f"{prefix}_rejections": rejections})
            print(f"{setting}, {law}: scored {len(counts):,} datasets of {pairs:,} pairs", flush=True)
        descriptions[setting] = {
            "lag": lag, "pairs": pairs, "masks": list(masks),
            "laws": {name: probability.tolist() for name, probability
                     in (laws | {"refresh_reference": refresh}).items()},
            "power": _rates(decisions["dsp"]), "matched_null": _rates(decisions["matched_null"]),
            "paired_gains": _gains(decisions["dsp"]), "exact": c4_exact(lag, pairs, ALPHA),
        }
    summary = {
        "methods": list(METHODS),
        "method_versions": {name: METHOD_VERSIONS[name] for name in BASELINES} | {"all_directions": "1"},
        "replicates_per_law_and_setting": REPLICATES,
        "conditional_draws": CONDITIONAL_DRAWS,
        "nominal_size": ALPHA,
        "pair_table_axes": ["replicate", "earlier_mask", "later_mask"],
        "score_table_axes": ["replicate", "method"],
        "seed_namespace": {"master_seed": MASTER_SEED, "generator": "PCG64",
                           "spawn_key": ["setting", "law", "purpose", "replicate"],
                           "setting_ids": SETTING_IDS, "law_ids": LAW_IDS, "purpose_ids": PURPOSE_IDS,
                           "sampling_purpose": SAMPLING_PURPOSE},
        "settings": descriptions,
        "primary_screen": _primary_screen(descriptions["primary"]),
    }
    return summary, evidence


def verify(directory):
    with np.load(directory / EVIDENCE, allow_pickle=False) as archive:
        expected_keys = {f"{setting}_{law}_{field}" for setting in SETTINGS for law in LAW_IDS
                         for field in ("counts", "scores", "pvalues", "rejections")}
        if len(archive.files) != len(expected_keys) or set(archive.files) != expected_keys:
            raise ValueError("unexpected saved count tables, scores, pvalues, or rejections")
        archived = {key: archive[key] for key in archive.files}
    summary, evidence = _analyze(archived)
    for key, expected in evidence.items():
        if not key.endswith("_counts"):
            _require_same_array(archived[key], expected, key)
    saved_summary = json.loads((directory / SUMMARY).read_text())
    if json.dumps(saved_summary, sort_keys=True) != json.dumps(summary, sort_keys=True, allow_nan=False):
        raise ValueError("saved summary does not reproduce")
    print(f"Verified {len(SETTINGS) * len(LAW_IDS) * REPLICATES:,} count tables, scores, p-values, "
          "decisions, and summary")


def run(output):
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="c4-frontier-", dir=output.parent) as temp:
        stage = Path(temp) / "completed"
        stage.mkdir()
        summary, evidence = _analyze()
        np.savez_compressed(stage / EVIDENCE, **evidence)
        (stage / SUMMARY).write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        stage.rename(output)
    print(f"Evidence written to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="write evidence to a new directory")
    mode.add_argument("--verify", type=Path, help="regenerate counts and replay archived scoring")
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
