"""Prespecified, ledgered correctness checks for the five inference methods."""

from dataclasses import asdict
from fcntl import LOCK_EX, flock
from hashlib import sha256
from importlib.metadata import version
from itertools import product
import json
from math import log
from pathlib import Path
import platform

import numpy as np
from threadpoolctl import threadpool_limits

from . import external
from .budget import record_job
from .cli import write_json
from .sampler_validation import _digest, _ledger_rows
from .simulate import Observations
from .tests_of_reversal import (
    METHOD_VERSIONS,
    TIE_FACTOR,
    _bowker,
    _two_bit,
    at_least_as_extreme,
    conditional_tables,
    encode_counts,
    overlap_scores,
    project_count_tables,
    reverse_observations,
    score_dataset,
)


ARTIFACT = "inference_validation.json"
HISTOGRAM_DRAWS = 4000
CONDITIONAL_FIXTURES = 24
CYCLE_DRAWS = 99
GATE_SEEDS = {"histogram": 431291, "conditional_fixtures": 900763, "directed_cycle": 501341}
C4_PAIRS = ((1, 5), (5, 1), (10, 4), (4, 5), (10, 2), (8, 10), (5, 8), (2, 1), (5, 5), (4, 4))


def _require(condition, detail):
    if not condition:
        raise ArithmeticError(detail)


def _file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def _observations(pairs, n=4):
    start, end = zip(*pairs, strict=True)
    size = len(pairs)
    return Observations(start, end, n, tuple(range(n)), tuple(range(size)), np.zeros(size), np.ones(size))


def _exact_scores(alphabet, tables):
    bowker = _bowker(tables[0])
    bowker_scores = bowker.null_scores(tables) if bowker.null_scores else np.full(len(tables), bowker.observed)
    return {
        "overlap": np.abs((tables * overlap_scores(alphabet)).sum(axis=(1, 2))),
        "bowker": bowker_scores,
        "detailed_balance": external.score_count_tables(tables),
    }


def elementary_audit():
    """Enumerate equally likely elementary flips of a fixed six-pair fixture."""
    pairs = ((1, 5), (1, 5), (5, 3), (3, 1), (3, 7), (0, 0))
    data = _observations(pairs)
    alphabet, observed = encode_counts(data)
    index = {int(mask): i for i, mask in enumerate(alphabet)}
    flips = [bits + (0,) for bits in product((0, 1), repeat=5)]
    tables = np.zeros((len(flips), *observed.shape), dtype=observed.dtype)
    for i, bits in enumerate(flips):
        for (start, end), flip in zip(pairs, bits, strict=True):
            s, t = index[start], index[end]
            tables[i, t, s] += flip
            tables[i, s, t] += 1 - flip
    _require(np.all(tables.sum(axis=(1, 2)) == len(data)), "enumerated orientation lost mass")
    np.testing.assert_array_equal(tables[0], observed)
    multiplicities = np.bincount(tables[:, index[1], index[5]]).tolist()
    _require(multiplicities == [8, 16, 8], "duplicate pairs were not weighted by their elementary flips")
    values = _exact_scores(alphabet, tables)
    tails = {name: float(at_least_as_extreme(draws, draws[0]).mean()) for name, draws in values.items()}
    _require(tails == {"overlap": .5, "bowker": .5, "detailed_balance": .125}, "exact orientation tail differs")
    signed = (tables * overlap_scores(alphabet)).sum(axis=(1, 2))
    _require(signed[0] == -3 and overlap_scores(alphabet)[index[1], index[5]] == -1, "overlap sign differs")

    # Transpose or reindex every physical outcome, preserving the elementary coin flips.
    reversed_tables = tables.swapaxes(1, 2)
    permutation = [3, 1, 4, 2, 0]
    relabeled = tables[:, permutation, :][:, :, permutation]
    reverse_scores = _exact_scores(alphabet, reversed_tables)
    relabeled_scores = _exact_scores(alphabet[permutation], relabeled)
    reverse_signed = (reversed_tables * overlap_scores(alphabet)).sum(axis=(1, 2))
    np.testing.assert_array_equal(reverse_signed, -signed)
    for name in values:
        np.testing.assert_allclose(reverse_scores[name], values[name], atol=1e-12, rtol=0)
        np.testing.assert_allclose(relabeled_scores[name], values[name], atol=1e-12, rtol=0)
        for coupled in (reverse_scores, relabeled_scores):
            _require(float(at_least_as_extreme(coupled[name], coupled[name][0]).mean()) == tails[name],
                     f"coupled p-value differs for {name}")

    return {
        "pairs": pairs, "alphabet_masks": alphabet.tolist(), "count_table": observed.tolist(),
        "flips": flips, "exact_tails": tails, "duplicate_edge_multiplicities": multiplicities,
        "signed_sums": signed.tolist(), "statistics": {name: draws.tolist() for name, draws in values.items()},
        "checks": dict.fromkeys(("pair_mass", "duplicate_flip_weights", "exact_tails", "signed_overlap",
                                 "coupled_reversal", "coupled_relabeling"), "passed"),
    }


def _observed_fixtures():
    fixtures = [
        ("singleton", ((0, 1),), 0.),
        ("diagonal_only", ((2, 2), (2, 2), (5, 5)), 0.),
        ("directed_cycle", ((0, 1), (1, 2), (2, 0)), 6 * log(2)),
        ("bidirectional", ((0, 1), (0, 1), (1, 0)), 0.),
        ("gapped_ids", ((2, 5), (5, 7), (7, 2)), 6 * log(2)),
        ("c4", C4_PAIRS, None),
    ]
    for index in range(18):
        # A fixed panel of different edge supports, weights and diagonal masses.
        pairs = tuple((start, end) if (index >> i) & 1 else (end, start)
                      for i, (start, end) in enumerate(C4_PAIRS[:5]))
        pairs += ((0, 0),) * (1 + index % 3) + ((10, 10),) * (index % 2)
        fixtures.append((f"c4_pattern_{index:02}", pairs, None))
    return fixtures


def _fixture_table(pairs):
    symbols = 1 + max(max(start, end) for start, end in pairs)
    table = np.zeros((symbols, symbols), dtype=np.int64)
    for start, end in pairs:
        table[start, end] += 1
    return table


def _fixture_comparison(fixture_id, table, job):
    rows, cols = np.nonzero(table)
    paths = [np.array([start, end], dtype=np.int64)
             for start, end in zip(rows, cols, strict=True) for _ in range(table[start, end])]
    job["scored_datasets"] += 1
    official = external.official_score(paths)
    adapter = float(external.score_count_tables(table[None])[0])
    error = external.check_equivalence(official, adapter)
    return {"id": fixture_id, "pairs": len(paths), "count_table": table.tolist(),
            "official_score": official, "adapter_score": adapter, "adapter_minus_official": error}


def _histogram_check(job):
    table = np.array([[1, 2], [0, 2]])
    histogram = np.zeros(3, dtype=np.int64)
    for chunk in conditional_tables(table, HISTOGRAM_DRAWS, GATE_SEEDS["histogram"]):
        job["null_tables"] += len(chunk)
        _require(np.all(chunk.diagonal(axis1=1, axis2=2) == [1, 2]), "self-pair counts changed")
        _require(np.all(chunk[:, 0, 1] + chunk[:, 1, 0] == 2), "unordered edge total changed")
        histogram += np.bincount(chunk[:, 0, 1], minlength=3)
    _require(histogram.sum() == HISTOGRAM_DRAWS, "orientation histogram is incomplete")
    probabilities = np.array([.25, .5, .25])
    frequencies = histogram / HISTOGRAM_DRAWS
    sigma = np.sqrt(probabilities * (1 - probabilities) / HISTOGRAM_DRAWS)
    errors = np.abs(frequencies - probabilities)
    envelope = 7 * sigma + 7 / HISTOGRAM_DRAWS
    _require(np.all(errors <= envelope), "orientation histogram exceeds the seven-standard-error envelope")
    return {"draws": HISTOGRAM_DRAWS, "histogram": histogram.tolist(), "probabilities": probabilities.tolist(),
            "frequencies": frequencies.tolist(), "envelope": envelope.tolist(),
            "maximum_standardized_residual": float((errors / sigma).max())}


def _deterministic_edge_checks():
    for table in (np.diag([2, 1, 0]), np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])):
        bowker = _bowker(table)
        _require(bowker.p == 1 and bowker.null_scores is None, "constant Bowker requires p=1")
    restricted = _two_bit(_observations(((0, 1),), n=1))
    _require(restricted.p == 1 and restricted.observed == 0, "one channel requires restricted p=1")

    counts = _fixture_table(((0, 1), (0, 2), (1, 2), (2, 3), (1, 3), (3, 0)))
    sizes, projected = project_count_tables(np.arange(4), counts[None])
    np.testing.assert_array_equal(sizes, [0, 1, 2])
    np.testing.assert_array_equal(projected[0], [[0, 2, 0], [0, 1, 2], [1, 0, 0]])

    data = Observations([1, 5], [5, 1], 4, (0, 1, 2, 3), (0, 1), [2, 7], [3, 9])
    local = reverse_observations(data)
    np.testing.assert_array_equal(local.start_times, [2, 7])
    np.testing.assert_array_equal(local.end_times, [3, 9])
    sequential = reverse_observations(data, sequential=True)
    np.testing.assert_array_equal(sequential.start_times, [2, 8])
    np.testing.assert_array_equal(sequential.end_times, [4, 9])
    np.testing.assert_array_equal(sequential.start_masks, [1, 5])
    _require(sequential.ids == data.ids, "reflected windows were not reindexed")

    cycle = _fixture_table(((0, 1), (1, 2), (2, 0)))
    tied = external.score_count_tables(np.stack((cycle, cycle.T)))
    rounded = tied[0] + 1e-12
    external.check_equivalence(rounded, tied[0])
    _require(at_least_as_extreme(tied, tied[0]).all() and not at_least_as_extreme(tied, rounded).any(),
             "tied-table ranking did not distinguish the adapter from an admissible official rounding offset")
    return dict.fromkeys(("constant_diagonal_bowker", "constant_singleton_bowker", "restricted_one_channel",
                          "three_count_projection", "episode_timestamp_slots", "reflected_trajectory_slots",
                          "tied_scores_with_official_rounding_offset"), "passed")


def _fixture_panel(job, summary):
    observed = _observed_fixtures()
    for fixture_id, pairs, expected in observed:
        entry = _fixture_comparison(fixture_id, _fixture_table(pairs), job)
        if expected is not None:
            _require(abs(entry["official_score"] - expected) <= 1e-12, f"package anchor differs for {fixture_id}")
        summary["observed_fixtures"].append(entry)

    tables = []
    table = _fixture_table(C4_PAIRS)
    for chunk in conditional_tables(table, CONDITIONAL_FIXTURES, GATE_SEEDS["conditional_fixtures"]):
        job["null_tables"] += len(chunk)
        tables.extend(chunk)
    for index, sampled in enumerate(tables):
        summary["conditional_fixtures"].append(_fixture_comparison(f"conditional_{index:02}", sampled, job))
    batch = np.stack(tables)
    scores = external.score_count_tables(batch)
    for size in (1, 7, 16):
        by_chunk = np.concatenate([external.score_count_tables(batch[i:i + size])
                                   for i in range(0, len(batch), size)])
        np.testing.assert_array_equal(scores, by_chunk)
    summary["checks"].update(observed_adapter_fixtures="passed", conditional_adapter_fixtures="passed",
                             identical_scores_across_chunk_sizes="passed")


def _run_gate(job, summary):
    summary["audit"] = elementary_audit()
    summary["checks"].update(summary["audit"]["checks"])
    summary["checks"].update(_deterministic_edge_checks())
    if "fixture_checkpoint" not in summary:
        _fixture_panel(job, summary)
    summary["orientation_histogram"] = _histogram_check(job)
    summary["checks"]["null_orientation_histogram"] = "passed"

    cycle = _observations(((1, 2), (2, 4), (4, 1)) * 20, n=3)
    rows = score_dataset(cycle, .05, CYCLE_DRAWS, GATE_SEEDS["directed_cycle"], accounting=job)
    scorecard = {row.method: asdict(row) for row in rows}
    summary["amplified_cycle"] = {"pairs": len(cycle), "methods": scorecard}
    _require(set(scorecard) == METHOD_VERSIONS.keys(), "the five methods did not produce separate results")
    _require(scorecard["bowker"]["rejected"] and scorecard["detailed_balance"]["rejected"],
             "amplified directed cycle was not detected")
    summary["checks"].update(amplified_directed_cycle="passed", five_named_methods="passed")


def _identity(config_path, evidence_dir):
    from irreversibility.DiscreteMetrics import DetBalance

    package = Path(__file__).parent
    filenames = ("inference_validation.py", "tests_of_reversal.py", "external.py", "exact.py", "simulate.py")
    provenance = {
        "config_sha256": _file_hash(config_path),
        "code": {name: _file_hash(package / name) for name in filenames},
        "dependencies": {
            "lock_sha256": _file_hash(config_path.parent / "requirements.lock.txt"),
            "versions": {name: version(name) for name in ("numpy", "scipy", "irreversibility", "threadpoolctl")},
            "official_module_sha256": _file_hash(Path(DetBalance.__file__)),
        },
        "environment": {"python": platform.python_version(), "system": platform.system(),
                        "architecture": platform.machine()},
        "evidence": {name: _file_hash(evidence_dir / name)
                     for name in ("oracles.json", "source_subset.json", "sampler_validation.json")},
        "seeds": GATE_SEEDS,
        "fixture_counts": {"observed": len(_observed_fixtures()), "conditional": CONDITIONAL_FIXTURES},
        "sample_counts": {"histogram": HISTOGRAM_DRAWS, "cycle": CYCLE_DRAWS},
        "tolerances": {"adapter_relative_or_absolute": external.ADAPTER_RTOL,
                       "floating_tie_factor": TIE_FACTOR, "histogram_standard_errors": 7},
    }
    return _digest(provenance), provenance


def _read_artifact(path, key=None):
    if not path.exists():
        return None
    artifact = json.loads(path.read_bytes())
    proof = artifact.pop("artifact_sha256", None)
    if proof != _digest(artifact):
        raise ValueError(f"inference evidence digest differs: {path}")
    if key is not None and artifact["key"] != key:
        return None
    return artifact | {"artifact_sha256": proof}


def load_inference_validation(config_path, evidence_dir=None):
    """Read matching canonical evidence without running the inference panel."""
    config_path = Path(config_path).resolve()
    canonical = config_path.parent / "results/correctness"
    if not (canonical / ARTIFACT).exists():
        return None
    key, _ = _identity(config_path, canonical if evidence_dir is None else Path(evidence_dir))
    return _read_artifact(canonical / ARTIFACT, key)


def _write_artifact(path, artifact):
    return write_json(path, artifact | {"artifact_sha256": _digest(artifact)})


def _retain_fixture_checkpoint(path, provenance, rows):
    previous = _read_artifact(Path(path))
    _require(previous is not None and previous["outcome"] == "failed", "expected a failed inference attempt")
    old = previous["provenance"]
    for label, identity in provenance.items():
        if label == "code":
            identity = {name: digest for name, digest in identity.items() if name != Path(__file__).name}
            actual = {name: digest for name, digest in old[label].items() if name != Path(__file__).name}
        else:
            actual = old[label]
        _require(actual == identity, f"inference fixture checkpoint input changed: {label}")
    expected_checks = ("observed_adapter_fixtures", "conditional_adapter_fixtures",
                       "identical_scores_across_chunk_sizes")
    _require(all(previous["checks"].get(check) == "passed" for check in expected_checks),
             "inference fixture checkpoint is incomplete")
    recorded = next((row for row in rows if row["attempt_id"] == previous["ledger_attempt_id"]), None)
    observed = len(previous["observed_fixtures"])
    conditional = len(previous["conditional_fixtures"])
    _require(recorded is not None and recorded["outcome"] == "failed"
             and recorded["scored_datasets"] == previous["scored_datasets"] == observed + conditional
             and recorded["null_tables"] == previous["null_tables"] == conditional,
             "inference fixture checkpoint accounting differs")
    _require(observed == provenance["fixture_counts"]["observed"]
             and conditional == provenance["fixture_counts"]["conditional"],
             "inference fixture checkpoint allocation differs")
    for row in previous["observed_fixtures"] + previous["conditional_fixtures"]:
        external.check_equivalence(row["official_score"], row["adapter_score"])
    return {
        "observed_fixtures": previous["observed_fixtures"],
        "conditional_fixtures": previous["conditional_fixtures"],
        "checks": {name: previous["checks"][name] for name in expected_checks},
        "fixture_checkpoint": {"path": Path(path).name, "sha256": _file_hash(Path(path)),
                               "ledger_attempt_id": previous["ledger_attempt_id"],
                               "null_tables": conditional, "scored_datasets": observed + conditional},
    }


def run_inference_validation(config_path, evidence_dir, *, fixture_checkpoint=None):
    """Reuse the verified panel, or generate and account for its fixed allocation once."""
    config_path, evidence_dir = Path(config_path).resolve(), Path(evidence_dir).resolve()
    canonical = config_path.parent / "results/correctness"
    canonical.mkdir(parents=True, exist_ok=True)
    ledger = canonical.parent / "budget_ledger.jsonl"
    path = canonical / ARTIFACT
    with (canonical / ".inference_validation.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        key, provenance = _identity(config_path, evidence_dir)
        cached = _read_artifact(path, key)
        if cached is not None:
            if cached["outcome"] != "passed":
                raise RuntimeError(f"inference panel retained status {cached['outcome']}: {path}")
            with record_job("1", "inference_validation_cache", ledger_path=ledger) as job:
                job["cache_key"] = key
                if evidence_dir != canonical:
                    job["bytes_written"] += write_json(evidence_dir / ARTIFACT, cached)
            return cached, True
        if path.exists():
            raise RuntimeError(f"previous inference evidence differs from the current input hashes: {path}")

        config = json.loads(config_path.read_bytes())
        rows = _ledger_rows(ledger)
        null_spent = sum(row["null_tables"] for row in rows)
        dataset_spent = sum(row["scored_datasets"] for row in rows)
        elapsed = sum(row["elapsed_seconds"] for row in rows if row["charge"] == "compute")
        retained = _retain_fixture_checkpoint(fixture_checkpoint, provenance, rows) if fixture_checkpoint else {}
        retained_counts = retained.get("fixture_checkpoint", {"null_tables": 0, "scored_datasets": 0})
        total_draws = HISTOGRAM_DRAWS + CONDITIONAL_FIXTURES + CYCLE_DRAWS
        total_datasets = len(_observed_fixtures()) + CONDITIONAL_FIXTURES + 1
        planned_draws = total_draws - retained_counts["null_tables"]
        planned_datasets = total_datasets - retained_counts["scored_datasets"]
        if (null_spent + planned_draws > config["max_null_tables"]
                or dataset_spent + planned_datasets > config["max_scored_datasets"]
                or elapsed >= config["compute_budget_seconds"]):
            raise RuntimeError("the inference panel exceeds the global budget")

        summary = {
            "key": key, "provenance": provenance, "outcome": "running",
            "checks": {}, "observed_fixtures": [], "conditional_fixtures": [],
            "planned_null_tables": total_draws, "planned_scored_datasets": total_datasets,
        } | retained
        with record_job("1", "inference_validation", ledger_path=ledger) as job:
            job["cache_key"] = key
            summary["ledger_attempt_id"] = job["attempt_id"]
            job["input_sizes"].update(provenance["fixture_counts"])
            job["input_sizes"]["orientation_histogram"] = HISTOGRAM_DRAWS
            job["bytes_written"] += _write_artifact(path, summary)
            try:
                with threadpool_limits(limits=1):
                    _run_gate(job, summary)
                _require(job["null_tables"] == planned_draws and job["scored_datasets"] == planned_datasets,
                         "inference ledger counters differ from the planned allocations")
                summary["outcome"] = "passed"
            except BaseException as exc:
                summary["outcome"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
                summary["error"] = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                summary["null_tables"] = job["null_tables"] + retained_counts["null_tables"]
                summary["scored_datasets"] = job["scored_datasets"] + retained_counts["scored_datasets"]
                job["bytes_written"] += _write_artifact(path, summary)
                if evidence_dir != canonical:
                    job["bytes_written"] += _write_artifact(evidence_dir / ARTIFACT, summary)
        return _read_artifact(path, key), False


def record_stage_one(config_path, out, *, ledger_path):
    """Record the passed evidence and its byte hashes at the Stage 1 decision gate."""
    out = Path(out)
    config_path = Path(config_path)
    gates = {
        "exact_oracles": "oracles.json",
        "original_archive_subset": "source_subset.json",
        "sampler": "sampler_validation.json",
        "inference": ARTIFACT,
    }
    evidence = {}
    for status, filename in gates.items():
        path = out / filename
        artifact = json.loads(path.read_bytes())
        entry = {"path": filename, "sha256": _file_hash(path), "outcome": artifact.get("outcome", "passed")}
        _require(entry["outcome"] == "passed", f"Stage 1 gate unresolved: {status}")
        evidence[status] = entry
        for key in ("key", "checks", "draws", "null_tables", "scored_datasets", "fixture_checkpoint"):
            if key in artifact:
                entry[key] = artifact[key]
    manifest = {"stage": "1", "outcome": "passed", "decision": "continue",
                "config_sha256": _file_hash(config_path), "evidence": evidence}
    with record_job("1", "stage_1_decision", ledger_path=ledger_path) as job:
        job["decision"] = manifest["decision"]
        job["evidence_sha256"] = {name: item["sha256"] for name, item in evidence.items()}
        job["bytes_written"] += write_json(out / "manifest.json", manifest)
    return manifest
