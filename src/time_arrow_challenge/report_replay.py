"""Integrity checks and narrowly budgeted fixture replay for the release."""

from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import combinations
from math import isclose, isfinite
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
from scipy.special import xlogy
from scipy.stats import binom

from .exact import assert_reference, exact_joint
from .experiment import Cell, _dataset_id, _seed_lineage, seed_for
from .models import benchmark_graphs
from .report import (_cell_key, _checked_file, _evidence_path, _member, _read_json, _read_lines)
from .simulate import Observations


def _check(condition, detail):
    if not condition:
        raise ValueError(detail)


def _near(actual, expected, label, atol=1e-12, rtol=1e-10):
    _check(isclose(actual, expected, abs_tol=atol, rel_tol=rtol),
           f"{label} differs: {actual!r} vs {expected!r}")


def _pair_counts(x, y, labels):
    return np.bincount(np.searchsorted(labels, x) * len(labels) + np.searchsorted(labels, y),
                       minlength=len(labels)**2).reshape(len(labels), len(labels))


def _observations(folder, record):
    path = _checked_file(folder / "observations.npz", record["data_sha256"])
    with np.load(path, allow_pickle=False) as file:
        observations = Observations(file["starts"], file["ends"], len(file["channel_order"]),
                                    file["channel_order"], file["ids"], file["start_times"], file["end_times"])
        x, y = observations.start_masks, observations.end_masks
        labels = np.union1d(x, y)
        counts = _pair_counts(x, y, labels)
        _check(np.array_equal(labels, file["alphabet"]) and np.array_equal(counts, file["counts"]),
               f"reconstructed count table differs for {path}")
    _check(len(observations) == record["cell"]["pairs"] == record["within_window_transitions"],
           f"pair count differs for {path}")
    _check(list(observations.channel_order) == record["channel_order"], f"channel order differs for {path}")
    _check(len(labels) == record["observed_alphabet_size"], f"alphabet size differs for {path}")
    _check(np.array_equal(observations.ids, np.arange(len(observations))), f"episode IDs differ for {path}")
    end = observations.end_times
    start = observations.start_times
    assert_reference(end - start, record["tau"], f"duration for {path}")
    if record["cell"]["design"] == "sequential":
        assert_reference(start[1:] - end[:-1], record["gap"], f"gap for {path}")
        _near(end[-1] - start[0], record["horizon"], f"horizon for {path}")
    else:
        _check(np.count_nonzero(start) == 0, f"independent timestamp slots differ for {path}")
    return observations, labels, counts


def _bowker_terms(table):
    x, y = np.triu_indices(len(table), 1)
    forward, backward = table[x, y], table[y, x]
    good = forward + backward > 0
    score = np.sum((forward[good] - backward[good])**2 / (forward[good] + backward[good]))
    return float(score), int((~good).sum()), int((forward + backward == 1).sum())


def _sign_tail(positive, negative):
    return min(1., 2 * float(binom.cdf(min(positive, negative), positive + negative, .5)))


def _det_balance(counts):
    total = 0.
    empty = 0
    for incoming, outgoing in zip(counts.T, counts, strict=True):
        a, b = incoming.sum(), outgoing.sum()
        if a == 0 or b == 0:
            empty += 1
            continue
        p, q = incoming / a, outgoing / b
        mixture = (p + q) / 2
        total += (a + b) * (xlogy(p, p) + xlogy(q, q) - xlogy(p + q, mixture)).sum() / 2
    return float(total), empty


def _audit_statistics(observations, counts, record, methods, atol, rtol):
    """Independently recompute the five observed scores and analytic p-values."""
    x = observations.start_masks
    y = observations.end_masks
    sx, sy = np.bitwise_count(x).astype(np.int64), np.bitwise_count(y).astype(np.int64)
    signed = (sx - sy) * np.bitwise_count(x & y)
    signed_sum = int(signed.sum())
    positive, negative = np.count_nonzero(signed > 0), np.count_nonzero(signed < 0)
    overlap_p = _sign_tail(positive, negative) if np.unique(np.abs(signed[signed != 0])).size <= 1 else None
    bowker, zero_edges, singleton_edges = _bowker_terms(counts)
    _check((zero_edges, singleton_edges) == (record["zero_count_edges"], record["one_count_edges"]),
           "observed edge diagnostics differ")
    levels = np.union1d(sx, sy)
    counts_only = _pair_counts(sx, sy, levels)
    count_value = _bowker_terms(counts_only)[0]
    count_p = (1. if len(levels) == 1 else _sign_tail(counts_only[0, 1], counts_only[1, 0])) if len(levels) <= 2 else None
    a, b = observations.x0, observations.x1
    binary = [a[:, u] * b[:, v] - a[:, v] * b[:, u]
              for u, v in combinations(range(observations.n), 2)]
    restricted_score = max((abs(np.sum(values)) for values in binary), default=0)
    restricted_p = min(1., len(binary) * min(
        (_sign_tail(np.count_nonzero(values > 0), np.count_nonzero(values < 0)) for values in binary),
        default=1.,
    )) if binary else 1.
    det_balance, empty = _det_balance(counts)
    expected = {
        "overlap": (abs(signed_sum), overlap_p), "bowker": (bowker, None),
        "count_bowker": (count_value, count_p), "two_bit": (restricted_score, restricted_p),
        "detailed_balance": (det_balance, None),
    }
    for method, result in methods.items():
        score, p = expected[method]
        _near(result["statistic"], float(score), f"{method} observed statistic", atol, rtol)
        archived_p = result["p"]
        _check(isfinite(archived_p) and 0 <= archived_p <= 1, f"{method} has invalid p-value")
        _check(result["rejected"] == (archived_p <= result["cutoff"] == record["cutoff"]),
               f"{method} decision or cutoff differs")
        if p is not None:
            _near(archived_p, p, f"{method} exact p-value", atol, rtol)
        elif result["B"]:
            _check(result["B"] == record["requested_B"] and archived_p > 0,
                   f"{method} randomization settings differ")
            _near(archived_p * (result["B"] + 1), round(archived_p * (result["B"] + 1)),
                  f"{method} randomization p-value grid")
        else:
            _near(archived_p, 1., f"{method} constant p-value", atol, rtol)
        if method == "overlap":
            _near(result["signed_mean"], signed_sum / len(observations), "signed overlap", atol, rtol)
        if method == "detailed_balance":
            diagnostics = result["diagnostics"]
            _near(diagnostics["official_score"], det_balance, "archived official-adapter equivalence", 1e-11, 1e-11)
            _check(diagnostics["empty_either"] == empty, "official empty-direction count differs")


def _raw_record(archive, ledger, row):
    folder = _member(archive.results, row["artifact_dir"])
    entry = ledger.entry(row["attempt_id"])
    path = folder / "manifest.json"
    if "manifest_sha256" in entry:
        _checked_file(path, entry["manifest_sha256"])
    else:
        _check(entry["stage"] in {"2", "3"}, f"missing confirmation manifest hash for {path}")
    record = _read_json(path)
    _check(record["attempt_id"] == row["attempt_id"] and entry.get("outcome") == record["status"],
           f"raw attempt identity or status differs for {path}")
    for name, digest in record["artifacts"].items():
        _checked_file(_member(folder, name), digest)
    return folder, record


def _development_manifest_paths(archive, ledger):
    """Include files promised by gate and ledger records before discovering residual files."""
    locations = {
        (row["attempt_id"], row["artifact_dir"])
        for row in ledger.entries()
        if row.get("stage") in {"2", "3"} and row.get("artifact_dir")
    }
    gate_attempt_ids = set()
    for name, filename in (
        ("calibration", "calibration.json"),
        ("effective_calibration", "calibration_worker_recheck.json"),
        ("pilot", "pilot.json"),
    ):
        gate = archive.gates.get(name)
        path = archive.results / "correctness" / filename
        if gate is None and not archive.protocol and path.is_file():
            gate = _read_json(path)
        if gate is None:
            continue
        for group in ("end_to_end", "warm_shared", "warm_isolated", "attempts"):
            for row in gate.get(group, ()):
                if row.get("artifact_dir"):
                    locations.add((row["attempt_id"], row["artifact_dir"]))
        gate_attempt_ids.update(gate.get("attempt_ids", ()))
    folders = {folder for _, folder in locations}
    unresolved = gate_attempt_ids - {attempt_id for attempt_id, _ in locations}
    folders.update(f"raw/{attempt_id}" for attempt_id in unresolved)
    return {_member(archive.results, folder) / "manifest.json" for folder in folders}


def _audit_development(archive, ledger, confirmed):
    """Check all additional measured attempt files without rerunning development scores."""
    counts = Counter()
    paths = _development_manifest_paths(archive, ledger)
    paths.update((archive.results / "raw").glob("*/manifest.json"))
    for path in sorted(paths):
        if path.parent.name in confirmed:
            continue
        manifest = _read_json(path)
        # Custom scratch and archived developmental outputs can share a results root.
        if not ledger.has_attempt(manifest["attempt_id"]):
            raise ValueError(f"unaccounted raw attempt {path}")
        folder, record = _raw_record(archive, ledger, manifest)
        counts["other_attempt_manifests"] += 1
        counts["other_artifact_files"] += len(record["artifacts"])
        if record["status"] == "passed" and "observations.npz" in record["artifacts"]:
            _observations(folder, record)
            counts["other_count_tables"] += 1
        elif record["status"] == "passed":
            ref = record["oracle"]
            original = _member(archive.results, f"raw/{ref['attempt_id']}")
            _checked_file(original / "observations.npz", record["data_sha256"])
            _checked_file(original / "oracle.json", ref["sha256"])
    return dict(counts)


def _audit_analytics(archive, analytic):
    """Compare rederived C4 constants and tables to the separately frozen gate evidence."""
    oracle = archive.results / "correctness/oracles.json"
    if not archive.gates.get("correctness"):
        reference = analytic["reference"]
        for field, rational in {"cubic": -9 / 512, "overlap_mean": -9 / 128,
                                "three_bit_tv": 9 / 128, "four_bit_tv": 27 / 256,
                                "full_reversal_tv": 9 / 64, "minus": 229 / 2304,
                                "plus": 67 / 2304}.items():
            _near(reference[field], rational, field)
        return "rational C4 anchors"
    recorded = _read_json(oracle)["fixtures"]["c4_unit"]["lags"]
    for row in analytic["short"], analytic["reference"], analytic["late"]:
        prior = next(value for value in recorded if isclose(value["lag"], row["lag"]))
        for key, other in (("overlap_mean", "aggregate"), ("full_reversal_tv", "tv_full"),
                           ("refresh_kl_nats", "refresh_kl_nats")):
            _near(row[key], prior[other], key)
        for key in ("dsp_joint", "refresh_joint", "dsp_generator", "refresh_generator"):
            if key in row:
                assert_reference(row[key], prior[key], key)
        if "overlap_law" in prior:
            for pairs, power in prior["overlap_law"]["power"].items():
                _near(row["overlap_power"][pairs], power, "reference overlap power")
        if "power_upper_bounds" in prior:
            for pairs, bound in prior["power_upper_bounds"].items():
                _near(row["power_upper"][pairs], bound, "late-lag power bound",
                      atol=row["numeric_allowance"])
    return "frozen exact oracle"


def audit_archive(archive, ledger, analytic):
    protocol = archive.protocol
    results = archive.results
    counts = Counter()
    analytic_source = _audit_analytics(archive, analytic)
    for path, digest in protocol.get("source_hashes", {}).items():
        _checked_file(_evidence_path(results, path), digest)
        counts["source_hashes"] += 1
    if not archive.run:
        counts.update(_audit_development(archive, ledger, set()))
        result = {"analytic_comparison": analytic_source, "fixture_locations": {}}
        if counts:
            result["audit_counts"] = dict(sorted(counts.items()))
        return result

    methods = protocol["methods"]
    tolerances = protocol.get("tolerances", {})
    absolute = tolerances.get("matrix_absolute", 1e-12)
    relative = tolerances.get("matrix_relative", 1e-10)
    cells = {_cell_key(row): row for row in protocol["cells"]}
    expected = {}
    for key, row in cells.items():
        cell = Cell(*key, row["repeats"])
        for repeat in range(row["repeats"]):
            expected[_dataset_id("confirmation", cell, repeat)] = (cell, repeat)
    by_dataset = defaultdict(dict)
    metric_entries = defaultdict(list)
    for entry in archive.snapshots["metrics"]:
        dataset_id = entry["dataset_id"]
        method = entry["method_result"]["method"]
        _check(method not in by_dataset[dataset_id], "duplicate dataset method measurement")
        by_dataset[dataset_id][method] = entry["method_result"]
        metric_entries[dataset_id].append(entry)
    selected, confirmed = set(), set()
    fixture_locations = {}
    fixtures = {expected["dataset_id"]: process for process, expected in protocol.get("release_fixtures", {}).items()}
    cache = {}
    for row in archive.snapshots["datasets"]:
        dataset_id = row["dataset_id"]
        _check(dataset_id in expected and dataset_id not in selected, f"duplicate or unknown dataset {dataset_id}")
        selected.add(dataset_id)
        cell, repeat = expected[dataset_id]
        _check(row["cell"] == asdict(cell) and row["repeat_id"] == repeat, f"cell identity differs for {dataset_id}")
        folder, record = _raw_record(archive, ledger, row)
        confirmed.add(record["attempt_id"])
        counts["confirmation_attempt_manifests"] += 1
        counts["confirmation_artifact_files"] += len(record["artifacts"])
        _check({k: v for k, v in row.items() if k != "attempt_history"}
               == {k: v for k, v in record.items() if k != "methods"},
               f"snapshot metadata differs from raw manifest for {dataset_id}")
        archived_methods = record["methods"]
        _check(archived_methods == by_dataset[dataset_id], f"snapshot scores differ for {dataset_id}")
        _check(set(archived_methods) == set(methods), f"method coverage differs for {dataset_id}")
        for metric in metric_entries[dataset_id]:
            _check(metric["cell"] == row["cell"] and metric["repeat_id"] == repeat
                   and metric["attempt_id"] == row["attempt_id"],
                   f"metric identity differs for {dataset_id}")
        _check(all(score["status"] == record["status"] and score["version"] == methods[method]
                   for method, score in archived_methods.items()), f"method status or version differs for {dataset_id}")
        ledger_entry = ledger.entry(record["attempt_id"])
        _check(record["protocol_sha256"] == archive.protocol_sha256, "raw protocol identity differs")
        _check(row["seed_lineage"] == _seed_lineage({
            purpose: seed_for("confirmation", cell, repeat, purpose)
            for purpose in ("stationarity", "transition", "conditional")
        }), f"seed lineage differs for {dataset_id}")
        if record["status"] != "passed":
            _check(all("p" not in score and "rejected" not in score for score in archived_methods.values()),
                   f"failed dataset has numerical decisions for {dataset_id}")
            counts["failed_datasets"] += 1
            continue
        measurements = _read_lines(folder / "measurements.jsonl")
        _check(len(measurements) == len(methods)
               and {line["method_result"]["method"]: line["method_result"] for line in measurements} == archived_methods,
               f"raw measurements differ for {dataset_id}")
        observations, labels, table = _observations(folder, record)
        _audit_statistics(observations, table, record, archived_methods, absolute, relative)
        oracle = _read_json(folder / "oracle.json")
        _check(all(oracle[k] == record[k] for k in ("attempt_id", "dataset_id", "data_sha256", "config_sha256")),
               f"oracle identity differs for {dataset_id}")
        _check(record["oracle"]["sha256"] == record["artifacts"]["oracle.json"],
               f"oracle hash link differs for {dataset_id}")
        key = cell.graph_id, cell.process, record["tau"]
        if key not in cache:
            graph, rates = benchmark_graphs()[cell.graph_id]
            states, stationary, _, joint = exact_joint(graph, rates, record["tau"], cell.process)
            cache[key] = (list(states), stationary, joint)
        states, stationary, joint = cache[key]
        _check(oracle["exact"]["states"] == states and set(labels.tolist()) <= set(states),
               f"state support differs for {dataset_id}")
        assert_reference(oracle["exact"]["pi"], stationary, "oracle stationary law")
        assert_reference(oracle["exact"]["joint"], joint, "oracle observation law")
        for field in ("requested_B", "chunk_size"):
            expected_value = protocol["B" if field == "requested_B" else field]
            _check(record[field] == expected_value, f"raw {field} differs for {dataset_id}")
        _check(ledger_entry["generated_pairs"] == cell.pairs and ledger_entry["transition_draws"] == cell.gaps,
               f"ledger sample counts differ for {dataset_id}")
        if dataset_id in fixtures:
            fixture_locations[fixtures[dataset_id]] = folder
        counts["valid_datasets"] += 1
        counts["observed_count_tables"] += 1
        counts["rederived_observed_scores"] += len(archived_methods)

    for failure in archive.snapshots["failures"]:
        counts["retained_physical_failures"] += 1
        if failure["attempt_id"] not in confirmed:
            _raw_record(archive, ledger, failure)
            confirmed.add(failure["attempt_id"])
    missing = {row["dataset_id"] for row in archive.snapshots["missing"]}
    _check(missing == set(expected) - selected and len(missing) == len(archive.snapshots["missing"]),
           "missing and selected IDs do not partition the frozen plan")
    _check(set(by_dataset) == selected, "snapshot contains measurements for the wrong datasets")
    totals = {"planned": len(expected), "passed": counts["valid_datasets"],
              "failed": counts["failed_datasets"], "missing": len(missing),
              "method_rows": len(archive.snapshots["metrics"])}
    _check(archive.run["counts"] == totals, "run manifest counts differ from the snapshots")
    counts.update(_audit_development(archive, ledger, confirmed))
    return {"analytic_comparison": analytic_source, "audit_counts": dict(sorted(counts.items())),
            "run_counts": totals, "fixture_locations": fixture_locations}


def audit_fixture(archive, ledger, process, folder):
    """Draw only the fixed fixture's stored null randomization, charging all repeated scores."""
    from .tests_of_reversal import score_dataset

    protocol = archive.protocol
    expected = protocol["release_fixtures"][process]
    unverified = _read_json(folder / "manifest.json")
    ledger_entry = ledger.entry(unverified["attempt_id"])
    record = _read_json(_checked_file(folder / "manifest.json", ledger_entry["manifest_sha256"]))
    _check(record["dataset_id"] == expected["dataset_id"] and record["repeat_id"] == expected["repeat_id"]
           and _cell_key(record["cell"]) == tuple(expected["cell"])
           and record["protocol_sha256"] == archive.protocol_sha256
           and record["seed_lineage"] == expected["seed_lineage"]
           and record["status"] == "passed",
           f"frozen {process} release fixture identity differs")
    for name, digest in record["artifacts"].items():
        _checked_file(_member(folder, name), digest)
    observations = _observations(folder, record)[0]
    seed_record = expected["seed_lineage"]["purposes"]["conditional"]
    seed = np.random.SeedSequence(**seed_record)
    method_names = list(protocol["methods"])
    attempt = uuid4().hex
    start = perf_counter()
    ledger.reserve(attempt, "5", {"scored_datasets": 1, "null_tables": protocol["B"], "elapsed_seconds": 10.},
                   namespace="confirmation", job_id="release-fixture-replay", process=process,
                   dataset_id=record["dataset_id"], protocol_sha256=archive.protocol_sha256)
    accounting = {"scored_datasets": 0, "null_tables": 0}
    status = "failed"
    try:
        rederived = score_dataset(observations, record["cutoff"], protocol["B"], seed,
                                  chunk_size=protocol["chunk_size"], methods=method_names, accounting=accounting)
        rtol = protocol["tolerances"]["official_adapter"]
        values = {}
        for result in rederived:
            prior = record["methods"][result.method]
            _near(result.statistic, prior["statistic"], f"{process} {result.method} fixture score", rtol, rtol)
            _near(result.p, prior["p"], f"{process} {result.method} fixture p-value")
            _check(result.rejected == prior["rejected"] and result.cutoff == prior["cutoff"],
                   f"{process} {result.method} fixture decision differs")
            if result.signed_mean is not None:
                _near(result.signed_mean, prior["signed_mean"], "fixture overlap sign")
            values[result.method] = {"statistic": result.statistic, "p": result.p, "rejected": result.rejected,
                                     "signed_mean": result.signed_mean}
        status = "passed"
    finally:
        ledger.finish(attempt, status, accounting | {"elapsed_seconds": perf_counter() - start})
    return {"dataset_id": record["dataset_id"], "attempt_id": record["attempt_id"],
            "replay_ledger_attempt": attempt, "data_sha256": record["data_sha256"], "seed": seed_record,
            "cutoff": record["cutoff"], "results": values, "charged": accounting}
