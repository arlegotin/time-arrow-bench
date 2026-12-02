"""The fixed tiny-model sampler panel and its persistent budget reservation."""

from dataclasses import asdict, dataclass
from fcntl import flock, LOCK_EX
from hashlib import sha256
from importlib.metadata import version
from itertools import product
import json
from math import sqrt
import os
from pathlib import Path
import platform
from statistics import median

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from .budget import record_job
from .cli import _THREAD_ENV, write_json
from .exact import exact_transition
from .models import Graph, benchmark_graphs, neighborhood_rates
from .simulate import AgeSampler, EventSampler, SampleCounts, reference_lag, sequential_gap


SAMPLER_SEED = (20261101, 0, 3)
PANEL_DRAWS = 176_000
VALIDATION_DRAW_CEILING = 200_000
ARTIFACT = "sampler_validation.json"
_RESERVATION = "sampler_validation_reservation"
_GRAPH_IDS = ("c4_unit", "k23_balanced", "p3_unit", "k3_unit")


@dataclass(frozen=True)
class PanelCell:
    sampler: str
    graph_id: str
    initial_mask: int | None
    duration: str | None
    tau: float | None
    samples: int


def _graphs():
    return benchmark_graphs() | {"k3_unit": (Graph(3, ((0, 1), (0, 2), (1, 2))), (1, 1, 1))}


def panel():
    """Enumerate all endpoint allocations before the first draw."""
    graphs = _graphs()
    gap = sequential_gap(*graphs["c4_unit"], 512)
    cells = []
    for graph_id in _GRAPH_IDS:
        cells.append(PanelCell("stationary", graph_id, None, None, None, 4_000))
        durations = (("reference", reference_lag(*graphs[graph_id])), ("c4_m512_gap", gap))
        for state, (duration, tau) in product((0, 1), durations):
            for sampler, samples in (("age_transition", 4_000), ("event_reference", 4_000), ("refresh", 2_000)):
                cells.append(PanelCell(sampler, graph_id, state, duration, tau, samples))
    return cells


def _digest(payload):
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return sha256(data).hexdigest()


def _file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def _identity(config_path, evidence_dir):
    root = config_path.parent
    package = Path(__file__).parent
    filenames = ("sampler_validation.py", "simulate.py", "models.py", "exact.py")
    manifest = json.loads((root / "inputs/manifest.json").read_bytes())
    with threadpool_limits(limits=1):
        pool_fields = ("user_api", "internal_api", "version", "architecture", "threading_layer", "num_threads")
        pools = [{field: pool.get(field) for field in pool_fields} for pool in threadpool_info()]
    provenance = {
        "config_sha256": _file_hash(config_path),
        "code": {name: _file_hash(package / name) for name in filenames},
        "dependencies": {
            "lock_sha256": _file_hash(root / "requirements.lock.txt"),
            "versions": {name: version(name) for name in ("numpy", "scipy", "threadpoolctl")},
        },
        "environment": {
            "python": platform.python_version(),
            "architecture": platform.machine(),
            "system": platform.system(),
            "thread_environment": {key: os.environ.get(key, "1") for key in _THREAD_ENV},
            "numerical_backends": sorted(pools, key=_digest),
        },
        "inputs": {
            name: _file_hash(root / "inputs" / name) for name in ("manifest.json", *manifest["files"])
        },
        "evidence": {name: _file_hash(evidence_dir / name) for name in ("oracles.json", "source_subset.json")},
        "seed": list(SAMPLER_SEED),
        "panel_sha256": _digest([asdict(cell) for cell in panel()]),
    }
    return _digest(provenance), provenance


def _read_artifact(path, key):
    if not path.exists():
        return None
    artifact = json.loads(path.read_bytes())
    proof = artifact.pop("artifact_sha256", None)
    if proof != _digest(artifact):
        raise ValueError(f"sampler evidence digest differs: {path}")
    if artifact["key"] != key:
        return None
    return artifact | {"artifact_sha256": proof}


def load_sampler_validation(config_path, evidence_dir=None):
    """Read matching evidence with no sampling, or return None for a missing gate."""
    config_path = Path(config_path).resolve()
    canonical = config_path.parent / "results/correctness"
    if not (canonical / ARTIFACT).exists():
        return None
    key, _ = _identity(config_path, canonical if evidence_dir is None else Path(evidence_dir))
    return _read_artifact(canonical / ARTIFACT, key)


def _write_artifact(path, artifact):
    return write_json(path, artifact | {"artifact_sha256": _digest(artifact)})


def _ledger_rows(ledger):
    if not ledger.exists():
        return []
    return [json.loads(row) for row in ledger.read_text().splitlines()]


def _probabilities(cell, graph, rates):
    process = "refresh" if cell.sampler == "refresh" else "dsp"
    states, pi, _, transition = exact_transition(graph, rates, cell.tau or 0, process)
    expected = pi if cell.initial_mask is None else transition[states.index(cell.initial_mask)]
    return states, expected


def _draw(cell, graph, rates, rng, summary):
    sampler = AgeSampler(graph, rates)
    counts, progress = summary["counts"][cell.sampler], summary["draws_by_sampler"]
    start, tau, samples = cell.initial_mask, cell.tau, cell.samples
    if cell.sampler == "event_reference":
        reference = EventSampler(graph, rates)
        result = []
        for _ in range(samples):
            progress[cell.sampler] += 1
            result.append(reference.advance(start, tau, rng, counts))
        return result

    # Batched endpoints are attempted together and the entire batch is charged on failure.
    progress[cell.sampler] += samples
    if cell.sampler == "stationary":
        return sampler.stationary(rng, size=samples, counts=counts)
    states = np.full(samples, start, dtype=np.uint64)
    if cell.sampler == "age_transition":
        return sampler.advance(states, tau, rng, counts=counts)
    refresh_rate = median(neighborhood_rates(graph, rates))
    return sampler.refresh(states, tau, refresh_rate, rng, counts=counts)


def _compare(states, expected, endpoint_masks, samples):
    masks = np.asarray(endpoint_masks)
    if masks.shape != (samples,):
        raise ArithmeticError("sampler returned the wrong number of endpoints")
    if masks.dtype.kind not in "iu" or masks.min() < 0 or int(masks.max()) > max(states):
        raise ArithmeticError("sampler produced a mask outside the independent-state space")
    histogram = np.bincount(masks.astype(np.int64))
    if set(np.flatnonzero(histogram)).difference(states):
        raise ArithmeticError("sampler produced a mask outside the independent-state space")
    cells = []
    for state, probability in zip(states, expected, strict=True):
        observed = int(histogram[state]) if state < len(histogram) else 0
        probability = float(probability)
        error = observed / samples - probability
        standard_error = sqrt(probability * (1 - probability) / samples)
        impossible = probability == 0 and observed != 0
        residual = error / standard_error if standard_error else (None if error else 0.)
        tolerance = 7 * standard_error + 7 / samples
        cells.append({
            "mask": state, "expected": probability, "observed_count": observed,
            "discrepancy": error, "standardized_residual": residual, "tolerance": tolerance,
            "impossible": impossible, "passed": not impossible and abs(error) <= tolerance,
        })
    return cells


def _run_panel(allocations, summary):
    graphs = _graphs()
    for i, cell in enumerate(allocations):
        graph, rates = graphs[cell.graph_id]
        summary["active_stratum"] = asdict(cell)
        states, expected = _probabilities(cell, graph, rates)
        # Each fixed stratum gets a separate child from the development seed root.
        seed = np.random.SeedSequence(SAMPLER_SEED, spawn_key=(i,))
        draws = _draw(cell, graph, rates, np.random.default_rng(seed), summary)
        results = _compare(states, expected, draws, cell.samples)
        summary["cells"].append(asdict(cell) | {"spawn_key": [i], "endpoints": results})
        residuals = [abs(result["standardized_residual"]) for result in results
                     if result["standardized_residual"] is not None]
        summary["max_standardized_residual"] = max(summary["max_standardized_residual"], *residuals)
        summary["impossible_endpoints"] += sum(
            result["observed_count"] for result in results if result["impossible"]
        )
    summary["active_stratum"] = None
    if any(not cell["passed"] for stratum in summary["cells"] for cell in stratum["endpoints"]):
        raise ArithmeticError("sampler panel has endpoint frequencies outside the fixed envelope")


def run_sampler_validation(config_path, evidence_dir):
    """Reuse the canonical result or spend the sole prespecified panel allocation."""
    config_path, evidence_dir = Path(config_path).resolve(), Path(evidence_dir)
    root = config_path.parent
    canonical = root / "results/correctness"
    canonical.mkdir(parents=True, exist_ok=True)
    artifact_path = canonical / ARTIFACT
    ledger = canonical.parent / "budget_ledger.jsonl"
    with (canonical / ".sampler_validation.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        key, provenance = _identity(config_path, evidence_dir)
        cached = _read_artifact(artifact_path, key)
        if cached is not None:
            if cached["outcome"] != "passed":
                raise RuntimeError(f"sampler panel retains status {cached['outcome']}: {artifact_path}")
            with record_job("1", "sampler_validation_cache", ledger_path=ledger) as job:
                job["cache_key"] = key
                if evidence_dir.resolve() != canonical:
                    job["bytes_written"] += write_json(evidence_dir / ARTIFACT, cached)
            return cached, True

        config = json.loads(config_path.read_bytes())
        rows = _ledger_rows(ledger)
        spent = sum(row["generated_pairs"] + row["transition_draws"] for row in rows)
        validation_spent = sum(row["transition_draws"] for row in rows if row["job_id"] == _RESERVATION)
        elapsed = sum(row["elapsed_seconds"] for row in rows if row["charge"] == "compute")
        allocations = panel()
        planned = sum(cell.samples for cell in allocations)
        if planned != PANEL_DRAWS:
            raise ArithmeticError("fixed sampler allocation differs from its prespecified draw count")
        if validation_spent + planned > VALIDATION_DRAW_CEILING or artifact_path.exists():
            raise RuntimeError("an earlier sampler panel is already charged; a full rerun exceeds the validation cap")
        if spent + planned > config["max_transition_draws"] or elapsed >= config["compute_budget_seconds"]:
            raise RuntimeError("the sampler panel exceeds the global transition or compute budget")

        summary = {
            "key": key, "provenance": provenance, "outcome": "running", "planned_draws": planned,
            "draws_by_sampler": dict.fromkeys({cell.sampler for cell in allocations}, 0),
            "counts": {cell.sampler: SampleCounts() for cell in allocations},
            "cells": [], "active_stratum": None, "max_standardized_residual": 0.,
            "impossible_endpoints": 0, "transition_draws_before_panel": spent,
        }
        # The reservation is durable before generation, including after an uncatchable stop.
        with record_job("1", _RESERVATION, ledger_path=ledger) as job:
            job["cache_key"] = key
            job["transition_draws"] = planned
            job["input_sizes"]["strata"] = len(allocations)
            summary["ledger_reservation"] = job["attempt_id"]

        with record_job("1", "sampler_validation", ledger_path=ledger) as job:
            job["cache_key"] = key
            job["reservation_attempt_id"] = summary["ledger_reservation"]
            summary["ledger_measurement"] = job["attempt_id"]
            initial = summary | {"counts": {name: asdict(value) for name, value in summary["counts"].items()}}
            job["bytes_written"] += _write_artifact(artifact_path, initial)
            try:
                with threadpool_limits(limits=1):
                    _run_panel(allocations, summary)
                summary["outcome"] = "passed"
            except BaseException as exc:
                summary["outcome"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
                summary["error"] = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                summary["draws"] = sum(summary["draws_by_sampler"].values())
                summary["counts"] = {name: asdict(value) for name, value in summary["counts"].items()}
                job["actual_endpoint_draws"] = summary["draws"]
                job["events"] = summary["counts"]["event_reference"]["events"]
                job["bytes_written"] += _write_artifact(artifact_path, summary)
        result = _read_artifact(artifact_path, key)
        if evidence_dir.resolve() != canonical:
            write_json(evidence_dir / ARTIFACT, result)
        return result, False
