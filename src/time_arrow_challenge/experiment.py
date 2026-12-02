"""Fixed protocols and a serial, budgeted experiment runner."""

from dataclasses import asdict, dataclass, field
from functools import lru_cache
from hashlib import file_digest, sha256
import json
from itertools import product
from math import isfinite, sqrt
from multiprocessing import Pipe
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import perf_counter, perf_counter_ns
from uuid import uuid4

import numpy as np
import psutil

from .budget import ledger_lock
from .models import benchmark_graphs, neighborhood_rates
from .simulate import BRIDGE_EPSILON, REFERENCE_LAG, reference_lag


GRAPH_IDS = {"c4_unit": 0, "c5_unit": 1, "k23_balanced": 2, "p3_unit": 3, "c4_unbalanced": 4}
PROCESS_IDS = {"dsp": 0, "refresh": 1}
DESIGN_IDS = {"independent": 0, "sequential": 1}
LAG_IDS = {"short": 0, "reference": 1, "late": 2, "normalized": 3}
NAMESPACE_IDS = {"development": 0, "confirmation": 1, "repair": 2}
PURPOSE_IDS = {"stationarity": 0, "transition": 1, "conditional": 2}
LANE_IDS = {"benchmark": 0, "calibration": 1, "pilot": 2}
COUNTERS = ("scored_datasets", "generated_pairs", "transition_draws", "null_tables",
            "bytes_written", "elapsed_seconds")
MIB = 1024**2
GIB = 1024**3


@dataclass(frozen=True)
class Cell:
    graph_id: str
    process: str
    design: str
    lag_id: str
    pairs: int
    repeats: int

    @property
    def tau(self):
        if self.lag_id == "normalized":
            return reference_lag(*benchmark_graphs()[self.graph_id])
        return {"short": .02, "reference": REFERENCE_LAG, "late": 2.}[self.lag_id]

    @property
    def repeat_ids(self):
        return range(self.repeats)

    @property
    def key(self):
        return (self.graph_id, self.process, self.design, self.lag_id, self.pairs)

    @property
    def cost_class(self):
        if self.design == "sequential":
            return "sequential"
        if self.graph_id != "c4_unit":
            return "independent_robustness"
        return "independent_c4_small" if self.pairs == 128 else "independent_c4_large"

    @property
    def gaps(self):
        return self.pairs - 1 if self.design == "sequential" else 0


def _c4(process, lag, pairs, repeats=200, design="independent"):
    return Cell("c4_unit", process, design, lag, pairs, repeats)


def enumerate_cells(protocol) -> list[Cell]:
    """Expand the protocol in the predeclared confirmation order."""
    if protocol not in ("full", "reduced"):
        raise ValueError(f"unknown protocol {protocol!r}")
    full = protocol == "full"
    cells = [_c4("dsp", "reference", 512), _c4("refresh", "reference", 512, 400)]
    cells.extend(_c4(p, "late", 2048) for p in PROCESS_IDS)
    cells.extend(_c4(p, "reference", m, 100, "sequential")
                 for m, p in product((512, 2048) if full else (512,), PROCESS_IDS))
    graphs = ("k23_balanced", "p3_unit", "c5_unit", "c4_unbalanced") if full else ("k23_balanced", "p3_unit")
    cells.extend(Cell(g, p, "independent", "normalized", 2048, 100)
                 for g, p in product(graphs, PROCESS_IDS))
    core = product(("short", "reference", "late"), (128, 512, 2048), PROCESS_IDS)
    existing = {cell.key for cell in cells}
    for lag, pairs, process in core if full else product(("short",), (128,), PROCESS_IDS):
        cell = _c4(process, lag, pairs)
        if cell.key not in existing:
            cells.append(cell)
    return cells


def seed_for(namespace, cell, repeat_id, purpose, *, lane="benchmark", score_repeat=0) -> np.random.SeedSequence:
    """Derive a stream directly, independent of job order and other streams."""
    for name, value in (("repeat_id", repeat_id), ("score_repeat", score_repeat)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if score_repeat and purpose != "conditional":
        raise ValueError("only conditional tables can be redrawn for a fixed dataset")
    lineage = (GRAPH_IDS[cell.graph_id], PROCESS_IDS[cell.process], DESIGN_IDS[cell.design],
               LAG_IDS[cell.lag_id], cell.pairs, repeat_id, PURPOSE_IDS[purpose],
               LANE_IDS[lane], score_repeat)
    return np.random.SeedSequence([20261101, NAMESPACE_IDS[namespace]], spawn_key=lineage)


@dataclass(frozen=True)
class Limits:
    compute_budget_seconds: float = 14400
    locked_stage_budget_seconds: float = 7800
    reporting_reserve_seconds: float = 1200
    dataset_timeout_seconds: float = 10
    max_scored_datasets: int = 5500
    max_development_scores: int = 200
    max_repair_scores: int = 200
    max_transition_draws: int = 10_000_000
    max_null_tables: int = 6_000_000
    max_tree_rss_bytes: int = field(default_factory=lambda: min(4 * GIB, psutil.virtual_memory().total // 5))
    max_project_bytes: int = 4 * GIB
    max_raw_bytes: int = 512 * MIB
    min_free_bytes: int = 2 * GIB

    @classmethod
    def for_config(cls, config):
        ceilings = cls()
        keys = ("compute_budget_seconds", "locked_stage_budget_seconds", "dataset_timeout_seconds",
                "max_scored_datasets", "max_transition_draws", "max_null_tables")
        return cls(**{key: min(getattr(ceilings, key), config[key]) for key in keys if key in config})


def _json_bytes(data):
    return (json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def _digest(data):
    return sha256(data).hexdigest()


def _dataset_id(namespace, cell, repeat_id, lane="benchmark"):
    return _digest(_json_bytes((namespace, cell.key, repeat_id, lane)))


def _attempt_id(dataset_id, config_hash, chunk_size, score_repeat, method, protocol_sha256, ordinal):
    identity = (dataset_id, config_hash, chunk_size, score_repeat, method)
    if protocol_sha256 is not None:
        identity += (protocol_sha256, ordinal)
    return _digest(_json_bytes(identity))


def _sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish(path, content):
    pending = path.with_suffix(path.suffix + ".pending")
    with pending.open("xb") as file:
        file.write(content)
        file.flush()
        os.fsync(file.fileno())
    os.replace(pending, path)
    _sync_directory(path.parent)
    return len(content)


class BudgetLedger:
    """Replay the existing ledger once and account for durable reservations."""

    def __init__(self, path, *, limits=None):
        self.path = Path(path)
        self.limits = limits or Limits()
        self.totals = dict.fromkeys(COUNTERS, 0)
        self.stage_seconds = {}
        self.namespace_scores = {}
        self.pending = set()
        self.pending_bytes = 0
        self._attempts = {}
        self._lock = None

    def __enter__(self):
        self._lock_context = ledger_lock(self.path)
        self._lock = self._lock_context.__enter__()
        try:
            if self.path.is_file():
                with self.path.open() as file:
                    for line in file:
                        self._apply(json.loads(line))
        except BaseException:
            self._lock_context.__exit__(*sys.exc_info())
            raise
        return self

    def __exit__(self, *exc):
        self._lock_context.__exit__(*exc)

    def _apply(self, entry):
        attempt = entry["attempt_id"]
        previous = self._attempts.get(attempt)
        if previous is not None and (attempt not in self.pending or entry.get("event") != "terminal"):
            raise ValueError(f"duplicate ledger attempt {attempt}")
        self._attempts[attempt] = entry
        for sign, row in ((-1, previous), (1, entry)):
            if row is None:
                continue
            if row.get("charge", "compute") == "compute":
                elapsed = sign * row.get("elapsed_seconds", 0)
                stage = row.get("stage", "")
                self.totals["elapsed_seconds"] += elapsed
                self.stage_seconds[stage] = self.stage_seconds.get(stage, 0) + elapsed
            for key in COUNTERS[:-1]:
                self.totals[key] += sign * row.get(key, 0)
            namespace = row.get("namespace")
            if namespace:
                self.namespace_scores[namespace] = (
                    self.namespace_scores.get(namespace, 0) + sign * row.get("scored_datasets", 0)
                )
        if entry.get("event") == "reservation":
            self.pending.add(attempt)
            self.pending_bytes += entry.get("bytes_written", 0)
        elif previous is not None:
            self.pending.remove(attempt)
            self.pending_bytes -= previous.get("bytes_written", 0)

    def has_attempt(self, attempt_id):
        return attempt_id in self._attempts

    def entry(self, attempt_id):
        return self._attempts[attempt_id].copy()

    def entries(self):
        return (entry.copy() for entry in self._attempts.values())

    def _append(self, entry):
        if self._lock is None or self._lock.closed:
            raise RuntimeError("open the ledger before appending")
        with self.path.open("ab") as file:
            file.write(_json_bytes(entry))
            file.flush()
            os.fsync(file.fileno())
        self._apply(entry)

    def _check_budget(self, stage, planned, namespace):
        limits, totals = self.limits, self.totals
        future = {key: totals[key] + planned.get(key, 0) for key in COUNTERS}
        if future["generated_pairs"] + future["transition_draws"] > limits.max_transition_draws:
            raise RuntimeError("budget exhausted for generated pairs and transition_draws")
        reporting = limits.reporting_reserve_seconds if stage in ("2", "3", "4", "repair") else 0
        for key, limit in (
            ("scored_datasets", limits.max_scored_datasets),
            ("null_tables", limits.max_null_tables),
            ("elapsed_seconds", limits.compute_budget_seconds - reporting),
        ):
            if future[key] > limit:
                raise RuntimeError(f"budget exhausted for {key}")
        stage_caps = {"2": 600, "3": 1200, "4": limits.locked_stage_budget_seconds, "5": 1200, "repair": 1800}
        if stage in stage_caps and self.stage_seconds.get(stage, 0) + planned.get("elapsed_seconds", 0) > stage_caps[stage]:
            raise RuntimeError(f"stage {stage} elapsed_seconds budget exhausted")
        score_caps = {"development": limits.max_development_scores, "repair": limits.max_repair_scores}
        if namespace in score_caps and self.namespace_scores.get(namespace, 0) + planned.get("scored_datasets", 0) > score_caps[namespace]:
            raise RuntimeError(f"{namespace} scored_datasets budget exhausted")

    def reserve(self, attempt_id, stage, planned, *, namespace=None, **details):
        if self.has_attempt(attempt_id):
            raise ValueError(f"duplicate ledger attempt {attempt_id}")
        if set(planned) - set(COUNTERS) or any(not isfinite(v) or v < 0 for v in planned.values()):
            raise ValueError("invalid reservation counters")
        self._check_budget(stage, planned, namespace)
        self._append({"attempt_id": attempt_id, "stage": stage, "namespace": namespace,
                      "charge": "compute", "event": "reservation", "outcome": "pending",
                      **details, **planned})

    def finish(self, attempt_id, outcome, actuals, **details):
        if attempt_id not in self.pending:
            raise ValueError(f"attempt {attempt_id} has no pending reservation")
        reserved = self._attempts[attempt_id]
        excess = [key for key, value in actuals.items()
                  if key in COUNTERS[:-1] and value > reserved.get(key, 0)]
        self._append(reserved | actuals | details | {"event": "terminal", "outcome": outcome,
                                                     "reservation_exceeded": excess or None})
        if excess:
            raise RuntimeError(f"attempt {attempt_id} exceeded its reservation for {', '.join(excess)}")


def _storage_reservation(pairs):
    # Observations store 20 bytes per pair before compression. The rest covers
    # table/header metadata, two JSONL copies of method fields, and control records.
    return 32 * 1024 + 20 * pairs


def forecast(protocol, measured_costs, ledger, *, fixed_seconds=0., bytes_available=None,
             completed=(), B=999, startup_scores=0, snapshot_bytes=0, project_bytes_available=None) -> dict:
    """Forecast remaining cells using the maximum measured cost in each class."""
    completed = set(completed)
    classes = {}
    counts = dict.fromkeys(COUNTERS[:-1], 0)
    for cell in enumerate_cells(protocol):
        left = sum((cell.key, repeat_id) not in completed for repeat_id in cell.repeat_ids)
        if not left:
            continue
        maximum = float(measured_costs[cell.cost_class])
        if not isfinite(maximum) or maximum < 0:
            raise ValueError(f"invalid cost for {cell.cost_class}")
        group = classes.setdefault(cell.cost_class, {"datasets": 0, "max_seconds": maximum,
                                                     "forecast_seconds": 0.})
        group["datasets"] += left
        group["forecast_seconds"] = 2 * maximum * group["datasets"]
        counts["scored_datasets"] += left
        counts["generated_pairs"] += left * cell.pairs
        counts["transition_draws"] += left * cell.gaps
        counts["null_tables"] += left * B
        counts["bytes_written"] += left * _storage_reservation(cell.pairs)
    cost = sum(group["forecast_seconds"] for group in classes.values()) + fixed_seconds
    blocks = []
    try:
        ledger._check_budget("4", counts | {"elapsed_seconds": cost,
                                             "scored_datasets": counts["scored_datasets"] + startup_scores},
                             "confirmation")
    except RuntimeError as exc:
        blocks.append(str(exc))
    if bytes_available is not None and counts["bytes_written"] > bytes_available:
        blocks.append("project/raw storage or volume headroom")
    if project_bytes_available is not None and counts["bytes_written"] + snapshot_bytes > project_bytes_available:
        blocks.append("project or volume headroom including result snapshots")
    return {"protocol": protocol, "fits": not blocks, "blocks": blocks, "cost_classes": classes,
            "forecast_seconds": cost, "fixed_seconds": fixed_seconds,
            "reporting_reserve_seconds": ledger.limits.reporting_reserve_seconds,
            "remaining_demand": counts, "bytes_available": bytes_available,
            "snapshot_bytes_reserved": snapshot_bytes,
            "budget_spent": ledger.totals.copy()}


@lru_cache(maxsize=30)
def _exact_oracle(graph_id, process, tau):
    from .exact import count_generator, exact_joint, joint_kl, overlap_scores, total_variation

    graph, rates = benchmark_graphs()[graph_id]
    residuals = {}
    states, pi, generator, joint = exact_joint(graph, rates, tau, process, diagnostics=residuals)
    try:
        lumped = count_generator(states, generator)
    except ArithmeticError:
        lumped = None
    weights = overlap_scores(states)
    mean = float((joint * weights).sum())
    return {
        "states": states, "pi": pi.tolist(), "joint": joint.tolist(),
        "analytical_mean_overlap": mean,
        "overlap_variance": float((joint * (weights - mean)**2).sum()),
        "joint_reversal_tv": total_variation(joint, joint.T),
        "full_dynamics": "reversible" if process == "refresh" else "irreversible",
        "closed_neighborhood_rates": neighborhood_rates(graph, rates),
        "count_generator": None if lumped is None else lumped.tolist(),
        "refresh_kl_nats": 0. if process == "refresh" else joint_kl(
            joint, exact_joint(graph, rates, tau, "refresh")[-1]
        ),
        "numerical_residuals": residuals,
    }


@lru_cache(maxsize=6)
def _load_observations(path, expected_digest):
    from .simulate import Observations

    if _digest(path.read_bytes()) != expected_digest:
        raise ValueError(f"fixed observation digest differs for {path}")
    with np.load(path, allow_pickle=False) as data:
        return Observations(data["starts"], data["ends"], len(data["channel_order"]), data["channel_order"],
                            data["ids"], data["start_times"], data["end_times"])


def _write_observations(folder, observations, alphabet, counts):
    path = folder / "observations.npz"
    pending = path.with_suffix(".npz.pending")
    with pending.open("xb") as file:
        np.savez_compressed(file, starts=observations.start_masks.astype(np.uint8),
                            ends=observations.end_masks.astype(np.uint8),
                            start_times=observations.start_times, end_times=observations.end_times,
                            ids=np.asarray(observations.ids, dtype=np.uint16),
                            channel_order=np.asarray(observations.channel_order, dtype=np.uint8),
                            alphabet=alphabet.astype(np.uint8), counts=counts.astype(np.uint16))
        file.flush()
        os.fsync(file.fileno())
    os.replace(pending, path)
    _sync_directory(folder)
    return _digest(path.read_bytes())


def _seed_lineage(seeds):
    return {"numpy_version": np.__version__, "generator": "numpy.random.Generator", "bit_generator": "PCG64",
            "purposes": {name: {"entropy": seed.entropy, "spawn_key": list(seed.spawn_key),
                                "pool_size": seed.pool_size} for name, seed in seeds.items()}}


def _worker_rss(parent):
    return psutil.Process().memory_info().rss + parent.memory_info().rss


def _measure(request, accounting, sample_rss):
    from .simulate import generate_pairs, generate_sequential_windows
    from .tests_of_reversal import encode_counts, score_dataset

    cell, namespace, repeat_id, lane, score_repeat, method = request["identity"]
    B, chunk_size, alpha = request["settings"]
    folder, source = request["folder"], request["source"]
    record = request["record"]
    seeds = {name: seed_for(namespace, cell, repeat_id, name, lane=lane,
                            score_repeat=score_repeat if name == "conditional" else 0)
             for name in PURPOSE_IDS}
    record["seed_lineage"] = _seed_lineage(seeds)
    costs = {}
    artifacts = {}
    start = perf_counter_ns()
    if source is None:
        generate = generate_sequential_windows if cell.design == "sequential" else generate_pairs
        accounting.update(generated_pairs=cell.pairs, transition_draws=cell.gaps)
        observations, sampler_oracle = generate(
            {"graph_id": cell.graph_id, "process": cell.process, "pairs": cell.pairs,
             "tau": cell.tau, "alpha": alpha},
            (seeds["stationarity"], seeds["transition"]),
        )
    else:
        observations = _load_observations(source["folder"] / "observations.npz", source["data_sha256"])
    costs["generation_or_load_ns"] = perf_counter_ns() - start
    sample_rss()

    start = perf_counter_ns()
    if source is None:
        exact = _exact_oracle(cell.graph_id, cell.process, cell.tau)
        sampler_oracle["exact"] = exact
        sampler_oracle["interpretation"] = {
            "graph_truth": exact["full_dynamics"],
            "observed_state_representation": "asymmetric" if cell.process == "dsp" else "reversible",
            "analysis_restriction": "see mathematical certificates in Stage 1",
            "finite_evidence": "per-method decision in measurements.jsonl",
            "budget_limitation": "see protocol-level power and information bounds",
        }
    costs["oracle_setup_ns"] = perf_counter_ns() - start
    start = perf_counter_ns()
    alphabet, counts = encode_counts(observations)
    upper = np.triu_indices(len(alphabet), 1)
    edges = (counts + counts.T)[upper]
    costs["encoding_ns"] = perf_counter_ns() - start
    cutoff = alpha - BRIDGE_EPSILON if cell.design == "sequential" else alpha
    sample_rss()
    start = perf_counter_ns()
    scored = score_dataset(observations, cutoff, B, seeds["conditional"], chunk_size=chunk_size,
                           accounting=accounting, methods=None if method is None else (method,))
    costs["detector_total_ns"] = perf_counter_ns() - start
    sample_rss()
    methods = {}
    for value in scored:
        if not (isfinite(value.statistic) and isfinite(value.p) and 0 <= value.p <= 1
                and (value.signed_mean is None or isfinite(value.signed_mean))):
            raise ArithmeticError(f"nonfinite or invalid result from {value.method}")
        methods[value.method] = asdict(value) | {"B": value.diagnostics["null_tables"]}
    record.update(methods=methods, cutoff=cutoff, n=observations.n, tau=cell.tau,
                  channel_order=list(observations.channel_order), observed_alphabet_size=len(alphabet),
                  within_window_transitions=int(counts.sum()), zero_count_edges=int((edges == 0).sum()),
                  one_count_edges=int((edges == 1).sum()), costs=costs)

    start = perf_counter_ns()
    if source is None:
        artifacts["observations.npz"] = _write_observations(folder, observations, alphabet, counts)
        accounting["bytes_written"] += (folder / "observations.npz").stat().st_size
        record["data_sha256"] = artifacts["observations.npz"]
        sampler_oracle.update(attempt_id=record["attempt_id"], dataset_id=record["dataset_id"],
                              data_sha256=record["data_sha256"], config_sha256=record["config_sha256"])
        data = _json_bytes(sampler_oracle)
        accounting["bytes_written"] += _publish(folder / "oracle.json", data)
        artifacts["oracle.json"] = _digest(data)
        record["oracle"] = {"attempt_id": record["attempt_id"], "sha256": artifacts["oracle.json"]}
        record.update({key: sampler_oracle[key] for key in ("gap", "horizon", "tv_allowance")
                       if key in sampler_oracle})
    else:
        record.update(data_sha256=source["data_sha256"], oracle=source["oracle"])
        record.update({key: source[key] for key in ("gap", "horizon", "tv_allowance") if key in source})
    costs["artifact_write_ns"] = perf_counter_ns() - start
    record.update(artifacts=artifacts, status="passed", failure_reason=None)
    return record



def _write_attempt(folder, record, start_ns):
    """Publish only after data, oracle, and measurement rows are durable."""
    if record.get("protocol_sha256") and record["status"] != "passed":
        from .tests_of_reversal import METHOD_VERSIONS

        record.setdefault("artifacts", {}).update({
            path.name: _file_hash(path) for path in folder.iterdir()
            if path.is_file() and path.name not in {"manifest.json", "failure.jsonl"}
        })
        record["methods"] = {
            name: {"method": name, "version": version, "status": record["status"],
                   "failure_reason": record["failure_reason"]}
            for name, version in METHOD_VERSIONS.items()
        }
    content = {key: value for key, value in record.items() if key != "methods"}
    methods = record.get("methods") if record["status"] == "passed" or record.get("protocol_sha256") else None
    rows = ([_json_bytes(content | {"method_result": row}) for row in methods.values()]
            if methods else [_json_bytes(content)])
    name = "measurements.jsonl" if record["status"] == "passed" else "failure.jsonl"
    payload = b"".join(rows)
    _publish(folder / name, payload)
    record.setdefault("artifacts", {})[name] = _digest(payload)
    record["end_to_end_before_manifest_ns"] = perf_counter_ns() - start_ns
    _publish(folder / "manifest.json", _json_bytes(record))

def _worker(connection):
    from importlib.metadata import version
    import resource

    from threadpoolctl import threadpool_info, threadpool_limits

    imported = perf_counter_ns()
    from .external import official_score
    from .tests_of_reversal import METHOD_VERSIONS

    official_score([np.array([0, 1])])
    with threadpool_limits(limits=1):
        parent = psutil.Process(os.getppid())
        connection.send({"methods": METHOD_VERSIONS, "in_process_import_ns": perf_counter_ns() - imported,
                         "threads": threadpool_info(), "python": platform.python_version(),
                         "architecture": platform.machine(), "numpy": np.__version__,
                         "scipy": version("scipy"), "official": version("irreversibility"),
                         "numba_loaded": "numba" in sys.modules})
        while (request := connection.recv()) is not None:
            started = perf_counter_ns()
            accounting = dict.fromkeys(COUNTERS[:-1], 0)
            tree_peak = 0

            def sample_rss():
                nonlocal tree_peak
                tree_peak = max(tree_peak, _worker_rss(parent))
                if tree_peak >= request["rss_limit"]:
                    raise MemoryError("aggregate project RSS limit reached")

            record = request["record"]
            try:
                sample_rss()
                record = _measure(request, accounting, sample_rss)
            except Exception as exc:
                record.update(status="resource_limit" if isinstance(exc, MemoryError) else "failed",
                              failure_reason=f"{type(exc).__name__}: {exc}")
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            record.update(worker_lifetime_peak_rss_bytes=peak if sys.platform == "darwin" else peak * 1024,
                          worker_processing_ns=perf_counter_ns() - started,
                          peak_tree_rss_bytes=tree_peak, rss_warning=tree_peak >= .8 * request["rss_limit"])
            if record.get("protocol_sha256"):
                record["worker_accounting"] = accounting.copy()
            _write_attempt(request["folder"], record, request["start_ns"])
            # Keep the ACK smaller than the pipe buffer. The authoritative
            # record is already durable on disk when the controller sees it.
            connection.send((accounting, tree_peak))


def _directory_bytes(path):
    total = 0
    for folder, _, names in os.walk(path):
        for name in names:
            file = Path(folder) / name
            try:
                total += file.lstat().st_size
            except FileNotFoundError:
                continue
    return total


class DatasetRunner:
    """Hold one warmed CPU worker and supervise dataset work from a serial parent."""

    def __init__(self, output_dir, *, stage, config_path=Path("config.json"), limits=None,
                 ledger_path=None, chunk_size=None, clock=perf_counter):
        self.output_dir = Path(output_dir).resolve()
        self.stage = str(stage)
        self.config_path = Path(config_path).resolve()
        config_bytes = self.config_path.read_bytes()
        self.config_hash = _digest(config_bytes)
        self.config = json.loads(config_bytes)
        self.chunk_size = self.config["randomization_chunk"] if chunk_size is None else chunk_size
        if not 1 <= self.chunk_size <= min(self.config["randomization_chunk"], 128):
            raise ValueError("chunk size exceeds the configured or absolute cap")
        manifest = self.config_path.parent / "inputs/manifest.json"
        if not manifest.is_file():
            raise FileNotFoundError(f"source input manifest absent at {manifest}")
        self.input_manifest_hash = _digest(manifest.read_bytes())
        self.limits = limits or Limits.for_config(self.config)
        self.ledger = BudgetLedger(ledger_path or self.output_dir / "budget_ledger.jsonl", limits=self.limits)
        self.clock = clock
        self.startup = None
        self._process = None
        self._connection = None

    def __enter__(self):
        self.ledger.__enter__()
        try:
            self.raw_dir = self.output_dir / "raw"
            self.raw_dir.mkdir(parents=True, exist_ok=True)
            self._raw_bytes = _directory_bytes(self.raw_dir)
            self._project_bytes = _directory_bytes(self.config_path.parent)
            self._initial_ledger_bytes = self.ledger.path.stat().st_size if self.ledger.path.exists() else 0
        except BaseException:
            self.ledger.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        try:
            self._close_worker(terminate=exc[0] is not None)
        finally:
            self.ledger.__exit__(*exc)

    def bytes_available(self):
        return min(self.limits.max_raw_bytes - self._raw_bytes - self.ledger.pending_bytes,
                   self.project_bytes_available())

    def project_bytes_available(self):
        ledger_growth = ((self.ledger.path.stat().st_size if self.ledger.path.exists() else 0)
                         - self._initial_ledger_bytes)
        return min(self.limits.max_project_bytes - self._project_bytes - ledger_growth,
                   shutil.disk_usage(self.output_dir).free - self.limits.min_free_bytes) - self.ledger.pending_bytes

    def _memory(self):
        result = psutil.Process().memory_info().rss
        if self._process is not None:
            try:
                result += psutil.Process(self._process.pid).memory_info().rss
            except psutil.NoSuchProcess:
                pass
        return result

    def _wait(self, deadline):
        self._observed_peak = 0
        while True:
            self._observed_peak = max(self._observed_peak, self._memory())
            if self._observed_peak >= self.limits.max_tree_rss_bytes:
                raise MemoryError("aggregate project RSS limit reached")
            remaining = deadline - self.clock()
            if remaining <= 0:
                raise TimeoutError("worker reached the elapsed-time limit")
            if self._connection.poll(min(.01, remaining)):
                return self._connection.recv(), self._observed_peak
            if self._process.poll() is not None:
                raise RuntimeError(f"experiment worker exited with code {self._process.returncode}")

    def _start_worker(self):
        attempt = "worker-startup-" + uuid4().hex
        allowance = 10
        # The official smoke score is a separate tiny fixture, including on an
        # otherwise interrupted startup whose progress cannot be recovered.
        self.ledger.reserve(attempt, self.stage, {"elapsed_seconds": allowance, "scored_datasets": 1},
                            job_id="worker_startup")
        started = self.clock()
        try:
            self._connection, other_end = Pipe()
            try:
                # Direct launch avoids multiprocessing's resource-tracker side
                # process, so the two observed PIDs are the entire project tree.
                fd = other_end.fileno()
                self._process = subprocess.Popen(
                    [sys.executable, "-c",
                     "import sys; from multiprocessing.connection import Connection; "
                     "from time_arrow_challenge.experiment import _worker; "
                     "_worker(Connection(int(sys.argv[1])))",
                     str(fd)], pass_fds=(fd, self.ledger._lock.fileno()),
                )
            finally:
                other_end.close()
            startup, peak = self._wait(started + allowance)
            if startup["official"] != "1.4.0" or startup["numba_loaded"]:
                raise RuntimeError("expected the pinned official baseline on its non-Numba path")
            elapsed = self.clock() - started
            self.startup = startup | {"elapsed_seconds": elapsed, "peak_tree_rss_bytes": peak,
                                      "ledger_attempt_id": attempt, "platform_process_count": 2,
                                      "worker_launch": "direct_subprocess"}
        except BaseException as exc:
            self._close_worker(terminate=True)
            self.ledger.finish(attempt, "failed", {"elapsed_seconds": self.clock() - started}, error=str(exc))
            raise
        self.ledger.finish(attempt, "passed", {"elapsed_seconds": elapsed}, startup=self.startup)

    def _close_worker(self, *, terminate):
        if self._process is not None:
            if self._process.poll() is None and not terminate:
                try:
                    self._connection.send(None)
                    self._process.wait(.2)
                except (EOFError, OSError, subprocess.TimeoutExpired):
                    pass
            if self._process.poll() is None:
                self._process.kill()
                self._process.wait()
        if self._connection is not None:
            self._connection.close()
        self._process = self._connection = None

    def run_dataset(self, cell, repeat_id, namespace, *, lane="benchmark",
                    score_repeat=0, source=None, method=None, protocol_sha256=None, attempt_ordinal=0) -> dict:
        if repeat_id not in cell.repeat_ids:
            raise ValueError(f"repeat {repeat_id} is outside cell {cell.key}")
        if (source is None) != (score_repeat == 0):
            raise ValueError("scoring on fixed data uses a positive score_repeat and a source manifest")
        dataset_id = _dataset_id(namespace, cell, repeat_id, lane)
        B, alpha = self.config["randomization_replicates"], self.config["alpha"]
        if not 1 <= cell.pairs <= 2048:
            raise ValueError("benchmark observations must contain 1–2048 pairs")
        attempt_id = _attempt_id(dataset_id, self.config_hash, self.chunk_size, score_repeat, method,
                                 protocol_sha256, attempt_ordinal)
        if self.ledger.has_attempt(attempt_id):
            raise ValueError(f"duplicate ledger attempt {attempt_id}")
        if source is not None:
            if source["dataset_id"] != dataset_id or source["status"] != "passed":
                raise ValueError("source observations must match the fixed dataset identity")
            source = {key: source[key] for key in ("data_sha256", "oracle", "gap", "horizon", "tv_allowance",
                                                    "artifact_dir") if key in source}
            source["folder"] = self.output_dir / source["artifact_dir"]
        bytes_reserved = _storage_reservation(0 if source else cell.pairs)
        if bytes_reserved > self.bytes_available():
            raise RuntimeError("project/raw storage or minimum free disk limit reached")
        if self._memory() >= self.limits.max_tree_rss_bytes:
            raise MemoryError("aggregate project RSS limit reached")
        planned = {"elapsed_seconds": self.limits.dataset_timeout_seconds, "scored_datasets": 1,
                   "generated_pairs": cell.pairs if source is None else 0,
                   "transition_draws": cell.gaps if source is None else 0,
                   "null_tables": B, "bytes_written": bytes_reserved}
        self.ledger._check_budget(self.stage, planned, namespace)
        if self._process is None:
            self._start_worker()
        started = self.clock()
        start_ns = perf_counter_ns()
        artifact_dir = f"raw/{attempt_id}"
        folder = self.output_dir / artifact_dir
        record = {"attempt_id": attempt_id, "dataset_id": dataset_id, "namespace": namespace,
                  "repeat_id": repeat_id, "lane": lane, "score_repeat": score_repeat, "cell": asdict(cell),
                  "config_sha256": self.config_hash, "input_manifest_sha256": self.input_manifest_hash,
                  "requested_B": B, "chunk_size": self.chunk_size, "artifact_dir": artifact_dir,
                  "worker_startup_attempt": self.startup["ledger_attempt_id"]}
        if protocol_sha256 is not None:
            record.update(protocol_sha256=protocol_sha256, attempt_ordinal=attempt_ordinal,
                          cutoff=alpha - BRIDGE_EPSILON if cell.design == "sequential" else alpha)
        # Keep lineage even if the worker dies while entering generation or scoring.
        record["seed_lineage"] = _seed_lineage({
            name: seed_for(namespace, cell, repeat_id, name, lane=lane,
                           score_repeat=score_repeat if name == "conditional" else 0)
            for name in PURPOSE_IDS
        })
        self.ledger.reserve(attempt_id, self.stage, planned, namespace=namespace, job_id="dataset",
                            dataset_id=dataset_id, lane=lane, cell=list(cell.key), repeat_id=repeat_id,
                            score_repeat=score_repeat, method=method,
                            **({"attempt_record": record, "protocol_sha256": protocol_sha256}
                               if protocol_sha256 is not None else {}))
        peak = self._observed_peak = self._memory()
        actuals = {}
        deadline = started + self.limits.dataset_timeout_seconds
        try:
            folder.mkdir()
            _sync_directory(folder.parent)
            self._connection.send({"identity": (cell, namespace, repeat_id, lane, score_repeat, method),
                                   "settings": (B, self.chunk_size, alpha),
                                   "folder": folder, "source": source, "record": record,
                                   "start_ns": start_ns, "rss_limit": self.limits.max_tree_rss_bytes})
            (actuals, worker_peak), controller_peak = self._wait(deadline)
            peak = max(peak, worker_peak, controller_peak)
            if self.clock() >= deadline:
                raise TimeoutError("worker reached the elapsed-time limit")
            record = json.loads((folder / "manifest.json").read_bytes())
        except BaseException as exc:
            self._close_worker(terminate=True)
            peak = max(peak, self._observed_peak)
            status = ("timed_out" if isinstance(exc, TimeoutError) else
                      "resource_limit" if isinstance(exc, MemoryError) else
                      "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed")
            record = record | {"status": status, "failure_reason": f"{type(exc).__name__}: {exc}",
                               "peak_tree_rss_bytes": peak,
                               "rss_warning": peak >= .8 * self.limits.max_tree_rss_bytes}
            try:
                # A kill can interrupt an atomic write or race with a publication.
                # Preserve the worker's files and publish the authority on the outcome.
                for path in folder.glob("*.pending"):
                    path.replace(path.with_suffix(".incomplete"))
                published = folder / "manifest.json"
                if published.exists():
                    preserved = folder / "worker_manifest.json"
                    published.replace(preserved)
                    record.setdefault("artifacts", {})[preserved.name] = _digest(preserved.read_bytes())
                _write_attempt(folder, record, start_ns)
            except OSError as write_error:
                record["failure_reason"] += f"; failure record: {write_error}"
            if not isinstance(exc, (Exception, KeyboardInterrupt)):
                raise
        finally:
            written = _directory_bytes(folder)
            self._raw_bytes += written
            self._project_bytes += written
            manifest = folder / "manifest.json"
            proof = ({"manifest_sha256": _digest(manifest.read_bytes())}
                     if protocol_sha256 is not None and manifest.exists() else {})
            self.ledger.finish(attempt_id, record["status"],
                               actuals | {"bytes_written": written, "elapsed_seconds": self.clock() - started},
                               error=record["failure_reason"], peak_tree_rss_bytes=peak,
                               artifact_dir=artifact_dir, **proof)
        if record["status"] == "interrupted":
            raise KeyboardInterrupt
        return record


def run_dataset(cell, repeat_id, namespace, output_dir, **kwargs) -> dict:
    """Run one dataset with a durable record. Use DatasetRunner for a warmed series."""
    stage = kwargs.pop("stage", {"development": "3", "confirmation": "4", "repair": "repair"}[namespace])
    with DatasetRunner(output_dir, stage=stage, **kwargs) as runner:
        return runner.run_dataset(cell, repeat_id, namespace)


def calibration_cells():
    return [
        _c4("dsp", "reference", 128, 3),
        _c4("dsp", "late", 2048, 3),
        Cell("c5_unit", "dsp", "independent", "normalized", 128, 3),
        Cell("c5_unit", "dsp", "independent", "normalized", 2048, 3),
        _c4("dsp", "reference", 2048, 3, "sequential"),
        _c4("refresh", "reference", 2048, 3, "sequential"),
    ]


def pilot_cells():
    configurations = (("c4_unit", "reference", 128), ("c4_unit", "reference", 512),
                      ("c4_unit", "late", 2048), ("k23_balanced", "normalized", 2048),
                      ("p3_unit", "normalized", 2048))
    return [Cell(graph, process, "independent", lag, pairs, 4)
            for graph, lag, pairs in configurations for process in PROCESS_IDS]


def _gate(path, config_hash):
    content = path.read_bytes()
    gate = json.loads(content)
    if gate["config_sha256"] != config_hash:
        raise ValueError(f"stage evidence configuration hash differs: {path}")
    for item in gate.get("evidence", {}).values():
        if _digest((path.parent / item["path"]).read_bytes()) != item["sha256"]:
            raise ValueError(f"stage evidence hash differs: {item['path']}")
    return gate, _digest(content)


def _stage_summary(runner, previous_seconds, started, evidence, decision_file):
    from .cli import write_json

    # Only charge the residual parent wall time here. Worker startup and each
    # supervised attempt have already charged their inclusive elapsed time.
    spent = runner.ledger.stage_seconds.get(runner.stage, 0) - previous_seconds
    overhead = max(0., perf_counter() - started - spent)
    decision_id = _digest(_json_bytes((str(decision_file), runner.config_hash,
                                      evidence.get("attempt_ids"), evidence["decision"])))
    runner.ledger.reserve(decision_id, runner.stage, {"elapsed_seconds": overhead, "bytes_written": 2 * MIB},
                          job_id=f"stage_{runner.stage}_decision", decision=evidence["decision"])
    evidence["decision_attempt_id"] = decision_id
    evidence["budget_spent_before_decision"] = runner.ledger.totals | {
        "bytes_written": runner.ledger.totals["bytes_written"] - 2 * MIB,
    }
    evidence["stage_elapsed_before_decision_seconds"] = runner.ledger.stage_seconds.get(runner.stage, 0)
    evidence["namespace_scores"] = runner.ledger.namespace_scores.copy()
    written = 0
    writing = perf_counter()
    try:
        written = write_json(decision_file, evidence)
    except BaseException as exc:
        runner.ledger.finish(decision_id, "failed", {"elapsed_seconds": overhead + perf_counter() - writing},
                             error=f"{type(exc).__name__}: {exc}")
        raise
    runner.ledger.finish(decision_id, "passed", {"elapsed_seconds": overhead + perf_counter() - writing,
                                                 "bytes_written": written},
                         evidence_sha256=_digest(decision_file.read_bytes()))
    return evidence


def _attempt_cost(runner, result):
    return runner.ledger.entry(result["attempt_id"])["elapsed_seconds"]


def _evaluation(runner, record):
    methods = record.get("methods", {})
    return {key: record[key] for key in ("cell", "repeat_id", "score_repeat", "attempt_id",
                                         "dataset_id", "artifact_dir", "status", "failure_reason",
                                         "peak_tree_rss_bytes", "end_to_end_before_manifest_ns",
                                         "data_sha256", "observed_alphabet_size", "costs", "oracle")
            if key in record} | {
        "elapsed_seconds": _attempt_cost(runner, record),
        "null_tables": runner.ledger.entry(record["attempt_id"])["null_tables"],
        "methods": {name: {key: method[key] for key in
                           ("statistic", "signed_mean", "p", "cutoff", "rejected", "B", "costs", "diagnostics")}
                    for name, method in methods.items()},
    }


def _stage_inputs(config_path):
    config_path = Path(config_path).resolve()
    results = config_path.parent / "results"
    return config_path, results, results / "correctness"


def _forecasts(runner, maxima, fixed_seconds):
    return {protocol: forecast(protocol, maxima, runner.ledger, fixed_seconds=fixed_seconds,
                               bytes_available=runner.bytes_available(), B=runner.config["randomization_replicates"])
            for protocol in ("full", "reduced")}


def _largest_allocation(chunk_size, observed_alphabet):
    # A conservative upper bound on the simultaneously live JSD work arrays
    # plus conditional count tables for one chunk of the largest alphabet.
    return 32 * 8 * chunk_size * observed_alphabet**2


def calibrate(config_path):
    started = perf_counter()
    config_path, results, correctness = _stage_inputs(config_path)
    with DatasetRunner(results, stage="2", config_path=config_path) as runner:
        previous_seconds = runner.ledger.stage_seconds.get("2", 0.)
        gate, gate_hash = _gate(correctness / "manifest.json", runner.config_hash)
        if gate["decision"] != "continue" or gate["outcome"] != "passed":
            raise RuntimeError("Stage 1 has not passed")
        existing_path = correctness / "calibration.json"
        if existing_path.exists():
            existing, _ = _gate(existing_path, runner.config_hash)
            if existing["stage_1_sha256"] != gate_hash:
                raise RuntimeError("calibration was measured with different Stage 1 evidence")
            return existing
        if runner.config["randomization_replicates"] != 999:
            raise ValueError("calibration requires B=999")

        end_to_end, warm, isolated = [], [], []
        maxima = {}
        failure = None
        chunks = [runner.chunk_size]
        for cell in calibration_cells():
            for repeat in cell.repeat_ids:
                outcome = runner.run_dataset(cell, repeat, "development", lane="calibration")
                row = _evaluation(runner, outcome)
                end_to_end.append(row)
                if outcome["status"] != "passed":
                    failure = outcome["failure_reason"]
                    break
                maxima[cell.cost_class] = max(maxima.get(cell.cost_class, 0), row["elapsed_seconds"])
            if failure:
                break
            source = outcome
            for index in range(3):
                for offset, method in enumerate((None, *runner.startup["methods"])):
                    replay = 1 + 6 * index + offset
                    outcome = runner.run_dataset(cell, source["repeat_id"], "development", lane="calibration",
                                                 score_repeat=replay, source=source, method=method)
                    (warm if method is None else isolated).append(_evaluation(runner, outcome))
                    if outcome["status"] != "passed":
                        failure = outcome["failure_reason"]
                        break
                if failure:
                    break
            if failure:
                break
        samples = end_to_end + warm + isolated
        peak = max((item["peak_tree_rss_bytes"] for item in samples), default=0)
        alphabet = max((item.get("observed_alphabet_size", 0) for item in samples), default=0)
        largest = _largest_allocation(runner.chunk_size, alphabet)
        if not failure and peak + largest >= .8 * runner.limits.max_tree_rss_bytes:
            # Resize before choosing a cheaper protocol. A second full path
            # covers each representative at the new chunk size.
            while runner.chunk_size > 1 and peak + largest >= .8 * runner.limits.max_tree_rss_bytes:
                runner.chunk_size //= 2
                largest = _largest_allocation(runner.chunk_size, alphabet)
            if runner.chunk_size != chunks[0]:
                chunks.append(runner.chunk_size)
                maxima = {}
                for cell in calibration_cells():
                    outcome = runner.run_dataset(cell, 0, "development", lane="calibration")
                    row = _evaluation(runner, outcome)
                    end_to_end.append(row)
                    if outcome["status"] != "passed":
                        failure = outcome["failure_reason"]
                        break
                    maxima[cell.cost_class] = max(maxima.get(cell.cost_class, 0), row["elapsed_seconds"])
                samples = end_to_end + warm + isolated
                peak = max(item["peak_tree_rss_bytes"] for item in end_to_end[-len(calibration_cells()):])
            if not failure and peak + largest >= runner.limits.max_tree_rss_bytes:
                failure = "resized batches do not fit remaining RSS headroom"

        selected = None
        forecasts = {}
        if not failure:
            # Account for the next cold worker, a full pass over the current
            # project and its first per-cell oracle preparations.
            base = runner.startup["elapsed_seconds"]
            oracle_warmup = 30 * max(row["costs"]["oracle_setup_ns"] for row in end_to_end) / 1e9
            fixed_seconds = base + oracle_warmup
            forecasts = _forecasts(runner, maxima, fixed_seconds)
            selected = next((name for name, estimate in forecasts.items() if estimate["fits"]), None)
        decision = {None: "stop", "full": "continue", "reduced": "reduced_protocol"}[selected]
        evidence = {
            "stage": "2", "decision": decision, "selected_protocol": selected, "failure_reason": failure,
            "stage_1_sha256": gate_hash, "config_sha256": runner.config_hash,
            "input_manifest_sha256": runner.input_manifest_hash,
            "startup": runner.startup, "peak_sampled_tree_rss_bytes": peak,
            "rss_ceiling_bytes": runner.limits.max_tree_rss_bytes,
            "largest_observed_alphabet": alphabet, "chunk_allocation_bound_bytes": largest,
            "chunk_sizes_tested": chunks, "chunk_size": runner.chunk_size,
            "requested_B": runner.config["randomization_replicates"], "forecasts": forecasts,
            "representative_maxima_seconds": maxima,
            "end_to_end": end_to_end, "warm_shared": warm, "warm_isolated": isolated,
            "attempt_ids": [row["attempt_id"] for row in samples],
        }
        return _stage_summary(runner, previous_seconds, started, evidence, existing_path)


def _pilot_summary(cell, rows, oracle):
    overlap = [row["methods"]["overlap"]["signed_mean"] for row in rows]
    expectation = oracle["analytical_mean_overlap"]
    standard_error = sqrt(oracle["overlap_variance"] / (cell.pairs * len(rows)))
    mean = sum(overlap) / len(rows)
    tolerance = 7 * standard_error + 7 / (cell.pairs * len(rows))
    return {
        "cell": asdict(cell), "datasets": len(rows),
        "methods": {name: {"rejections": sum(row["methods"][name]["rejected"] for row in rows),
                           "p_values": [row["methods"][name]["p"] for row in rows]}
                    for name in rows[0]["methods"]},
        "overlap_sign_counts": {"negative": sum(x < 0 for x in overlap),
                                "positive": sum(x > 0 for x in overlap), "zero": sum(x == 0 for x in overlap)},
        "mean_overlap": mean, "analytical_mean_overlap": expectation,
        "oracle_standard_error": standard_error, "gross_mean_discrepancy": abs(mean - expectation) > tolerance,
        "max_elapsed_seconds": max(row["elapsed_seconds"] for row in rows),
    }


def pilot(config_path, namespace="development"):
    started = perf_counter()
    if namespace != "development":
        raise ValueError("pilot uses development seeds")
    config_path, results, correctness = _stage_inputs(config_path)
    config_hash = _digest(config_path.read_bytes())
    calibration, calibration_hash = _gate(correctness / "calibration.json", config_hash)
    if not calibration["selected_protocol"]:
        raise RuntimeError("no protocol passed calibration")
    with DatasetRunner(results, stage="3", config_path=config_path, chunk_size=calibration["chunk_size"]) as runner:
        previous_seconds = runner.ledger.stage_seconds.get("3", 0.)
        existing_path = correctness / "pilot.json"
        if existing_path.exists():
            existing, _ = _gate(existing_path, config_hash)
            if existing["calibration_sha256"] != calibration_hash:
                raise RuntimeError("pilot was measured with different calibration evidence")
            return existing

        maxima = calibration["representative_maxima_seconds"].copy()
        attempts, summaries = [], []
        failure = None
        for cell in pilot_cells():
            rows = []
            for repeat in cell.repeat_ids:
                outcome = runner.run_dataset(cell, repeat, namespace, lane="pilot")
                row = _evaluation(runner, outcome)
                rows.append(row)
                if outcome["status"] != "passed":
                    failure = outcome["failure_reason"]
                    break
                maxima[cell.cost_class] = max(maxima[cell.cost_class], row["elapsed_seconds"])
            attempts.extend(rows)
            if failure:
                break
            oracle = json.loads((results / rows[0]["artifact_dir"] / "oracle.json").read_bytes())["exact"]
            summaries.append(_pilot_summary(cell, rows, oracle))

        alarms = [item["cell"] for item in summaries if item["gross_mean_discrepancy"]]
        forecasts = _forecasts(runner, maxima, calibration["forecasts"]["full"]["fixed_seconds"])
        chosen = calibration["selected_protocol"]
        fits = forecasts[chosen]["fits"]
        decision = "blocked" if failure or alarms else "continue" if fits else "stop"
        evidence = {
            "stage": "3", "decision": decision, "config_sha256": config_hash,
            "calibration_sha256": calibration_hash, "namespace": namespace,
            "selected_protocol": chosen if decision == "continue" else None,
            "failure_reason": failure, "startup": runner.startup, "forecasts": forecasts,
            "gross_mean_alarms": alarms, "cell_summaries": summaries,
            "attempt_ids": [item["attempt_id"] for item in attempts], "attempts": attempts,
        }
        return _stage_summary(runner, previous_seconds, started, evidence, existing_path)


_SCIENTIFIC_FILES = tuple(
    f"src/time_arrow_challenge/{module}.py"
    for module in ("__init__", "budget", "cli", "exact", "experiment", "external",
                   "inference_validation", "models", "sampler_validation", "simulate",
                   "tests_of_reversal", "verification")
)
_CHECKPOINT_DATASETS = 50
_VERSION_DIRECTORY = "protocol_versions"
_SNAPSHOT_BYTES_PER_DATASET = 32 * 1024


def null_alarm_family(protocol):
    """Enumerate the locked cell/method family of mathematically null decisions."""
    from .tests_of_reversal import METHOD_VERSIONS

    balanced = {"c4_unit", "c5_unit", "k23_balanced"}
    reversible_counts = {"c4_unit", "c5_unit", "c4_unbalanced"}
    family = []
    for cell in enumerate_cells(protocol):
        if cell.process == "refresh":
            methods = METHOD_VERSIONS
        else:
            methods = [method for method, graphs in (("two_bit", balanced), ("count_bowker", reversible_counts))
                       if cell.graph_id in graphs]
        family.extend({"cell": list(cell.key), "method": method, "planned": cell.repeats}
                      for method in methods)
    return family


def _source_commit(root, files):
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        paths = sorted(files)
        subprocess.run(["git", "ls-files", "--error-unmatch", "--", *paths],
                       cwd=root, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        subprocess.run(["git", "diff", "--quiet", commit, "--", *paths], cwd=root, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError("commit the frozen sources and evidence before freezing") from exc
    return commit


def _require_committed_manifest(root, path, archive, source_commit):
    for file in (path, archive):
        try:
            relative = file.resolve().relative_to(root).as_posix()
            committed = subprocess.check_output(["git", "show", f"HEAD:{relative}"],
                                                cwd=root, stderr=subprocess.PIPE)
            if committed != file.read_bytes():
                raise ValueError(f"committed protocol bytes differ for {file}")
            subprocess.run(["git", "merge-base", "--is-ancestor", source_commit, "HEAD"],
                           cwd=root, check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise ValueError("commit the frozen manifest and its archive before confirmation") from exc


def _file_hash(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def _runtime_environment(lock_path):
    from importlib.metadata import distribution, version
    from scipy import __config__ as scipy_config
    from .cli import _THREAD_ENV

    pins = dict(line.split("==") for line in lock_path.read_text().splitlines() if line)
    versions = {name: version(name) for name in pins}
    if versions != pins:
        raise ValueError("runtime versions differ from requirements.lock.txt")
    baseline = distribution("irreversibility")
    module = Path(baseline.locate_file("irreversibility/DiscreteMetrics/DetBalance.py"))
    return {
        "system": platform.system(), "platform_release": platform.release(),
        "architecture": platform.machine(), "python": platform.python_version(),
        "versions": versions, "official_module_sha256": _file_hash(module),
        "numpy_blas": np.show_config(mode="dicts")["Build Dependencies"],
        "scipy_blas": scipy_config.show(mode="dicts")["Build Dependencies"],
        "thread_environment": {key: os.environ.get(key, "1") for key in _THREAD_ENV},
        "worker_thread_limit": 1, "precision": "CPU float64",
    }


def _verified_gates(directory, runner, environment):
    paths = {name: directory / file for name, file in (
        ("correctness", "manifest.json"), ("calibration", "calibration.json"),
        ("pilot", "pilot.json"), ("effective_calibration", "calibration_worker_recheck.json"),
    )}
    gates, hashes, commits = {}, {}, {}
    for name, path in paths.items():
        gates[name], hashes[name] = _gate(path, runner.config_hash)

    correctness = gates["correctness"]
    evidence = correctness.get("evidence", {})
    inference = evidence.get("inference", {})
    if inference.get("outcome") != "passed":
        raise ValueError("required official-equivalence gate did not pass")
    official = json.loads((directory / inference["path"]).read_bytes())
    checks = official.get("checks", {})
    if (official.get("outcome") != "passed"
            or any(checks.get(name) != "passed" for name in (
                "observed_adapter_fixtures", "conditional_adapter_fixtures",
            ))
            or len(official.get("observed_fixtures", ())) < 20
            or len(official.get("conditional_fixtures", ())) < 20
            or official["provenance"]["dependencies"]["official_module_sha256"]
            != environment["official_module_sha256"]):
        raise ValueError("required official-equivalence gate did not pass for the active package")
    if correctness.get("stage") != "1" or correctness.get("outcome") != "passed" or any(
        evidence.get(name, {}).get("outcome") != "passed"
        for name in ("exact_oracles", "sampler", "original_archive_subset")
    ):
        raise ValueError("required Stage 1 gates did not pass")
    for name, expected in official["provenance"]["code"].items():
        if _file_hash(Path(__file__).with_name(name)) != expected:
            raise ValueError(f"official-equivalence scientific source hash differs for {name}")

    calibration, pilot, effective = (gates[name] for name in ("calibration", "pilot", "effective_calibration"))
    if (calibration.get("stage") != "2" or pilot.get("stage") != "3" or effective.get("stage") != "2"
            or calibration.get("decision") not in {"continue", "reduced_protocol"}
            or pilot.get("decision") not in {"continue", "reduced_protocol"}
            or effective.get("decision") != "bounded_repair"
            or calibration.get("stage_1_sha256") != hashes["correctness"]
            or calibration.get("input_manifest_sha256") != runner.input_manifest_hash
            or pilot.get("calibration_sha256") != hashes["calibration"]
            or effective.get("calibration_sha256") != hashes["calibration"]
            or effective.get("pilot_sha256") != hashes["pilot"]):
        raise ValueError("required calibration and pilot gate chain did not pass")
    verified = [row for row in runner.ledger.entries() if row.get("job_id") == "stage_1_decision"
                and row["outcome"] == "passed" and row.get("evidence_sha256")
                == {name: item["sha256"] for name, item in evidence.items()}]
    if not verified:
        raise ValueError("missing successful Stage 1 ledger decision")
    commits["correctness"] = verified[-1]["attempt_id"]
    for name in ("calibration", "pilot", "effective_calibration"):
        gate = gates[name]
        attempt = gate.get("decision_attempt_id")
        if not runner.ledger.has_attempt(attempt):
            raise ValueError(f"missing ledger decision for {name}")
        decision = runner.ledger.entry(attempt)
        if decision.get("outcome") != "passed" or decision.get("evidence_sha256") != hashes[name]:
            raise ValueError(f"mismatched ledger decision for {name}")
        commits[name] = attempt
    return paths, hashes, commits, evidence, effective


def _manifest_cell(cell, config):
    from .simulate import sequential_gap

    graph, rates = benchmark_graphs()[cell.graph_id]
    cutoff = config["alpha"]
    gap = horizon = allowance = None
    if cell.design == "sequential":
        allowance = BRIDGE_EPSILON
        cutoff -= allowance
        gap = sequential_gap(graph, rates, cell.pairs, allowance)
        horizon = cell.gaps * (cell.tau + gap) + cell.tau
    return asdict(cell) | {"key": list(cell.key), "lag": cell.tau, "cutoff": cutoff,
                           "gap": gap, "gap_transitions": cell.gaps, "horizon": horizon,
                           "bridge_tv_allowance": allowance, "channel_order": list(range(graph.n)),
                           "repeat_id_range": {"first": 0, "last": cell.repeats - 1}}


def _publish_immutable(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"immutable evidence differs for {path}")
        return 0
    return _snapshot(path, content)


def _snapshot(path, content):
    # A previous interruption may leave an unpublished temporary checkpoint.
    path.with_suffix(path.suffix + ".pending").unlink(missing_ok=True)
    return _publish(path, content)


def freeze_protocol(config, selected, gates=None):
    """Bind the chosen matrix to committed source, evidence, environment and budget."""
    from statistics import median

    from .exact import ATOL, NEGATIVE_MASS_LIMIT, RTOL
    from .external import ADAPTER_RTOL
    from .tests_of_reversal import METHOD_VERSIONS, TIE_FACTOR

    config, results, default_gates = _stage_inputs(config)
    root = config.parent
    directory = Path(gates).resolve() if gates is not None else default_gates
    target = root / "protocol_frozen.json"
    started = perf_counter()
    with DatasetRunner(results, stage="4", config_path=config) as runner:
        versions = results / _VERSION_DIRECTORY
        prior_versions = sorted(versions.glob("*.json"))
        if target.exists() or prior_versions:
            if len(prior_versions) != 1:
                raise ValueError("frozen protocol archive is missing or ambiguous")
            current = load_frozen_protocol(prior_versions[0], config)
            if (prior_versions[0].stem != current["protocol_sha256"]
                    or current["payload"]["selected_protocol"] != selected):
                raise ValueError("a different protocol is already frozen")
            written = _publish_immutable(target, _json_bytes(current))
            _charge_controller(runner, started, runner.ledger.stage_seconds.get("4", 0.),
                               current["protocol_sha256"], "freeze_protocol_verify", written)
            return current

        paths, hashes, decisions, evidence, effective = _verified_gates(
            directory, runner, environment := _runtime_environment(root / "requirements.lock.txt"),
        )
        if (selected not in ("full", "reduced") or effective["selected_protocol"] != selected
                or not effective["forecasts"][selected]["fits"]):
            raise ValueError("selection must match the effective calibration decision")
        B, chunk_size = effective["requested_B"], effective["chunk_size"]
        if B != 999 or B != runner.config["randomization_replicates"] or chunk_size > runner.chunk_size:
            raise ValueError("effective calibration B or chunk differs from the configuration")

        estimate = effective["forecasts"][selected]
        maxima = effective["representative_maxima_seconds"]
        cells = enumerate_cells(selected)
        planned = sum(cell.repeats for cell in cells)
        latest_forecast = forecast(selected, maxima, runner.ledger, fixed_seconds=estimate["fixed_seconds"],
                                   bytes_available=runner.bytes_available(), B=B, startup_scores=1,
                                   snapshot_bytes=planned * _SNAPSHOT_BYTES_PER_DATASET,
                                   project_bytes_available=runner.project_bytes_available())
        if not latest_forecast["fits"]:
            raise ValueError(f"selected protocol no longer fits: {latest_forecast['blocks']}")

        inputs_manifest = root / "inputs/manifest.json"
        files = set(_SCIENTIFIC_FILES) | {
            config.relative_to(root).as_posix(), "pyproject.toml", "requirements.in", "requirements.lock.txt",
            "results/environment.json", "results/install.json", "results/baseline-provenance.json",
            "inputs/manifest.json",
        }
        for name, metadata in json.loads(inputs_manifest.read_bytes())["files"].items():
            relative = f"inputs/{name}"
            tracked_source = metadata["tracked_source"]
            if any(_file_hash(root / path) != metadata["sha256"] for path in (relative, tracked_source)):
                raise ValueError(f"declared input hash differs for {name}")
            files.update((relative, tracked_source))
        files.update(path.relative_to(root).as_posix() for path in paths.values())
        files.update((directory / item["path"]).relative_to(root).as_posix() for item in evidence.values())
        checkpoint = evidence["inference"].get("fixture_checkpoint")
        if checkpoint:
            path = directory / checkpoint["path"]
            if _file_hash(path) != checkpoint["sha256"]:
                raise ValueError("previous inference fixture checkpoint hash differs")
            files.add(path.relative_to(root).as_posix())

        source_hashes = {name: _file_hash(root / name) for name in sorted(files)}
        source_commit = _source_commit(root, source_hashes)
        family = null_alarm_family(selected)
        primary = _c4("dsp", "reference", 512)
        primary_null = _c4("refresh", "reference", 512, 400)
        graph_definitions = {
            name: {"n": graph.n, "edges": graph.edges, "rates": rates,
                   "closed_neighborhood_rates": (closed := neighborhood_rates(graph, rates)),
                   "refresh_rate": median(closed)}
            for name, (graph, rates) in benchmark_graphs().items()
        }
        wheels = {
            item["metadata"]["name"]: {
                "version": item["metadata"]["version"], "url": item["download_info"]["url"],
                "sha256": item["download_info"]["archive_info"]["hashes"]["sha256"],
            }
            for item in json.loads((results / "install.json").read_bytes())["install"]
        }
        baseline = json.loads((results / "baseline-provenance.json").read_bytes())
        if (wheels["irreversibility"]["sha256"] != baseline["selected_wheel"]["sha256"]
                or wheels["irreversibility"]["version"] != baseline["version"]):
            raise ValueError("installed wheel provenance differs from the verified official baseline")
        payload = {
            "schema_version": 1, "selected_protocol": selected, "source_commit": source_commit,
            "source_hashes": source_hashes, "config_path": config.relative_to(root).as_posix(),
            "environment": environment, "wheels": wheels,
            "gates": {name: {"path": paths[name].relative_to(root).as_posix(), "sha256": hashes[name],
                             "decision_attempt_id": decisions[name]} for name in hashes},
            "effective_calibration": {"measured_forecast": estimate, "forecast_at_freeze": latest_forecast,
                                      "representative_maxima_seconds": maxima, "startup_scores_reserved": 1},
            "configuration": runner.config, "graphs": graph_definitions,
            "cells": [_manifest_cell(cell, runner.config) for cell in cells],
            "methods": METHOD_VERSIONS, "B": B, "chunk_size": chunk_size,
            "tolerances": {"matrix_absolute": ATOL, "matrix_relative": RTOL,
                           "matrix_relative_reference_minimum": 1e-8, "negative_probability": NEGATIVE_MASS_LIMIT,
                           "official_adapter": ADAPTER_RTOL, "floating_tie_factor": TIE_FACTOR,
                           "sampler_standard_errors": 7, "late_lag_bound_allowance": 1e-10},
            "seed_map": {"roots": {name: [20261101, index] for name, index in NAMESPACE_IDS.items()},
                         "spawn_key": ["graph", "process", "design", "lag", "pairs", "repeat_id",
                                       "purpose", "lane", "score_repeat"],
                         "graphs": GRAPH_IDS, "processes": PROCESS_IDS, "designs": DESIGN_IDS,
                         "lags": LAG_IDS, "purposes": PURPOSE_IDS, "lanes": LANE_IDS,
                         "generator": "numpy.random.Generator", "bit_generator": "PCG64",
                         "numpy_version": np.__version__, "pool_size": 4,
                         "confirmation_lane": "benchmark", "confirmation_score_repeat": 0},
            "release_fixtures": {
                cell.process: {"cell": list(cell.key), "repeat_id": 0,
                               "dataset_id": _dataset_id("confirmation", cell, 0),
                               "seed_lineage": _seed_lineage({
                                   purpose: seed_for("confirmation", cell, 0, purpose)
                                   for purpose in PURPOSE_IDS
                               })}
                for cell in (primary, primary_null)
            },
            "null_alarm_family": family,
            "targets": {"cells": len(cells), "datasets": planned, "method_rows": len(METHOD_VERSIONS) * planned},
            "limits": asdict(runner.limits) | {"development_stage_seconds": {"2": 600, "3": 1200},
                       "repair_seconds": 1800, "repairs_remaining": 0, "warn_rss_fraction": .8,
                       "checkpoint_max_datasets": _CHECKPOINT_DATASETS,
                       "experimental_vertices": 5, "oracle_vertices": 8, "oracle_states": 128},
            "interpretation": {
                "unit": "one independent generated dataset", "confidence": .95,
                "interval": "pointwise two-sided Wilson",
                "primary_methods": ["overlap", "bowker", "detailed_balance"],
                "power_target": runner.config["power_target"],
                "primary_verdict": "supported if Wilson lower bound reaches target, contradicted if upper "
                                   "bound lies below it, otherwise unresolved; requires valid primary evidence",
                "primary_null_gross_screen_upper": .10,
                "family_alarm": "binom.sf(rejections - 1, valid_datasets, 0.05) < 0.01 / family_size",
                "null_family_size": len(family), "null_alpha": .05, "familywise_alpha": .01,
                "missing_nulls": "report possible range from all omitted outcomes being nonrejections to all rejecting",
                "operational_detection": "valid rejections divided by all planned datasets",
                "orientation": "report sign accuracy separately from two-sided rejection",
                "conditional_randomization": "p = (1 + extreme null scores) / (B + 1); retain analytic exact tests",
                "official_scope": "official detailed-balance statistic with benchmark conditional calibration",
                "unknown_record": "no asymmetry detected by this configuration",
                "failure_rule": "retain all terminal failures and all attempt history; retry incomplete publication "
                                "with identical scientific identity; a scientific repair needs a new protocol "
                                "and fresh repair namespace within remaining repair caps",
                "collection_rule": "no optional extra collection or selection on confirmation outcomes",
            },
        }
        envelope = {"protocol_sha256": _digest(_json_bytes(payload)), "payload": payload}
        content = _json_bytes(envelope)
        archive = results / _VERSION_DIRECTORY / f"{envelope['protocol_sha256']}.json"
        _publish_immutable(archive, content)
        _publish_immutable(target, content)
        _charge_controller(runner, started, runner.ledger.stage_seconds.get("4", 0.),
                           envelope["protocol_sha256"], "freeze_protocol", len(content) * 2)
        return json.loads(content)


def load_frozen_protocol(path, config):
    """Validate the canonical manifest and the exact fixed set of recorded files."""
    path, config = Path(path).resolve(), Path(config).resolve()
    root = config.parent
    content = path.read_bytes()
    envelope = json.loads(content)
    if set(envelope) != {"payload", "protocol_sha256"} or _json_bytes(envelope) != content:
        raise ValueError(f"protocol manifest must be canonical: {path}")
    payload = envelope["payload"]
    if _digest(_json_bytes(payload)) != envelope["protocol_sha256"]:
        raise ValueError("protocol payload hash differs")
    if payload["schema_version"] != 1 or payload["config_path"] != config.relative_to(root).as_posix():
        raise ValueError("frozen protocol schema or configuration path differs")
    for name, digest in payload["source_hashes"].items():
        file = root / name
        if not file.is_file() or _file_hash(file) != digest:
            raise ValueError(f"frozen file hash differs for {name}")
    for name in _SCIENTIFIC_FILES:
        if _file_hash(Path(__file__).with_name(Path(name).name)) != payload["source_hashes"].get(name):
            raise ValueError(f"runtime scientific source hash differs for {name}")
    if payload["environment"] != _runtime_environment(root / "requirements.lock.txt"):
        raise ValueError("frozen runtime environment differs")
    if payload["cells"] != [_manifest_cell(cell, payload["configuration"])
                            for cell in enumerate_cells(payload["selected_protocol"])]:
        raise ValueError("frozen cells differ from the selected matrix")
    return envelope


def _charge_controller(runner, started, previous_stage_seconds, protocol_hash, job_id, written=0, outcome="passed"):
    elapsed = max(0., perf_counter() - started
                  - (runner.ledger.stage_seconds.get("4", 0.) - previous_stage_seconds))
    runner.ledger._append({"attempt_id": uuid4().hex, "stage": "4", "job_id": job_id,
                           "protocol_sha256": protocol_hash, "outcome": outcome, "charge": "compute",
                           "elapsed_seconds": elapsed, "bytes_written": written})
    runner._project_bytes += written


def _read_confirmation_attempt(runner, entry, methods):
    initial = entry["attempt_record"]
    folder = runner.output_dir / initial["artifact_dir"]
    path = folder / "manifest.json"
    content = path.read_bytes()
    manifest_hash = _digest(content)
    if entry.get("event") == "terminal" and entry.get("manifest_sha256") != manifest_hash:
        raise ValueError(f"attempt manifest hash differs for {path}")
    record = json.loads(content)
    if any(record.get(key) != initial[key] for key in (
        "attempt_id", "artifact_dir", "dataset_id", "protocol_sha256", "attempt_ordinal",
        "config_sha256", "input_manifest_sha256", "lane", "score_repeat", "repeat_id", "cell",
        "requested_B", "chunk_size", "seed_lineage", "cutoff",
    )):
        raise ValueError(f"attempt identity differs for {path}")
    status = record["status"]
    if entry.get("event") == "terminal" and entry["outcome"] != status:
        raise ValueError(f"attempt status differs from terminal ledger entry for {path}")
    artifact_hashes = record["artifacts"]
    for name, digest in artifact_hashes.items():
        artifact = folder / name
        if Path(name).name != name or not artifact.is_file() or _file_hash(artifact) != digest:
            raise ValueError(f"attempt artifact hash differs for {artifact}")
    measure = "measurements.jsonl" if status == "passed" else "failure.jsonl"
    if (measure not in artifact_hashes or set(record["methods"]) != set(methods)
            or any(row["method"] != name or row["version"] != methods[name] or row["status"] != status
                   for name, row in record["methods"].items())):
        raise ValueError(f"missing or incompatible method statuses for {path}")
    if status == "passed":
        if (not record.get("data_sha256") or record["data_sha256"] != artifact_hashes.get("observations.npz")
                or not record.get("oracle") or record["oracle"]["sha256"] != artifact_hashes.get("oracle.json")):
            raise ValueError(f"attempt data or oracle hash differs for {path}")
    elif any("p" in row or "rejected" in row for row in record["methods"].values()):
        raise ValueError(f"failed method contains detector decisions for {path}")
    return record, manifest_hash


def _reconcile_attempt(runner, entry, methods):
    """Recover a published attempt, or close and keep an incomplete reservation."""
    initial = entry["attempt_record"]
    folder = runner.output_dir / initial["artifact_dir"]
    is_published = (folder / "manifest.json").is_file()
    if is_published:
        record, digest = _read_confirmation_attempt(runner, entry, methods)
        elapsed = record["end_to_end_before_manifest_ns"] / 1e9
        if elapsed <= runner.limits.dataset_timeout_seconds:
            accounting = {key: value for key, value in record.get("worker_accounting", {}).items()
                          if key in COUNTERS[:-2]}
            runner.ledger.finish(entry["attempt_id"], record["status"],
                                 accounting | {"bytes_written": _directory_bytes(folder)},
                                 manifest_sha256=digest, artifact_dir=initial["artifact_dir"],
                                 error=record["failure_reason"], recovery="published_attempt",
                                 peak_tree_rss_bytes=record.get("peak_tree_rss_bytes"))
            return record
    folder.mkdir(exist_ok=True)
    _sync_directory(folder.parent)
    previously_written = _directory_bytes(folder)
    for path in folder.glob("*.pending"):
        path.rename(path.with_suffix(".incomplete"))
    for name in ("manifest.json", "failure.jsonl"):
        path = folder / name
        if path.exists():
            path.rename(folder / f"worker_{name}")
    record = initial | {
        "status": "abandoned", "failure_reason": "worker attempt lacked eligible durable completion",
        "artifacts": {file.name: _file_hash(file) for file in folder.iterdir() if file.is_file()},
    }
    _write_attempt(folder, record, perf_counter_ns())
    written = _directory_bytes(folder)
    runner._raw_bytes += written - previously_written
    runner._project_bytes += written - previously_written
    runner.ledger.finish(entry["attempt_id"], "abandoned", {"bytes_written": written},
                         manifest_sha256=_file_hash(folder / "manifest.json"), error=record["failure_reason"],
                         artifact_dir=initial["artifact_dir"], recovery="conservative_full_reservation")
    return record


def _add_attempt(histories, selected, record):
    dataset_id = record["dataset_id"]
    history = histories.setdefault(dataset_id, [])
    if record["attempt_ordinal"] != len(history) or dataset_id in selected:
        raise ValueError(f"invalid physical attempt history for {dataset_id}")
    history.append(record)
    if record["status"] != "abandoned":
        selected[dataset_id] = record


def _confirmation_attempts(runner, expected, digest, methods):
    histories, selected = {}, {}
    for entry in list(runner.ledger.entries()):
        if entry.get("job_id") != "dataset" or entry.get("namespace") != "confirmation":
            continue
        if entry.get("protocol_sha256") != digest:
            raise ValueError("the ledger contains a different confirmation protocol")
        dataset_id = entry["dataset_id"]
        if dataset_id not in expected:
            raise ValueError(f"unexpected logical dataset ID {dataset_id}")
        cell, repeat_id = expected[dataset_id]
        initial = entry["attempt_record"]
        attempt_id = _attempt_id(dataset_id, runner.config_hash, runner.chunk_size, 0, None, digest,
                                 initial["attempt_ordinal"])
        if (entry["attempt_id"] != attempt_id or initial["artifact_dir"] != f"raw/{attempt_id}"
                or initial["cell"] != asdict(cell) or initial["repeat_id"] != repeat_id):
            raise ValueError(f"invalid ledger identity for {dataset_id}")
        if entry.get("event") == "reservation":
            record = _reconcile_attempt(runner, entry, methods)
        else:
            record, _ = _read_confirmation_attempt(runner, entry, methods)
        _add_attempt(histories, selected, record)
    return histories, selected


def _run_forecast(runner, payload, expected, selected):
    calibration = payload["effective_calibration"]
    historical = calibration["representative_maxima_seconds"].copy()
    for dataset_id, record in selected.items():
        if record["status"] == "passed":
            cell = expected[dataset_id][0]
            elapsed = record["end_to_end_before_manifest_ns"] / 1e9
            historical[cell.cost_class] = max(historical[cell.cost_class], elapsed)
    needs_worker = len(expected) > len(selected) and runner._process is None
    return forecast(payload["selected_protocol"], historical, runner.ledger,
                    fixed_seconds=calibration["measured_forecast"]["fixed_seconds"] if needs_worker else 0.,
                    bytes_available=runner.bytes_available(), B=payload["B"], startup_scores=int(needs_worker),
                    snapshot_bytes=len(expected) * _SNAPSHOT_BYTES_PER_DATASET,
                    project_bytes_available=runner.project_bytes_available(),
                    completed=((expected[key][0].key, expected[key][1]) for key in selected))


def _confirm_counts(expected, selected, methods):
    passed = sum(record["status"] == "passed" for record in selected.values())
    return {"planned": len(expected), "passed": passed, "failed": len(selected) - passed,
            "missing": len(expected) - len(selected), "method_rows": len(selected) * len(methods)}


def _publish_run_snapshot(version_dir, digest, expected, histories, selected, methods, stop_reason, estimate):
    counts = _confirm_counts(expected, selected, methods)
    by_dataset = [record for dataset_id in expected if (record := selected.get(dataset_id)) is not None]
    datasets = [{key: value for key, value in record.items() if key != "methods"}
                | {"attempt_history": [attempt["attempt_id"] for attempt in histories[record["dataset_id"]]]}
                for record in by_dataset]
    metrics = ({"dataset_id": record["dataset_id"], "attempt_id": record["attempt_id"],
                "cell": record["cell"], "repeat_id": record["repeat_id"],
                "method_result": record["methods"][method]}
               for record in by_dataset for method in methods)
    failures = (record for dataset_id in expected for record in histories.get(dataset_id, ())
                if record["status"] != "passed")
    missing = ({"dataset_id": dataset_id, "cell": asdict(cell), "repeat_id": repeat_id,
                "status": "missing", "reason": stop_reason,
                "attempt_history": [attempt["attempt_id"] for attempt in histories.get(dataset_id, ())]}
               for dataset_id, (cell, repeat_id) in expected.items() if dataset_id not in selected)
    files = {f"{name}.jsonl": b"".join(map(_json_bytes, rows))
             for name, rows in (("datasets", datasets), ("metrics", metrics), ("failures", failures),
                                ("missing", missing))}
    hashes = {name: _digest(content) for name, content in files.items()}
    snapshot = "snapshots/" + _digest(_json_bytes(hashes))
    written = sum(_publish_immutable(version_dir / snapshot / name, content) for name, content in files.items())
    result = {"schema_version": 1, "protocol_sha256": digest, "stage": "4", "counts": counts,
              "status": "complete" if not counts["missing"] else "stopped",
              "stop_reason": stop_reason, "forecast": estimate,
              "files": {name: {"path": f"{snapshot}/{name}", "sha256": value} for name, value in hashes.items()}}
    written += _snapshot(version_dir / "run_manifest.json", _json_bytes(result))
    return result, written


def run_matrix(config, protocol_hash, output_dir, *, resume=True, protocol_path=None):
    """Run or resume the committed matrix, deriving one outcome per logical dataset."""
    started = perf_counter()
    config, results, _ = _stage_inputs(config)
    root = config.parent
    path = Path(protocol_path).resolve() if protocol_path else root / "protocol_frozen.json"
    output = Path(output_dir).resolve()
    # Read once to obtain the measured chunk. Revalidate under the global writer lock.
    manifest = load_frozen_protocol(path, config)
    if protocol_hash != manifest["protocol_sha256"]:
        raise ValueError("requested protocol hash differs from the frozen protocol")
    payload = manifest["payload"]
    archive = results / _VERSION_DIRECTORY / f"{protocol_hash}.json"
    with DatasetRunner(output, stage="4", config_path=config, ledger_path=results / "budget_ledger.jsonl",
                       chunk_size=payload["chunk_size"], limits=Limits.for_config(payload["configuration"])) as runner:
        if manifest != load_frozen_protocol(path, config) or archive.read_bytes() != _json_bytes(manifest):
            raise ValueError("archived protocol hash differs")
        _require_committed_manifest(root, path, archive, payload["source_commit"])
        methods = payload["methods"]
        cells = enumerate_cells(payload["selected_protocol"])
        expected = {_dataset_id("confirmation", cell, repeat): (cell, repeat)
                    for cell in cells for repeat in cell.repeat_ids}
        version_dir = output / "runs" / protocol_hash
        prior_path = version_dir / "run_manifest.json"
        if not resume and (version_dir.exists() or any(
            row.get("protocol_sha256") == protocol_hash and row.get("job_id") == "dataset"
            for row in runner.ledger.entries()
        )):
            raise ValueError("confirmation already exists; use --resume")
        histories, selected = _confirmation_attempts(runner, expected, protocol_hash, methods)
        baseline = runner.ledger.stage_seconds.get("4", 0.)
        if prior_path.exists():
            prior = json.loads(prior_path.read_bytes())
            if prior["protocol_sha256"] != protocol_hash:
                raise ValueError("existing run manifest protocol hash differs")
            for item in prior["files"].values():
                if _file_hash(version_dir / item["path"]) != item["sha256"]:
                    raise ValueError(f"run snapshot hash differs for {item['path']}")
            if prior["status"] == "complete":
                if prior["counts"] != _confirm_counts(expected, selected, methods):
                    raise ValueError("complete run manifest does not match the terminal ledger")
                _charge_controller(runner, started, baseline, protocol_hash, "confirmation_verify")
                return prior
        version_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = version_dir / "checkpoint.json"
        since_checkpoint = _CHECKPOINT_DATASETS
        stop = None
        interrupted = False
        estimate = None
        written = 0
        try:
            for dataset_id, (cell, repeat_id) in expected.items():
                if dataset_id in selected:
                    continue
                if since_checkpoint == _CHECKPOINT_DATASETS:
                    estimate = _run_forecast(runner, payload, expected, selected)
                    written += _snapshot(checkpoint, _json_bytes({
                        "stage": "4", "protocol_sha256": protocol_hash, "forecast": estimate,
                        "counts": _confirm_counts(expected, selected, methods),
                        "next_dataset_id": dataset_id,
                    }))
                    _charge_controller(runner, started, baseline, protocol_hash, "confirmation_checkpoint", written)
                    started, baseline = perf_counter(), runner.ledger.stage_seconds.get("4", 0.)
                    written = since_checkpoint = 0
                    if not estimate["fits"]:
                        stop = "; ".join(estimate["blocks"])
                        break
                record = runner.run_dataset(cell, repeat_id, "confirmation", protocol_sha256=protocol_hash,
                                            attempt_ordinal=len(histories.get(dataset_id, ())))
                _add_attempt(histories, selected, record)
                if record["status"] == "resource_limit":
                    stop = record["failure_reason"]
                    break
                since_checkpoint += 1
        except KeyboardInterrupt:
            stop = "interrupted by operator"
            interrupted = True
        except (RuntimeError, MemoryError) as exc:
            stop = f"{type(exc).__name__}: {exc}"
        except BaseException:
            runner._close_worker(terminate=True)
            _charge_controller(runner, started, baseline, protocol_hash, "confirmation_abort", written, "failed")
            raise
        if stop:
            before_recovery = runner.ledger.stage_seconds.get("4", 0.)
            histories, selected = _confirmation_attempts(runner, expected, protocol_hash, methods)
            baseline += runner.ledger.stage_seconds.get("4", 0.) - before_recovery
        outcome = "failed"
        try:
            runner._close_worker(terminate=interrupted)
            estimate = _run_forecast(runner, payload, expected, selected)
            written += _snapshot(checkpoint, _json_bytes({
                "stage": "4", "protocol_sha256": protocol_hash, "forecast": estimate,
                "counts": _confirm_counts(expected, selected, methods),
                "next_dataset_id": next((key for key in expected if key not in selected), None),
            }))
            result, snapshot_bytes = _publish_run_snapshot(version_dir, protocol_hash, expected, histories,
                                                           selected, methods, stop, estimate)
            written += snapshot_bytes
            outcome = "interrupted" if interrupted else "stopped" if stop else "passed"
        finally:
            _charge_controller(runner, started, baseline, protocol_hash, "confirmation_snapshot", written, outcome)
        if interrupted:
            raise KeyboardInterrupt
        return result
