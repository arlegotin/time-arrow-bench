"""Append-only accounting shared by the benchmark commands."""

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
from time import perf_counter
from uuid import uuid4


LEDGER_PATH = Path("results/budget_ledger.jsonl")


@contextmanager
def ledger_lock(ledger_path):
    """Keep ledger writers mutually exclusive across all stages."""
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield lock


def _append(entry, ledger_path):
    with Path(ledger_path).open("ab") as ledger:
        ledger.write((json.dumps(entry, sort_keys=True, allow_nan=False) + "\n").encode())
        ledger.flush()
        os.fsync(ledger.fileno())


def append_entry(entry, ledger_path=LEDGER_PATH):
    """Append one complete record to the cumulative ledger."""
    with ledger_lock(ledger_path):
        _append(entry, ledger_path)


@contextmanager
def record_job(stage, job_id, *, ledger_path=LEDGER_PATH, input_sizes=None, charge="compute"):
    """Time one job and preserve its counters even if it fails or is interrupted."""
    entry = {
        "stage": stage,
        "job_id": job_id,
        "attempt_id": uuid4().hex,
        "start_time": datetime.now(timezone.utc).isoformat(),
        "charge": charge,
        "input_sizes": {} if input_sizes is None else input_sizes,
        "generated_pairs": 0,
        "transition_draws": 0,
        "null_tables": 0,
        "scored_datasets": 0,
        "bytes_written": 0,
        "outcome": "passed",
    }
    with ledger_lock(ledger_path):
        started = perf_counter()
        try:
            yield entry
        except BaseException as exc:
            entry["outcome"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            entry["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            entry["elapsed_seconds"] = perf_counter() - started
            entry["end_time"] = datetime.now(timezone.utc).isoformat()
            _append(entry, ledger_path)
