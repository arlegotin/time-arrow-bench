"""Verify the public snapshot and rederive observed results from saved pairs."""

import argparse
import csv
from dataclasses import replace
from hashlib import file_digest
import json
from math import isclose
from pathlib import Path
import sys


MANIFEST = "PUBLIC-EVIDENCE.json"
WITHHELD_SOURCES = {
    f"{directory}/revisable_memory_research.{extension}"
    for directory in ("docs", "inputs") for extension in ("pdf", "zip")
}
REDACTED_SOURCES = {"results/environment.json", "results/install.json"}


def file_hash(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def _require(condition, detail):
    if not condition:
        raise ValueError(detail)


def _public_file(root, name):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"public manifest path escapes its root: {name}")
    path = root / relative
    _require(path.is_file() and not path.is_symlink() and path.resolve() == path,
             f"public release file missing or linked: {name}")
    return path


def _validate_profile(root, protocol_envelope, require_full):
    manifest = json.loads(_public_file(root, MANIFEST).read_bytes())
    _require(manifest["schema_version"] == 1, "unsupported public manifest schema")
    _require(manifest["profile"] in {"compact", "full"}, "invalid public evidence profile")
    _require(not require_full or manifest["profile"] == "full",
             "the full audit requires the extracted evidence archive")
    _require(manifest["protocol_sha256"] == protocol_envelope["protocol_sha256"],
             "public manifest protocol differs from frozen protocol")
    files = manifest["files"]
    frozen = protocol_envelope["payload"]["source_hashes"]
    withheld = manifest["withheld_frozen_sources"]
    _require(withheld == {name: frozen[name] for name in WITHHELD_SOURCES},
             "unexpected set of withheld frozen inputs")
    for name in withheld:
        _require(name not in files and not (root / name).exists() and not (root / name).is_symlink(),
                 f"withheld source present in public snapshot: {name}")
    transformed = manifest["transformed_files"]
    _require(set(transformed) == REDACTED_SOURCES | {"results/REPORT.md", "results/budget_ledger.jsonl"},
             "unexpected set of public file transformations")
    for name, entry in transformed.items():
        _require(entry["public_sha256"] == files[name] and bool(entry["reason"]),
                 f"public transformation lacks its public digest or reason: {name}")
        if name in REDACTED_SOURCES:
            _require(entry["original_sha256"] == frozen[name], f"original frozen digest differs: {name}")
    kept = {name: digest for name, digest in frozen.items() if name not in withheld and name not in REDACTED_SOURCES}
    for name, digest in kept.items():
        _require(files.get(name) == digest, f"public file differs from frozen source: {name}")
    for folder, pattern in (("src/time_arrow_challenge", "*.py"), ("results/tables", "*"),
                            ("results/fixtures", "*")):
        present = {path.relative_to(root).as_posix() for path in (root / folder).rglob(pattern) if path.is_file()}
        _require(bool(present) and present <= files.keys(), f"public file inventory is incomplete in {folder}")
    for name, digest in files.items():
        _require(file_hash(_public_file(root, name)) == digest, f"public file checksum differs: {name}")
    return manifest, kept


def _load_ledger(results):
    from time_arrow_challenge.experiment import BudgetLedger

    # Apply the existing reducer without taking a write lock or appending events.
    ledger = BudgetLedger(results / "budget_ledger.jsonl")
    with ledger.path.open() as file:
        for line in file:
            ledger._apply(json.loads(line))
    _require(not ledger.pending, "unclosed attempt in published ledger")
    return ledger


def _audit_fixtures(archive, ledger):
    from time_arrow_challenge.report import _cell_key
    from time_arrow_challenge.report_replay import _audit_statistics, _observations

    fixtures = {}
    for process, expected in archive.protocol["release_fixtures"].items():
        folder = archive.results / "fixtures" / process
        path = folder / "manifest.json"
        record = json.loads(path.read_bytes())
        entry = ledger.entry(record["attempt_id"])
        _require(file_hash(path) == entry["manifest_sha256"], f"{process} fixture differs from the original ledger")
        for name in ("dataset_id", "repeat_id", "seed_lineage"):
            _require(expected[name] == record[name], f"{process} fixture identity differs for {name}")
        _require(tuple(expected["cell"]) == _cell_key(record["cell"]), f"{process} fixture cell differs")
        _require(record["status"] == entry["outcome"] == "passed", f"{process} fixture did not pass")
        _require(set(record["methods"]) == set(archive.protocol["methods"]), f"{process} fixture lacks methods")
        for name, digest in record["artifacts"].items():
            path = _public_file(folder, name)
            _require(file_hash(path) == digest, f"{process} fixture artifact checksum differs: {name}")
        observations, _, counts = _observations(folder, record)
        _audit_statistics(observations, counts, record, record["methods"], 1e-12, 1e-10)
        fixtures[process] = {method: value["p"] for method, value in record["methods"].items()}
    return fixtures


def _audit_tables(results, operating, nulls, costs):
    from time_arrow_challenge.report import OBSERVED_FIELDS

    def key(row):
        return tuple(str(row[name]) for name in OBSERVED_FIELDS)

    for table, rows in (("operating_points.csv", operating), ("null_calibration.csv", nulls),
                        ("cost_failures.csv", costs)):
        with (results / "tables" / table).open(newline="") as file:
            reader = csv.DictReader(file)
            _require(set(reader.fieldnames) == rows[0].keys(), f"published columns differ in {table}")
            published = list(reader)
        existing = {key(row): row for row in published}
        _require(len(existing) == len(published) == len(rows) and set(existing) == {key(row) for row in rows},
                 f"published experiment row identities differ in {table}")
        for row in rows:
            reference = existing[key(row)]
            for name, value in row.items():
                if isinstance(value, float):
                    matches = isclose(float(reference[name]), value, rel_tol=1e-10, abs_tol=1e-12)
                elif isinstance(value, dict):
                    matches = json.loads(reference[name]) == value
                else:
                    matches = reference[name] == (str(value) if value is not None else "")
                _require(matches, f"{table} {key(row)} differs for {name}")


def verify(root, *, full=False):
    root = root.resolve()
    envelope = json.loads(_public_file(root, "protocol_frozen.json").read_bytes())
    manifest, published_source_hashes = _validate_profile(root, envelope, full)

    from threadpoolctl import threadpool_limits
    from time_arrow_challenge.report import _archive, _report_payload
    from time_arrow_challenge.report_replay import audit_archive

    archive = _archive(root / "results")
    ledger = _load_ledger(archive.results)
    with threadpool_limits(limits=1):
        result = {
            "profile": manifest["profile"],
            "verified_files": len(manifest["files"]),
            "protocol_sha256": archive.protocol_sha256,
            "fixture_archived_p_values": _audit_fixtures(archive, ledger),
            "rerandomized": False,
        }
        if full:
            _require(bool(archive.run), "confirmation snapshot is missing")
            analytic, _, operating, nulls, costs, _, _ = _report_payload(archive, ledger)
            # The envelope was verified above and remains byte-identical.
            # Apply release exceptions only to the audit's in-memory source checks.
            public = replace(archive, protocol=archive.protocol | {"source_hashes": published_source_hashes})
            evidence = audit_archive(public, ledger, analytic)
            evidence.pop("fixture_locations")
            _audit_tables(archive.results, operating, nulls, costs)
            result.update(evidence)
            result["table_rows"] = {"operating_points": len(operating), "null_calibration": len(nulls),
                                    "cost_failures": len(costs)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="public snapshot or extracted archive root")
    parser.add_argument("--full", action="store_true", help="recompute all 25,000 observed statistics from the full archive")
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.root.resolve() / "src"))
    print(json.dumps(verify(args.root, full=args.full), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
