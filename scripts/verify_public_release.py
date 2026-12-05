"""Verify the public snapshot and rederive observed results from saved pairs."""

import argparse
import csv
from dataclasses import replace
from hashlib import file_digest
import json
import os
import subprocess
from math import isclose
from pathlib import Path
import sys


MANIFEST = "PUBLIC-EVIDENCE.json"
WITHHELD_SOURCES = {
    f"{directory}/revisable_memory_research.{extension}"
    for directory in ("docs", "inputs") for extension in ("pdf", "zip")
}
REDACTED_SOURCES = {"results/environment.json", "results/install.json"}


# Explicit allowlist of study derivatives included in the public evidence.
# Raw coordinates remain in the upstream archive and in the local download cache.
OBSERVATION_STUDY = (
    "docs/SENSOR_PLACEMENT.md", "docs/OBSERVING_IRREVERSIBILITY.md", "inputs/colloids_13908799.json",
    "protocols/phase_budget_v1.json", "protocols/colloid_reference_v1.json",
    *(f"src/time_arrow_challenge/{name}.py" for name in ("acquisition", "circular", "colloids")),
    *(f"scripts/{name}.py" for name in ("run_sensor_placement", "run_phase_benchmark", "fetch_colloids",
        "run_colloid_transfer", "colloid_reference", "report_colloid_transfer")),
    *(f"tests/test_{name}.py" for name in ("sensor_placement", "phase_acquisition", "circular", "colloid_io",
        "colloid_transfer", "colloid_reference")),
    *(f"results/sensor_placement/{name}" for name in ("protocol.json", "exhaustive.json", "pairs.csv", "replicates.npz")),
    *(f"results/phase_benchmark/{name}" for name in ("REPORT.md", "checksums.json", "decisions.npz", "detection.csv",
        "gate.json", "orientation.csv", "paired.csv", "runtime.json", "summary.json")),
    "results/colloid_transfer/REPORT.md", "results/colloid_transfer/orientation.png",
    *(f"results/colloid_transfer/{stage}/{name}" for stage in ("develop", "evaluate")
      for name in ("eligibility.csv", "recording_accuracy.csv", "track_scores.csv.gz", "accuracy.json",
                   "recordings.json", "quality_flags.json")),
    "results/colloid_transfer/develop/freeze.json", "results/colloid_transfer/evaluate/triage.json",
    *(f"results/colloid_transfer/reference/{stage}/{name}" for stage in ("develop", "evaluate")
      for name in ("reference_tracks.csv", "recording_accuracy.csv", "date_status.json", "accuracy.json")),
    "results/colloid_transfer/reference/develop/freeze.json", "results/colloid_transfer/reference/evaluate/comparisons.json",
)


INDEPENDENT_DRIVE_STUDY = (
    "docs/PROSPECTIVE_ACQUISITION.md", "inputs/optical_drive_17201161.json",
    *(f"protocols/{name}.json" for name in (
        "signed_drive_optical_v1", "signed_drive_battery_v1", "optical_drive_waveform_sensitivity")),
    *(f"scripts/{name}.py" for name in (
        "run_signed_drive_battery", "run_signed_drive_optical", "fetch_optical_drive",
        "check_optical_waveform", "plot_signed_drive", "plan_paired_acquisitions")),
    *(f"tests/test_{name}.py" for name in (
        "signed_drive_battery", "signed_drive_optical", "optical_waveform", "plan_paired_acquisitions")),
    *(f"results/signed_drive_battery/{name}" for name in (
        "current_audit.jsonl", "decisions.jsonl", "summary.json", "report.md")),
    *(f"results/signed_drive_optical/{name}" for name in (
        "decisions.csv.gz", "summary.json", "waveform.json", "orientation.png", "REPORT.md")),
)


FIXED_DRIVE_REPEATS = (
    "docs/PREPARATION_ENDPOINT.md", "inputs/optical_fixed_drive_repeats.json",
    "protocols/optical_fixed_drive_repeats_v1.json", "protocols/optical_timing_overlap.json",
    *(f"scripts/{name}.py" for name in (
        "fetch_optical_repeats", "run_optical_fixed_drive_repeats", "diagnose_optical_ramp_width",
        "score_preparation_pairs", "check_optical_timing_overlap")),
    "tests/test_optical_fixed_drive_repeats.py", "tests/test_score_preparation_pairs.py", "tests/test_optical_timing_overlap.py",
    *(f"results/optical_fixed_drive_repeats/{name}" for name in (
        "REPORT.md", "summary.json", "cycles.csv.gz", "timing_width.csv", "timing_width.png", "overlap.json")),
)


RETINAL_WAVES = (
    "protocols/retinal_waves_v1.json", "inputs/retinal_waves_v1.csv",
    "scripts/retinal_wave_inputs.py", "scripts/retinal_wave_scores.py", "scripts/run_retinal_waves.py",
    "tests/test_retinal_wave_inputs.py", "tests/test_retinal_wave_scores.py", "tests/test_run_retinal_waves.py",
    *(f"results/retinal_waves/{name}"
      for name in ("REPORT.md", "accuracy.png", "summary.json", "windows.csv", "recordings.csv", "surrogates.csv")),
)


def verify_repeats(root, cache):
    for name in FIXED_DRIVE_REPEATS:
        _public_file(root, name)
    env = dict(os.environ, PYTHONPATH=str(root / "src"), PYTHONDONTWRITEBYTECODE="1")
    folder = "results/optical_fixed_drive_repeats"
    for module, target in (("run_optical_fixed_drive_repeats", folder),
                           ("diagnose_optical_ramp_width", f"{folder}/timing_width.csv"),
                           ("check_optical_timing_overlap", f"{folder}/overlap.json")):
        subprocess.run([sys.executable, "-m", f"scripts.{module}", "--cache", str(cache.resolve()),
                        "--verify", target], cwd=root, env=env, check=True)
    return {"recording_transfer": True, "drive_width_diagnostic": True, "matched_timing": True}


def verify_signed_drive(root, optical_cache, battery_archive):
    for name in INDEPENDENT_DRIVE_STUDY:
        _public_file(root, name)
    env = dict(os.environ, PYTHONPATH=str(root / "src"), PYTHONDONTWRITEBYTECODE="1")
    commands = []
    if optical_cache:
        cache = str(optical_cache.resolve())
        commands.extend([
            ["scripts.run_signed_drive_optical", "--cache", cache, "--verify", "results/signed_drive_optical"],
            ["scripts.check_optical_waveform", "--cache", cache, "--verify", "results/signed_drive_optical/waveform.json"],
        ])
    if battery_archive:
        commands.append(["scripts.run_signed_drive_battery", "--archive", str(battery_archive.resolve()), "--verify"])
    for command in commands:
        subprocess.run([sys.executable, "-m", *command], cwd=root, env=env, check=True)
    return {"optical_and_waveform_raw_replay": bool(optical_cache), "battery_raw_replay": bool(battery_archive)}


def verify_observations(root, cache=None):
    """Regenerate study evidence using the exported sources and the optional raw coordinate archive."""
    for name in OBSERVATION_STUDY:
        _public_file(root, name)
    env = dict(os.environ, PYTHONPATH=str(root / "src"), PYTHONDONTWRITEBYTECODE="1")
    physical = "results/colloid_transfer"
    commands = [
        ["scripts.run_sensor_placement", "--verify", "results/sensor_placement"],
        ["scripts.run_phase_benchmark", "--verify", "results/phase_benchmark"],
        ["scripts.colloid_reference", "--verify", physical],
    ]
    if cache is not None:
        commands.append(["scripts.run_colloid_transfer", "--verify", physical, "--cache", str(cache.resolve())])
    for command in commands:
        subprocess.run([sys.executable, "-m", *command], cwd=root, env=env, check=True)
    return {"graph": True, "circular": True, "supplemental": True, "physical_raw_replay": cache is not None}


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


def verify(root, *, full=False, retina_cache=None):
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
    if retina_cache is not None:
        _require(set(RETINAL_WAVES) <= manifest["files"].keys(),
                 "the public manifest lacks required retinal wave files")
        subprocess.run(
            [sys.executable, "-B", "-m", "scripts.run_retinal_waves", "--cache", str(retina_cache.resolve()),
             "--verify", "results/retinal_waves"],
            cwd=root, stdout=sys.stderr, check=True,
        )
        result["retinal_waves_verified"] = True
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="public snapshot or extracted archive root")
    parser.add_argument("--full", action="store_true", help="recompute all 25,000 observed statistics from the full archive")
    parser.add_argument("--study", action="store_true", help="replay the graph, circular and reference-particle studies")
    parser.add_argument("--study-cache", type=Path, help="also regenerate the physical study from this Zenodo cache")
    parser.add_argument("--optical-cache", type=Path, help="replay matched-power bead and instrument comparisons")
    parser.add_argument("--battery-archive", type=Path, help="replay independent-command validation from the NASA ZIP")
    parser.add_argument("--optical-repeats-cache", type=Path, help="replay all eleven fixed-drive optical files")
    parser.add_argument("--retina-cache", type=Path, help="recompute retinal wave results from this input cache")
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.root.resolve() / "src"))
    result = verify(args.root, full=args.full, retina_cache=args.retina_cache)
    if args.study or args.study_cache is not None:
        result["observation_study"] = verify_observations(args.root.resolve(), args.study_cache)
    if args.optical_cache or args.battery_archive:
        result["independent_drive"] = verify_signed_drive(args.root.resolve(), args.optical_cache, args.battery_archive)
    if args.optical_repeats_cache:
        result["fixed_drive_repeats"] = verify_repeats(args.root.resolve(), args.optical_repeats_cache)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
