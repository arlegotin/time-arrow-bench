"""Export a compact repository snapshot and, with --bundle, the full evidence archive.

Run from the private evidence checkout with new paths for both outputs. The
archive extracts to time-arrow-bench-evidence and has its own public manifest.
"""

import argparse
import gzip
import json
from pathlib import Path
import re
import tarfile
from tempfile import TemporaryDirectory

from verify_public_release import (
    FIXED_DRIVE_REPEATS, INDEPENDENT_DRIVE_STUDY, MANIFEST, OBSERVATION_STUDY, REDACTED_SOURCES,
    RETINAL_WAVES, WITHHELD_SOURCES, file_hash,
)


ROOT = Path(__file__).resolve().parents[1]
TOP_LEVEL = (
    ".gitignore", "README.md", "LICENSE", "CITATION.cff", "LICENSING.md", "NOTICE",
    "THIRD_PARTY_NOTICES.md", "REPRODUCE.md", "PUBLICATION.md", "licenses/CC-BY-4.0.txt",
    "config.json", "protocol_frozen.json", "requirements.in", "requirements.lock.txt", "pyproject.toml",
)
SOURCES = (
    "__init__.py", "budget.py", "cli.py", "exact.py", "experiment.py", "external.py",
    "inference_validation.py", "models.py", "report.py", "report_replay.py",
    "sampler_validation.py", "simulate.py", "tests_of_reversal.py", "verification.py",
)
TESTS = (
    "conftest.py", "test_c4_frontier.py", "test_dense_recording_acquisition.py",
    "test_dense_recording_calibration.py", "test_detectability_oracle.py", "test_exact.py",
    "test_external_adapter.py", "test_fixed_budget.py", "test_inference.py", "test_report.py",
    "test_simulation.py", "test_word_frontier.py",
)
DENSE_RECORDING = (
    "docs/superpowers/specs/2026-12-02-dense-recording-design.md",
    "scripts/dense_recording_acquisition.py", "scripts/run_dense_recording.py",
    "results/dense_recording/REPORT.md", "results/dense_recording/SHA256SUMS",
    "results/dense_recording/counts_scores_decisions.npz", "results/dense_recording/summary.json",
)
DETECTABILITY_FRONTIER = (
    "docs/SEVEN_LIGHTS.md", "docs/superpowers/specs/2026-12-03-detectability-frontier-design.md",
    "scripts/detectability_oracle.py", "scripts/run_c4_frontier.py", "scripts/run_fixed_budget.py",
    "scripts/run_word_frontier.py", "results/detectability_frontier/REPORT.md",
    "results/detectability_frontier/SHA256SUMS",
    *(f"results/detectability_frontier/{study}/{name}"
      for study in ("c4", "words", "fixed_budget") for name in ("summary.json", "counts_scores_decisions.npz")),
)
CORRECTNESS = (
    "calibration.json", "calibration_worker_recheck.json", "inference_validation.json",
    "inference_validation_failed_f4e10260.json", "manifest.json", "oracles.json",
    "pilot.json", "sampler_validation.json", "source_subset.json",
)
FIXTURE_FILES = ("manifest.json", "measurements.jsonl", "observations.npz", "oracle.json")
TABLES = (
    "analytic.json", "cost_failures.csv", "figure_inputs.json", "null_calibration.csv",
    "operating_points.csv", "stage_costs.csv",
)
FIGURES = ("c4_power.png", "configurations.png", "null_calibration.png")
PRIVATE_PATH = re.compile(r"""(?<![\w/])(?:(?:file://)?/|(?:\.\./)+)(?:Users|home|private|var/folders|tmp)/[^\s"'<>\\]*""")
SENSITIVE = re.compile(
    r"[A-Z0-9._+%-]+@[A-Z0-9.-]+\.[A-Z]{2,}|\bgh[pousr]_[A-Za-z0-9]{30,}\b|\bgithub_pat_[A-Za-z0-9_]{30,}\b",
    re.I,
)


def _redact(value):
    if isinstance(value, dict):
        return {key: _redact(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact(item) for item in value]
    if isinstance(value, str):
        return PRIVATE_PATH.sub("[local path withheld]", value)
    return value


def _read(root, name):
    path = root / name
    if path.is_symlink() or not path.is_file() or path.resolve() != path:
        raise ValueError(f"release input must be a regular file inside the source tree: {path}")
    return path.read_bytes()


def _json(root, name):
    return json.loads(_read(root, name))


def _json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode()


def _write(root, name, data):
    path = root / name
    if name.endswith((".json", ".jsonl", ".csv", ".md", ".cff")):
        contents = data.decode()
        if PRIVATE_PATH.search(contents) or SENSITIVE.search(contents):
            raise ValueError(f"private path or sensitive token in release file {name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _compact_files(protocol):
    return (
        *TOP_LEVEL,
        *(f"src/time_arrow_challenge/{name}" for name in SOURCES),
        *(f"tests/{name}" for name in TESTS),
        "scripts/export_public_release.py", "scripts/verify_public_release.py",
        "docs/MATHEMATICS.md",
        *DENSE_RECORDING,
        *DETECTABILITY_FRONTIER,
        "inputs/manifest.json",
        "results/REPORT.md", "results/baseline-provenance.json", "results/reproduction.json",
        "results/smoke.json", "results/final_tests.txt",
        f"results/protocol_versions/{protocol}.json",
        *(f"results/correctness/{name}" for name in CORRECTNESS),
        *(f"results/tables/{name}" for name in TABLES),
        *(f"results/figures/{name}" for name in FIGURES),
        *(f"results/fixtures/{process}/{name}"
          for process in ("dsp", "refresh") for name in FIXTURE_FILES),
    )


def _full_files(source, protocol):
    base = f"results/runs/{protocol}"
    run = _json(source, f"{base}/run_manifest.json")
    yield f"{base}/run_manifest.json"
    for key in ("datasets.jsonl", "metrics.jsonl", "failures.jsonl", "missing.jsonl"):
        path = run["files"][key]["path"]
        if re.fullmatch(rf"snapshots/[0-9a-f]{{64}}/{re.escape(key)}", path) is None:
            raise ValueError(f"unexpected run snapshot path: {path}")
        yield f"{base}/{path}"
    for path in sorted((source / "results/raw").iterdir()):
        if path.is_symlink() or not path.is_dir() or re.fullmatch(r"[0-9a-f]{64}", path.name) is None:
            raise ValueError(f"unexpected attempt directory: {path}")
        base = f"results/raw/{path.name}"
        manifest = _json(source, f"{base}/manifest.json")
        allowed = set(FIXTURE_FILES) - {"manifest.json"} | {"failure.jsonl"}
        if manifest["attempt_id"] != path.name or set(manifest["artifacts"]) - allowed:
            raise ValueError(f"unexpected attempt manifest or artifact set: {path}")
        yield f"{base}/manifest.json"
        for name in manifest["artifacts"]:
            yield f"{base}/{name}"


def _environment(source):
    environment = _json(source, "results/environment.json")
    return _json_bytes(_redact(environment))


def _installer(source):
    installer = _json(source, "results/install.json")
    rows = []
    for entry in installer["install"]:
        metadata = {key: entry["metadata"][key] for key in
                    ("name", "version", "license_expression", "requires_python")
                    if key in entry["metadata"]}
        rows.append({"download_info": entry["download_info"], "metadata": metadata})
    return _json_bytes({"pip_version": installer["pip_version"], "install": rows})


def _ledger(source, full):
    ledger = _read(source, "results/budget_ledger.jsonl")
    fixtures = {
        _json(source, f"results/fixtures/{process}/manifest.json")["attempt_id"]
        for process in ("dsp", "refresh")
    }
    data = []
    for line in ledger.splitlines(keepends=True):
        row = json.loads(line)
        if full or row["attempt_id"] in fixtures:
            public = _redact(row)
            data.append(line if public == row else (json.dumps(public, sort_keys=True) + "\n").encode())
    return b"".join(data)


def _report(source):
    before = ("Run `python -m time_arrow_challenge.cli reproduce-essentials --results results` with the evidence archive. "
              "It verifies archived decisions and rebuilds observed statistics and redraws null tables for the available prespecified fixtures.")
    after = ("Run `python scripts/verify_public_release.py --full` from the extracted public evidence archive. "
             "It verifies archived decisions and rebuilds all observed statistics from the saved pairs. "
             "The two fixed fixture replays and their p-values are recorded in [the original audit](reproduction.json).")
    source_text = _read(source, "results/REPORT.md").decode()
    if source_text.count(before) != 1:
        raise ValueError("the archived report replay paragraph changed")
    source_text = source_text.replace(
        "The shipped research archive's separate through-four-vertex subset was rerun. "
        "The saved source archive and blueprint predate the new execution.",
        "A separate supplied research archive's through-four-vertex subset was rerun before release. "
        "The attachment itself is kept private. The public release includes the derived check record.",
    )
    return source_text.replace(before, after).encode()


def _export(source, target, *, full):
    protocol = _json(source, "protocol_frozen.json")
    digest = protocol["protocol_sha256"]
    if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("invalid frozen protocol SHA-256")
    target.mkdir(parents=True, exist_ok=False)
    transformed = {
        "results/environment.json": (_environment(source), "Machine-specific paths redacted."),
        "results/install.json": (_installer(source), "Normalized to wheel identities and dependency metadata."),
        "results/REPORT.md": (_report(source), "Replay instructions point to the public verifier."),
        "results/budget_ledger.jsonl": (
            _ledger(source, full),
            "Machine-specific paths redacted." if full else "Only the two fixed fixture attempts are included.",
        ),
    }
    required = {"README.md", "LICENSE", "CITATION.cff", "LICENSING.md", "licenses/CC-BY-4.0.txt"}
    optional = set(TOP_LEVEL) - required - {"config.json", "protocol_frozen.json", "requirements.in",
                                          "requirements.lock.txt", "pyproject.toml"}
    for name in _compact_files(digest):
        if name in optional and not (source / name).exists():
            continue
        if name not in transformed:
            _write(target, name, _read(source, name))
    if (source / "protocols/phase_budget_v1.json").is_file():
        for name in OBSERVATION_STUDY:
            _write(target, name, _read(source, name))
    if (source / "protocols/signed_drive_optical_v1.json").is_file():
        for name in INDEPENDENT_DRIVE_STUDY:
            _write(target, name, _read(source, name))
    if (source / "protocols/optical_fixed_drive_repeats_v1.json").is_file():
        for name in FIXED_DRIVE_REPEATS:
            _write(target, name, _read(source, name))
    if (source / "protocols/retinal_waves_v1.json").is_file():
        for name in RETINAL_WAVES:
            _write(target, name, _read(source, name))
    for name, (value, _) in transformed.items():
        _write(target, name, value)
    if full:
        for name in _full_files(source, digest):
            _write(target, name, _read(source, name))
    files = {path.relative_to(target).as_posix(): file_hash(path)
             for path in sorted(target.rglob("*")) if path.is_file()}
    original_hashes = protocol["payload"]["source_hashes"]
    for name, frozen in original_hashes.items():
        if name not in WITHHELD_SOURCES | REDACTED_SOURCES and files.get(name) != frozen:
            raise ValueError(f"published source differs from the frozen source: {name}")
    ledger_hash = file_hash(source / "results/budget_ledger.jsonl")
    manifest = {
        "schema_version": 1,
        "profile": "full" if full else "compact",
        "protocol_sha256": digest,
        "files": files,
        "withheld_frozen_sources": {name: original_hashes[name] for name in sorted(WITHHELD_SOURCES)},
        "transformed_files": {
            name: {"original_sha256": (ledger_hash if name == "results/budget_ledger.jsonl" else file_hash(source / name)),
                   "public_sha256": files[name], "reason": reason}
            for name, (_, reason) in transformed.items()
        },
    }
    _write(target, MANIFEST, _json_bytes(manifest))


def _bundle(source, target):
    # Normalize archive metadata so the release carries no local UID or owner name.
    with target.open("xb") as file, gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as archive:
            for path in sorted(source.rglob("*")):
                if path.is_file():
                    member = archive.gettarinfo(path, "time-arrow-bench-evidence/" + path.relative_to(source).as_posix())
                    member.uid = member.gid = member.mtime = 0
                    member.uname = member.gname = ""
                    member.mode = 0o644
                    with path.open("rb") as content:
                        archive.addfile(member, content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", required=True, type=Path, help="new directory for the compact snapshot")
    parser.add_argument("--bundle", type=Path, help="new .tar.gz path for the full standalone evidence bundle")
    args = parser.parse_args()
    _export(ROOT, args.repo_dir.resolve(), full=False)
    print(f"Compact snapshot: {args.repo_dir}")
    if args.bundle:
        with TemporaryDirectory(prefix="time-arrow-release-", dir=args.bundle.resolve().parent) as workspace:
            full = Path(workspace) / "evidence"
            _export(ROOT, full, full=True)
            _bundle(full, args.bundle)
        print(f"Full evidence archive: {args.bundle}\nSHA-256: {file_hash(args.bundle)}")


if __name__ == "__main__":
    main()
