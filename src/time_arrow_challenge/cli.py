"""Local commands for the calibrated time-arrow benchmark."""

import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from importlib import import_module, metadata
from io import StringIO
import json
from math import isclose, log
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import stat
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter
import warnings
from zipfile import ZipFile

from .budget import record_job


_THREAD_ENV = (
    "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"
)
_OFFICIAL_MODULE = "irreversibility.DiscreteMetrics.DetBalance"


def _command(*args):
    try:
        return subprocess.check_output(args, stderr=subprocess.PIPE, text=True).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        return f"unavailable ({getattr(exc, 'stderr', '') or exc})".strip()


def inspect_host() -> dict:
    """Record host and Python resources, numerical backends and comparator dispatch."""
    versions = {}
    imports = {}
    for module_name in (
        "numpy", "scipy", "scipy.linalg", "matplotlib", "statsmodels.api", "psutil",
        "threadpoolctl", _OFFICIAL_MODULE,
    ):
        package = module_name.split(".")[0]
        start = perf_counter()
        imports[module_name] = {"cached": module_name in sys.modules}
        try:
            import_module(module_name)
        except ImportError as exc:
            if module_name != _OFFICIAL_MODULE:
                raise
            imports[module_name]["error"] = str(exc)
        imports[module_name]["seconds"] = perf_counter() - start
        versions[package] = metadata.version(package) if package in sys.modules else None

    import numpy as np
    import psutil
    import scipy
    from threadpoolctl import threadpool_info, threadpool_limits

    numpy_config = StringIO()
    with redirect_stdout(numpy_config), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Install `pyyaml` for better output", category=UserWarning)
        np.show_config()
    with threadpool_limits(limits=1):
        pools = threadpool_info()
    baseline = None
    if "error" not in imports[_OFFICIAL_MODULE]:
        optional_njit = import_module("irreversibility.optionalNJIT")
        baseline = {
            "numba_available": optional_njit.numba_installed,
            "numba_forced_off": optional_njit.forceNoNumba,
            "dispatch": "numba" if optional_njit.numba_installed and not optional_njit.forceNoNumba
            else "python/numpy/scipy",
        }

    on_mac = platform.system() == "Darwin"
    sysctl = {
        key: _command("/usr/sbin/sysctl", "-n", key)
        for key in ("machdep.cpu.brand_string", "hw.memsize", "sysctl.proc_translated")
    } if on_mac else {}
    disk = shutil.disk_usage(Path.cwd())
    battery = psutil.sensors_battery()
    host_arch = _command("uname", "-m")
    process_arch = platform.machine()
    return {
        "sw_vers": _command("/usr/bin/sw_vers") if on_mac else None,
        "uname_m": host_arch,
        "sysctl": sysctl,
        "cpu_logical": psutil.cpu_count(),
        "cpu_physical": psutil.cpu_count(logical=False),
        "physical_memory_bytes": psutil.virtual_memory().total,
        "free_disk_bytes": disk.free,
        "power_source": _command("/usr/bin/pmset", "-g", "ps").splitlines()[0] if on_mac
        else ("AC power" if battery.power_plugged else "battery") if battery else None,
        "load_average_1_5_15": os.getloadavg(),
        "system_cpu_percent": psutil.cpu_percent(interval=0.1),
        "python": {
            "executable": sys.executable,
            "version": platform.python_version(),
            "architecture": process_arch,
            "native_arm64": process_arch == host_arch == "arm64"
            and sysctl.get("sysctl.proc_translated") != "1",
        },
        "versions": versions,
        "numpy_show_config": numpy_config.getvalue(),
        "scipy_configuration": scipy.show_config(mode="dicts"),
        "thread_environment": {key: os.environ.get(key) for key in _THREAD_ENV},
        "threadpool_info_at_limit_one": pools,
        "imports": imports,
        "official_baseline": baseline,
    }


def write_json(path: Path, payload) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    written = 0
    with NamedTemporaryFile(dir=path.parent, delete=False) as pending:
        temporary = Path(pending.name)
        try:
            written += pending.write(content)
            pending.close()
            if path.exists():
                previous = path.read_bytes()
                if previous == content:
                    return written
                history = path.parent / "evidence_history"
                history.mkdir(exist_ok=True)
                archive = history / f"{path.stem}.{sha256(previous).hexdigest()}{path.suffix}"
                try:
                    with archive.open("xb") as preserved:
                        written += preserved.write(previous)
                except FileExistsError:
                    if archive.read_bytes() != previous:
                        raise
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return written


def _safe_archive_member(member):
    name = member.filename
    path = PurePosixPath(name)
    mode = stat.S_IFMT(member.external_attr >> 16)
    return (
        not path.is_absolute()
        and all(part not in ("", ".", "..") for part in name.removesuffix("/").split("/"))
        and "\\" not in name
        and ":" not in name
        and mode in (0, stat.S_IFREG, stat.S_IFDIR)
    )


def verify_inputs(input_dir: Path, work_dir: Path, accounting: dict) -> dict:
    """Verify the committed source bytes and extract only the selected ZIP members."""
    manifest = json.loads((input_dir / "manifest.json").read_text())
    for name, details in manifest["files"].items():
        content = (input_dir / name).read_bytes()
        if sha256(content).hexdigest() != details["sha256"]:
            raise ValueError(f"input checksum mismatch: {name}")
        accounting["input_sizes"][name] = len(content)

    pdf_name = "revisable_memory_research.pdf"
    with ZipFile(input_dir / "revisable_memory_research.zip") as archive:
        names = archive.namelist()
        if len(set(names)) != len(names) or not all(map(_safe_archive_member, archive.infolist())):
            raise ValueError("unsafe or duplicate ZIP path")
        members = manifest["verifier_members"]
        embedded_pdf = manifest["embedded_pdf"]
        if not set([embedded_pdf, *members]).issubset(names):
            raise ValueError("ZIP is missing the embedded PDF or verifier files")
        if archive.testzip() is not None:
            raise ValueError("ZIP failed its CRC check")
        if sha256(archive.read(embedded_pdf)).hexdigest() != manifest["files"][pdf_name]["sha256"]:
            raise ValueError("embedded PDF differs from the standalone PDF")
        extracted = {}
        for name in members:
            target = work_dir / name
            if not target.resolve().is_relative_to(work_dir.resolve()):
                raise ValueError(f"ZIP destination escapes the work directory: {name}")
            content = archive.read(name)
            if target.is_file() and target.read_bytes() != content:
                raise FileExistsError(f"existing verifier copy has changed: {target}")
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                accounting["bytes_written"] += target.write_bytes(content)
            extracted[name] = sha256(content).hexdigest()
    manifest["extracted_sha256"] = extracted
    return manifest


def smoke(config_path: Path, namespace: str, results_dir: Path = Path("results")) -> dict:
    """Check preserved inputs, tiny generators and the official path interface."""
    with record_job("0", "smoke", ledger_path=results_dir / "budget_ledger.jsonl") as job:
        import numpy as np
        from threadpoolctl import threadpool_limits

        from .exact import C4_STATES, generator, refresh_generator
        from .external import official_score
        from .models import C4

        config_path = Path(config_path)
        config_bytes = config_path.read_bytes()
        json.loads(config_bytes)
        job["input_sizes"]["config_bytes"] = len(config_bytes)
        inputs = verify_inputs(config_path.parent / "inputs", results_dir / "source_work", job)
        pi = np.full(6, 1 / 6)
        q = generator(C4, (1, 1, 1, 1), C4_STATES)
        q0 = refresh_generator(pi, 3)
        np.testing.assert_array_equal(q.sum(axis=1), 0)
        np.testing.assert_allclose(pi @ q, 0, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(q0[~np.eye(6, dtype=bool)], 0.5)
        np.testing.assert_array_equal(q0.diagonal(), -2.5)
        try:
            version = metadata.version("irreversibility")
            if version != "1.4.0":
                raise ValueError(f"official baseline requires irreversibility 1.4.0, installed {version}")
            with threadpool_limits(limits=1):
                start = perf_counter()
                job["scored_datasets"] += 1
                single = official_score([np.array([0, 1])])
                job["scored_datasets"] += 1
                cycle = official_score([np.array([0, 1]), np.array([1, 2]), np.array([2, 0])])
                baseline = {"version": version, "single_score": single, "cycle_score": cycle,
                            "seconds": perf_counter() - start}
                if single != 0 or not isclose(cycle, 6 * log(2), rel_tol=1e-12):
                    raise ValueError("official detailed-balance scores differ from the analytic anchors")
        except (ImportError, ValueError) as exc:
            job["outcome"] = "blocked"
            baseline = {"error": str(exc)}
        job["namespace"] = namespace
        result = {
            "namespace": namespace,
            "outcome": job["outcome"],
            "config_sha256": sha256(config_bytes).hexdigest(),
            "inputs": inputs,
            "c4": {"state_masks": C4_STATES, "pi": pi.tolist(), "q": q.tolist(), "q0": q0.tolist()},
            "official_baseline": baseline,
        }
        job["bytes_written"] += write_json(results_dir / "smoke.json", result)
        return result


def main(argv=None) -> int:
    for key in _THREAD_ENV:
        os.environ.setdefault(key, "1")

    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    inspect = subparsers.add_parser("inspect", help="record host and dependency details")
    inspect.add_argument("--out", type=Path, required=True)
    check = subparsers.add_parser("smoke", help="run the Stage 0 feasibility checks")
    check.add_argument("--config", type=Path, required=True)
    check.add_argument("--namespace", choices=("development",), required=True)
    verify = subparsers.add_parser("verify", help="verify the models, source, sampler and inference")
    verify.add_argument("--config", type=Path, required=True)
    verify.add_argument("--out", type=Path, required=True)
    calibration = subparsers.add_parser("calibrate", help="measure complete runs and select a feasible protocol")
    calibration.add_argument("--config", type=Path, required=True)
    pilot_check = subparsers.add_parser("pilot", help="run the predeclared mechanism pilot")
    pilot_check.add_argument("--config", type=Path, required=True)
    pilot_check.add_argument("--namespace", choices=("development",), required=True)
    freeze = subparsers.add_parser("freeze", help="record the selected immutable confirmation protocol")
    freeze.add_argument("--config", type=Path, required=True)
    freeze.add_argument("--protocol", choices=("full", "reduced"), required=True)
    run = subparsers.add_parser("run", help="execute a committed confirmation protocol")
    run.add_argument("--protocol", type=Path, required=True)
    run.add_argument("--config", type=Path, default=Path("config.json"))
    run.add_argument("--resume", action="store_true")
    for command, help_text in (
        ("report", "report the evidence from the stages reached"),
        ("reproduce-essentials", "verify the archived evidence and replay the primary fixture"),
    ):
        report = subparsers.add_parser(command, help=help_text)
        report.add_argument("--results", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "inspect":
        with record_job("0", "inspect") as job:
            job["bytes_written"] += write_json(args.out, inspect_host())
        print(args.out)
        return 0
    if args.command == "verify":
        from .inference_validation import record_stage_one, run_inference_validation
        from .sampler_validation import run_sampler_validation
        from .verification import run_verification

        ledger_path = args.config.resolve().parent / "results/budget_ledger.jsonl"
        run_verification(args.config, args.out, ledger_path=ledger_path)
        sampler, reused = run_sampler_validation(args.config, args.out)
        status = "cached" if reused else "passed"
        print(f"Sampler validation {status} ({sampler['draws']:,} endpoint draws)")
        inference, reused = run_inference_validation(args.config, args.out)
        status = "cached" if reused else "passed"
        print(f"Inference validation {status} ({inference['null_tables']:,} conditional tables)")
        checkpoint = inference.get("fixture_checkpoint")
        if checkpoint:
            retained = ledger_path.parent / "correctness" / checkpoint["path"]
            payload = retained.read_bytes()
            if sha256(payload).hexdigest() != checkpoint["sha256"]:
                raise ValueError(f"inference fixture checkpoint digest differs: {retained}")
            destination = args.out / retained.name
            if destination.resolve() != retained:
                with record_job("1", "inference_checkpoint_copy", ledger_path=ledger_path) as job:
                    job["bytes_written"] += write_json(destination, json.loads(payload))
        manifest = record_stage_one(args.config, args.out, ledger_path=ledger_path)
        print(f"Stage 1 decision: {manifest['decision']}")
        print(args.out)
        return 0
    if args.command in ("calibrate", "pilot"):
        from .experiment import calibrate, pilot

        if args.command == "calibrate":
            result = calibrate(args.config)
            name = "calibration"
        else:
            result = pilot(args.config, args.namespace)
            name = "pilot"
        print(f"Stage {result['stage']} decision: {result['decision']} "
              f"(protocol: {result['selected_protocol']})")
        print(args.config.resolve().parent / "results/correctness" / f"{name}.json")
        return int(result["decision"] in ("stop", "blocked"))
    if args.command == "freeze":
        from .experiment import freeze_protocol

        result = freeze_protocol(args.config, args.protocol)
        payload = result["payload"]
        print(args.config.resolve().parent / "protocol_frozen.json")
        print(f"Protocol {result['protocol_sha256']} ({payload['selected_protocol']})")
        print(f"Null family {len(payload['null_alarm_family'])}, {payload['targets']['datasets']} datasets, "
              f"{payload['targets']['method_rows']} method rows")
        print("Verified gates " + " ".join(
            f"{name}={gate['decision_attempt_id']}" for name, gate in payload["gates"].items()
        ))
        return 0
    if args.command == "run":
        from .experiment import run_matrix

        digest = json.loads(args.protocol.read_bytes())["protocol_sha256"]
        results = args.config.resolve().parent / "results"
        result = run_matrix(args.config, digest, results, resume=args.resume, protocol_path=args.protocol)
        print(f"Confirmation {result['status']} {result['counts']}")
        if result["stop_reason"]:
            print(result["stop_reason"])
        print(results / "runs" / digest / "run_manifest.json")
        return int(result["status"] != "complete")
    if args.command in ("report", "reproduce-essentials"):
        from .report import build_report, reproduce_essentials

        action = build_report if args.command == "report" else reproduce_essentials
        result = action(args.results)
        print(json.dumps(result, sort_keys=True, default=str))
        return int(args.command == "reproduce-essentials" and result.get("outcome") in {"failed", "blocked", "invalid"})
    result = smoke(args.config, args.namespace)
    print(f"Stage 0 smoke {result['outcome']}: {result['official_baseline']}")
    return 0 if result["outcome"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
