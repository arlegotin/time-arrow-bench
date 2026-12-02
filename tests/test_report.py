import csv
import hashlib
import json

import numpy as np
import pytest

from time_arrow_challenge import report


@pytest.mark.parametrize(("rejections", "expected"), [
    (172, "supported"), (171, "unresolved"), (148, "contradicted"),
])
def test_primary_verdict_uses_pointwise_wilson(rejections, expected):
    assert report.verdict(rejections, 200) == expected


def test_primary_gross_screen_flags_failure_independently_of_family():
    acceptable = report.null_assessment(28, 400, 400, 101, primary_null=True)
    borderline = report.null_assessment(29, 400, 400, 101, primary_null=True)
    assert acceptable["gross_screen"] == "passed"
    assert borderline["gross_screen"] == "failed"
    assert borderline["family_alarm"] is False
    assert borderline["calibration"] == "diagnosis_required"


def test_partial_results_keep_failure_and_missing_in_operational_denominators():
    results = [{"status": "passed", "rejected": index < 2} for index in range(7)]
    results.extend([{"status": "timeout"}, {"status": "failed"}])
    row = report.summarize_cell(results, 10)
    assert (row["valid"], row["failed"], row["unstarted"]) == (7, 2, 1)
    assert row["status"] == "incomplete"
    assert row["valid_rate"] == pytest.approx(2 / 7)
    assert row["operational_rate"] == pytest.approx(2 / 10)
    assert row["failure_rate"] == pytest.approx(2 / 10)
    null = report.null_assessment(2, 7, 10, 101)
    assert (null["possible_low"], null["possible_high"]) == (0.2, 0.5)
    assert null["calibration"] == "incomplete"


@pytest.mark.parametrize(("results", "status"), [
    ([], "unstarted"), ([{"status": "timeout"}], "failed"),
])
def test_empty_valid_cells_do_not_display_interval_or_valid_rate(results, status):
    row = report.summarize_cell(results, 3)
    assert row["status"] == status
    assert row["valid_rate"] is row["wilson_low"] is row["wilson_high"] is None
    assert row["operational_rate"] == 0


def test_analytic_only_report_and_replay_write_no_empirical_evidence(tmp_path):
    result = report.build_report(tmp_path)
    assert result["outcome"] == "analytic_only"
    assert (tmp_path / "REPORT.md").is_file()
    assert not (tmp_path / "figures").exists()
    replay = report.reproduce_essentials(tmp_path)
    assert replay["outcome"] == "passed"
    assert replay["scope"] == "analytic_only"
    assert replay["fixtures"] == {}
    analytic = json.loads((tmp_path / "tables/analytic.json").read_text())
    assert analytic["reference"]["full_reversal_tv"] == pytest.approx(9 / 64)
    assert analytic["late"]["power_upper"]["2048"] == pytest.approx(0.19549, abs=5e-6)
    ledger = [json.loads(line) for line in (tmp_path / "budget_ledger.jsonl").read_text().splitlines()]
    assert all(not entry.get("scored_datasets") and not entry.get("null_tables") for entry in ledger)


@pytest.mark.parametrize("available_dsp", (False, True))
def test_partial_archived_run_keeps_failed_methods_and_fixture_availability_explicit(tmp_path, available_dsp):
    def canonical(value):
        return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()

    def file_entry(path, content):
        path.write_bytes(content)
        return {"sha256": hashlib.sha256(content).hexdigest(), "path": path.name}

    reference = ["c4_unit", "dsp", "independent", "reference", 512]
    key_names = ("graph_id", "process", "design", "lag_id", "pairs")
    cells = [
        dict(zip(key_names, key)) | {"key": key, "repeats": 3, "lag": 0.28768207245178085, "cutoff": 0.05}
        for key in (reference, ["c4_unit", "refresh", "independent", "reference", 512])
    ]
    dataset_cell = {name: cells[0][name] for name in (*key_names, "repeats")}
    payload = {
        "cells": cells, "methods": {"overlap": "1", "bowker": "1"},
        "selected_protocol": "reduced",
        "null_alarm_family": [{"cell": cells[1]["key"], "method": "overlap", "planned": 3}],
        "release_fixtures": {
            "dsp": {"dataset_id": "test-0" if available_dsp else "dsp-repeat-0", "repeat_id": 0},
            "refresh": {"dataset_id": "refresh-repeat-0", "repeat_id": 0},
        },
    }
    digest = hashlib.sha256(canonical(payload)).hexdigest()
    version = tmp_path / "protocol_versions"
    version.mkdir()
    (version / f"{digest}.json").write_bytes(canonical({"protocol_sha256": digest, "payload": payload}))
    datasets = [
        {"dataset_id": f"test-{index}", "cell": dataset_cell, "status": "passed", "repeat_id": index}
        for index in range(2)
    ]
    if available_dsp:
        fixture = tmp_path / "raw/dsp-repeat-0"
        fixture.mkdir(parents=True)
        payload_file = file_entry(fixture / "observations.npz", b"fixture observations")
        (fixture / "manifest.json").write_bytes(canonical({"dataset_id": "test-0"}))
        datasets[0].update(artifact_dir="raw/dsp-repeat-0", artifacts={"observations.npz": payload_file["sha256"]})
    metrics = [
        {"dataset_id": dataset["dataset_id"], "cell": dataset_cell, "repeat_id": dataset["repeat_id"],
         "method_result": {"method": method, "status": status, **fields}}
        for dataset in datasets
        for method, status, fields in [
            ("overlap", "passed", {"p": 0.025, "rejected": True, "signed_mean": -0.07}),
            ("bowker", "failed", {}),
        ]
    ]
    run = tmp_path / "runs" / digest
    run.mkdir(parents=True)
    files = {f"{name}.jsonl": file_entry(run / f"{name}.jsonl", b"".join(map(canonical, rows)))
             for name, rows in {"datasets": datasets, "metrics": metrics, "failures": [], "missing": []}.items()}
    (run / "run_manifest.json").write_bytes(canonical({"protocol_sha256": digest, "files": files}))

    result = report.build_report(tmp_path)
    assert result["outcome"] == "inconclusive"
    with (tmp_path / "tables/operating_points.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert {row["status"] for row in rows} >= {"incomplete", "failed", "unstarted"}
    assert all(not row["wilson_low"] for row in rows if row["valid"] == "0")
    assert all(row["target_verdict"] != "supported" for row in rows)
    markdown = (tmp_path / "REPORT.md").read_text()
    assert "two fixture null streams" not in markdown
    assert "unavailable for replay" in markdown and "refresh" in markdown
    if available_dsp:
        assert "[DSP](fixtures/dsp/manifest.json)" in markdown
        assert (tmp_path / "fixtures/dsp/observations.npz").is_file()
    else:
        assert "without drawing fixture null tables" in markdown
        assert not (tmp_path / "fixtures").exists()


def test_unstarted_optional_null_does_not_invalidate_complete_primary_pair(tmp_path):
    keys = [report.PRIMARY, report.PRIMARY_NULL, ("c4_unit", "refresh", "independent", "short", 128)]
    cells = [
        dict(zip(report.CELL_FIELDS, key, strict=True))
        | {"repeats": repeats, "lag": lag, "cutoff": .05}
        for key, repeats, lag in zip(keys, (200, 400, 200), (.28768207245178085, .28768207245178085, .02),
                                     strict=True)
    ]
    metrics = [
        {"cell": cell, "repeat_id": repeat,
         "method_result": {"method": "overlap", "status": "passed", "rejected": rejected}}
        for cell, rejected in zip(cells[:2], (True, False), strict=True)
        for repeat in range(cell["repeats"])
    ]
    protocol = {"cells": cells, "methods": {"overlap": "1"},
                "null_alarm_family": [{"cell": key, "method": "overlap", "planned": cell["repeats"]}
                                      for key, cell in zip(keys[1:], cells[1:], strict=True)]}
    archive = report.Archive(tmp_path, protocol, None, None, None, {}, {"metrics": metrics}, {}, [])
    analytic = {"reference": {"overlap_power": {"512": .995}}}

    operating, nulls = report._derived_rows(archive, analytic)
    assert operating[0]["target_verdict"] == "supported"
    assert nulls[1]["calibration"] == "incomplete"


@pytest.mark.parametrize(("evidence_path", "evidence", "gate", "outcome", "reason"), [
    ("smoke.json",
     {"outcome": "blocked", "official_baseline": {"error": "official DetBalance unavailable"}},
     "Stage 0 feasibility", "inconclusive", "official DetBalance unavailable"),
    ("correctness/sampler_validation.json",
     {"outcome": "failed", "error": "independent endpoint support check failed"},
     "Stage 1 sampler validation", "inconclusive", "independent endpoint support check failed"),
    ("correctness/calibration.json",
     {"stage": "2", "decision": "stop", "failure_reason": None, "forecasts": {
         "full": {"fits": False, "blocks": ["stage 4 elapsed_seconds budget exhausted"]},
         "reduced": {"fits": False, "blocks": ["project/raw storage or volume headroom"]},
     }},
     "Stage 2 resource calibration", "practical_infeasibility", "project/raw storage or volume headroom"),
])
def test_pre_freeze_report_preserves_the_recorded_stop(tmp_path, evidence_path, evidence, gate, outcome, reason):
    path = tmp_path / evidence_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(evidence))
    result = report.build_report(tmp_path)
    assert result["outcome"] == outcome
    markdown = (tmp_path / "REPORT.md").read_text()
    assert gate in markdown
    assert reason in markdown
    assert f"]({evidence_path})" in markdown
    assert not (tmp_path / "figures").exists()


def test_pre_freeze_replay_audits_archived_development_counts_without_scores(tmp_path):
    folder = tmp_path / "raw/development-attempt"
    folder.mkdir(parents=True)
    observations = folder / "observations.npz"
    np.savez(observations, starts=[1, 2], ends=[2, 1], ids=[0, 1], channel_order=[0, 1],
             start_times=[0., 0.], end_times=[.2, .2], alphabet=[1, 2], counts=[[0, 1], [1, 0]])
    digest = hashlib.sha256(observations.read_bytes()).hexdigest()
    manifest = {
        "attempt_id": "development-attempt", "artifact_dir": "raw/development-attempt", "status": "passed",
        "cell": {"pairs": 2, "design": "independent"}, "within_window_transitions": 2,
        "channel_order": [0, 1], "observed_alphabet_size": 2, "tau": .2,
        "data_sha256": digest, "artifacts": {"observations.npz": digest},
    }
    (folder / "manifest.json").write_text(json.dumps(manifest))
    ledger_path = tmp_path / "budget_ledger.jsonl"
    ledger_path.write_text(json.dumps({"attempt_id": "development-attempt", "stage": "2", "outcome": "passed"}) + "\n")

    report.build_report(tmp_path)
    record = report.reproduce_essentials(tmp_path)
    assert record["outcome"] == "passed"
    assert record["audit_counts"]["other_count_tables"] == 1
    assert record["fixtures"] == {}
    assert all(not json.loads(line).get("scored_datasets") for line in ledger_path.read_text().splitlines())
    observations.write_bytes(b"corrupt")
    failed = report.reproduce_essentials(tmp_path)
    assert failed["outcome"] == "failed"
    assert "SHA-256" in failed["error"]


def test_reduced_protocol_accepts_the_frozen_calibration_and_pilot_gates(tmp_path):
    gates = {}
    for name, decision in (("correctness", "continue"), ("calibration", "reduced_protocol"),
                           ("pilot", "reduced_protocol"), ("effective_calibration", "bounded_repair")):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({"decision": decision}))
        gates[name] = {"path": f"results/{path.name}", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    payload = {"selected_protocol": "reduced", "gates": gates}
    digest = hashlib.sha256((json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode()).hexdigest()
    version = tmp_path / "protocol_versions"
    version.mkdir()
    (version / f"{digest}.json").write_text(json.dumps({"protocol_sha256": digest, "payload": payload}))

    assert report._archive(tmp_path).unavailable_gates == []


def test_pre_freeze_report_preserves_following_ledger_failure_after_a_sampled_gate(tmp_path):
    sampler = tmp_path / "correctness/sampler_validation.json"
    sampler.parent.mkdir()
    sampler.write_text(json.dumps({"outcome": "passed"}))
    ledger_record = {"attempt_id": "unresolved", "stage": "1", "job_id": "inference_validation",
                     "outcome": "failed", "error": "conditional orientation check aborted before publication"}
    (tmp_path / "budget_ledger.jsonl").write_text(json.dumps(ledger_record) + "\n")

    assert report.build_report(tmp_path)["outcome"] == "inconclusive"
    assert ledger_record["error"] in (tmp_path / "REPORT.md").read_text()


def test_frozen_without_run_replay_still_verifies_frozen_source_hashes(tmp_path):
    source = tmp_path / "locked-source.json"
    source.write_text("{}\n")
    payload = {"selected_protocol": "reduced", "cells": [], "source_hashes": {
        "results/locked-source.json": hashlib.sha256(source.read_bytes()).hexdigest(),
    }}
    digest = hashlib.sha256((json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode()).hexdigest()
    version = tmp_path / "protocol_versions"
    version.mkdir()
    (version / f"{digest}.json").write_text(json.dumps({"protocol_sha256": digest, "payload": payload}))

    report.build_report(tmp_path)
    verified = report.reproduce_essentials(tmp_path)
    assert verified["scope"] == "frozen_without_run"
    assert verified["audit_counts"]["source_hashes"] == 1
    source.write_text('{"changed": true}\n')
    failed = report.reproduce_essentials(tmp_path)
    assert failed["outcome"] == "failed"
    assert "locked-source.json" in failed["error"]


@pytest.mark.parametrize("reference", ("ledger", "gate", "gate_attempt_id"))
def test_replay_detects_missing_development_directory_named_in_evidence(tmp_path, reference):
    historical_test_reservation = {"attempt_id": "pytest", "stage": "2", "outcome": "passed"}
    attempt = {"attempt_id": "dev-attempt", "artifact_dir": "raw/dev-attempt"}
    entries = [historical_test_reservation]
    if reference == "ledger":
        entries.append(attempt | {"stage": "2", "outcome": "passed"})
    else:
        gate = tmp_path / "correctness/calibration.json"
        gate.parent.mkdir()
        reference_data = ({"end_to_end": [attempt]} if reference == "gate"
                          else {"attempt_ids": [attempt["attempt_id"]]})
        gate.write_text(json.dumps({"decision": "continue", **reference_data}))
    ledger = tmp_path / "budget_ledger.jsonl"
    ledger.write_text("".join(json.dumps(entry) + "\n" for entry in entries))

    report.build_report(tmp_path)
    result = report.reproduce_essentials(tmp_path)
    assert result["outcome"] == "failed"
    assert "raw/dev-attempt/manifest.json" in result["error"]
    assert "raw/pytest/manifest.json" not in result["error"]
