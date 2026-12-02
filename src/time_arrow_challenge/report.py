"""Stage 5 summaries backed by the frozen manifest and archived decisions."""

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from importlib.metadata import distribution
from math import sqrt
from pathlib import Path
from statistics import median, NormalDist
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4
import json

import numpy as np
from scipy.stats import binom

from .exact import (count_generator, exact_joint, joint_kl, late_bound, overlap_power,
                    overlap_scores, pair_projection, project_table, total_variation)
from .experiment import BudgetLedger, COUNTERS, _digest, _file_hash, _json_bytes
from .models import benchmark_graphs
from .simulate import REFERENCE_LAG

CELL_FIELDS = ("graph_id", "process", "design", "lag_id", "pairs")
PRIMARY = ("c4_unit", "dsp", "independent", "reference", 512)
PRIMARY_NULL = ("c4_unit", "refresh", "independent", "reference", 512)
LATE = ("c4_unit", "dsp", "independent", "late", 2048)
METHOD_LABELS = {
    "detailed_balance": "Detailed balance (irreversibility 1.4.0)",
    "bowker": "Conditional Bowker",
    "overlap": "Overlap witness",
    "two_bit": "Restricted two-bit",
    "count_bowker": "Count-only Bowker",
}
OBSERVED_FIELDS = ("graph_id", "process", "design", "lag_id", "pairs", "method")
GATE_DECISIONS = {
    "correctness": {"continue"},
    "calibration": {"continue", "reduced_protocol"},
    "effective_calibration": {"bounded_repair"},
    "pilot": {"continue", "reduced_protocol"},
}


def wilson(k, n):
    """Two-sided 95% Wilson interval for the valid dataset denominator."""
    if not 0 <= k <= n:
        raise ValueError("invalid number of detections")
    if n == 0:
        return None, None
    z = NormalDist().inv_cdf(0.975)
    rate = k / n
    scale = 1 + z**2 / n
    mid = (rate + z**2 / (2 * n)) / scale
    radius = z * sqrt(rate * (1 - rate) / n + z**2 / (4 * n**2)) / scale
    return (0. if k == 0 else mid - radius, 1. if k == n else mid + radius)


def verdict(k: int, n: int, *, target: float = .80) -> str:
    low, high = wilson(k, n)
    if low is not None and low >= target:
        return "supported"
    if high is not None and high < target:
        return "contradicted"
    return "unresolved"


def summarize_cell(results, planned, *, expected_sign=0):
    """Keep empirical validity, delivery and direction as distinct counts."""
    results = list(results)
    if planned <= 0 or len(results) > planned:
        raise ValueError("method rows exceed the planned datasets or plan is empty")
    valid = [row for row in results if row["status"] == "passed"]
    n = len(valid)
    k = sum(row["rejected"] for row in valid)
    failed = len(results) - n
    unstarted = planned - len(results)
    low, high = wilson(k, n)
    signed = [row for row in valid if row.get("signed_mean") is not None]
    correct_sign = sum(row["signed_mean"] * expected_sign > 0 for row in signed) if expected_sign else None
    return {
        "planned": planned, "valid": n, "rejections": k, "failed": failed, "unstarted": unstarted,
        "failure_reasons": dict(sorted(Counter(
            row.get("failure_reason") or row["status"] for row in results if row["status"] != "passed"
        ).items())),
        "status": ("unstarted" if not results else "failed" if not n else
                   "incomplete" if n < planned else "complete"),
        "valid_rate": k / n if n else None, "wilson_low": low, "wilson_high": high,
        "operational_rate": k / planned, "failure_rate": failed / planned,
        "mean_signed_overlap": sum(row["signed_mean"] for row in signed) / len(signed) if signed else None,
        "direction_defined": bool(expected_sign),
        "sign_evaluable": len(signed) if expected_sign else None,
        "correct_sign": correct_sign,
        "sign_accuracy": correct_sign / len(signed) if expected_sign and signed else None,
        "zero_sign": sum(row["signed_mean"] == 0 for row in signed) if expected_sign else None,
        "wrong_sign_rejections": sum(row["rejected"] and row["signed_mean"] * expected_sign < 0
                                     for row in signed) if expected_sign else None,
    }


def null_assessment(k, valid, planned, family_size, *, primary_null=False, alpha=.05, family_alpha=.01,
                    gross_limit=.10):
    if not 0 <= k <= valid <= planned or planned <= 0 or family_size <= 0:
        raise ValueError("invalid null-calibration denominators")
    low, high = wilson(k, valid)
    tail = float(binom.sf(k - 1, valid, alpha)) if valid else None
    threshold = family_alpha / family_size
    alarm = tail is not None and tail < threshold
    complete = valid == planned
    gross = None
    if primary_null:
        gross = "incomplete" if not complete else "passed" if high <= gross_limit else "failed"
    needs_diagnosis = alarm or gross == "failed"
    return {
        "possible_low": k / planned, "possible_high": (k + planned - valid) / planned,
        "binomial_tail": tail, "family_threshold": threshold, "family_alarm": alarm,
        "assessment_complete": complete, "gross_screen": gross,
        "wilson_low": low, "wilson_high": high,
        "calibration": ("diagnosis_required" if needs_diagnosis else
                        "incomplete" if not complete else "no_alarm"),
        "diagnosis": ("Inspect RNG, support, calibration and validity using the archived attempts. "
                      "Treat this estimate as qualified until resolved." if needs_diagnosis else None),
    }


def _cell_key(cell):
    return tuple(cell[field] for field in CELL_FIELDS)


def _read_json(path):
    return json.loads(path.read_bytes())


def _checked_file(path, digest):
    if not path.is_file() or _file_hash(path) != digest:
        raise ValueError(f"missing or incorrect SHA-256 for {path}")
    return path


def _member(directory, relative):
    path = (directory / relative).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise ValueError(f"path outside evidence directory: {relative}")
    return path


def _read_lines(path):
    with path.open() as file:
        return [json.loads(line) for line in file]


@dataclass
class Archive:
    results: Path
    protocol: dict
    protocol_sha256: str | None
    envelope_path: Path | None
    run_path: Path | None
    run: dict
    snapshots: dict
    gates: dict
    unavailable_gates: list


def _archive(results):
    """Resolve the current manifest or a single archived manifest in a moved release."""
    path = results.parent / "protocol_frozen.json"
    if not path.is_file():
        versions = sorted((results / "protocol_versions").glob("*.json"))
        if len(versions) > 1:
            raise ValueError("multiple archived protocols require a top-level protocol_frozen.json")
        path = versions[0] if versions else None
    if path is None:
        return Archive(results, {}, None, None, None, {}, {}, {}, [])
    envelope = _read_json(path)
    protocol, digest = envelope["payload"], envelope["protocol_sha256"]
    if _digest(_json_bytes(protocol)) != digest:
        raise ValueError("frozen protocol identity does not match the payload")
    version = results / "protocol_versions" / f"{digest}.json"
    if version.is_file():
        _checked_file(version, _file_hash(path))
    run_path = results / "runs" / digest / "run_manifest.json"
    run = _read_json(run_path) if run_path.is_file() else {}
    if run and run["protocol_sha256"] != digest:
        raise ValueError("run manifest belongs to a different protocol")
    snapshots = {}
    if run:
        for name in ("datasets", "metrics", "failures", "missing"):
            ref = run["files"][f"{name}.jsonl"]
            file = _checked_file(_member(run_path.parent, ref["path"]), ref["sha256"])
            snapshots[name] = _read_lines(file)
    gates = {}
    unavailable = set(GATE_DECISIONS)
    for name, ref in protocol.get("gates", {}).items():
        gate_path = _evidence_path(results, ref["path"])
        if gate_path.is_file():
            gates[name] = _read_json(_checked_file(gate_path, ref["sha256"]))
            decision_valid = (gates[name].get("decision") in GATE_DECISIONS.get(name, set())
                              and not gates[name].get("failure_reason"))
            if decision_valid:
                unavailable.discard(name)
    return Archive(results, protocol, digest, path, run_path if run else None, run, snapshots, gates,
                   sorted(unavailable))


def _evidence_path(results, relative):
    path = Path(relative)
    return (_member(results, Path(*path.parts[1:])) if path.parts[0] == "results"
            else _member(results.parent, path))


def _analytic(alpha=.05, allowance=1e-10):
    """Rebuild finite observation laws with the small exact generator."""
    graph, rates = benchmark_graphs()["c4_unit"]
    powers = []
    data = {}
    theory = {}
    for lag_id, lag in (("short", .02), ("reference", REFERENCE_LAG), ("late", 2.)):
        states, pi, q, f = exact_joint(graph, rates, lag, "dsp")
        _, pi0, q0, f0 = exact_joint(graph, rates, lag, "refresh")
        weights = overlap_scores(states)
        minus, plus = (float(f[weights == sign].sum()) for sign in (-1, 1))
        mass = minus + plus
        bias = minus / mass
        for pairs in sorted(set(range(32, 2049, 32)) | {128, 512, 2048}):
            powers.append({"lag_id": lag_id, "lag": lag, "pairs": pairs,
                           "overlap_power": overlap_power(pairs, mass, bias, alpha),
                           "late_power_upper": late_bound(f, f0, pairs, alpha) if lag_id == "late" else None})
        h, tv3, tv4 = pair_projection(states, f, 0, 2)
        data[lag_id] = {
            "lag": lag, "overlap_mean": float((f * weights).sum()), "cubic": h,
            "three_bit_tv": tv3, "four_bit_tv": tv4,
            "full_reversal_tv": total_variation(f, f.T), "refresh_kl_nats": joint_kl(f, f0),
            "minus": minus, "plus": plus, "nonzero_probability": mass, "negative_given_nonzero": bias,
            "overlap_power": {str(m): overlap_power(m, mass, bias, alpha) for m in (128, 256, 512, 2048)},
        }
        theory[lag_id] = f, f0
        if lag_id == "reference":
            data[lag_id].update(states=list(states), stationary=pi.tolist(),
                                refresh_stationary=pi0.tolist(), dsp_generator=q.tolist(),
                                refresh_generator=q0.tolist(), dsp_joint=f.tolist(), refresh_joint=f0.tolist(),
                                dsp_count_generator=count_generator(states, q).tolist(),
                                refresh_count_generator=count_generator(states, q0).tolist())
    f, f0 = theory["late"]
    data["late"].update(power_upper={str(m): late_bound(f, f0, m, alpha) for m in (128, 512, 2048)},
                        numeric_allowance=allowance)
    data["alpha"] = alpha
    return data, powers


def _derived_rows(archive, analytic):
    protocol = archive.protocol
    rules = protocol.get("interpretation", {})
    cells = {_cell_key(cell): cell for cell in protocol.get("cells", [])}
    family = {(tuple(row["cell"]), row["method"]): row["planned"]
              for row in protocol.get("null_alarm_family", [])}
    grouped = defaultdict(list)
    identities = set()
    for entry in archive.snapshots.get("metrics", []):
        key = _cell_key(entry["cell"])
        row = entry["method_result"]
        method = row["method"]
        identity = key, entry["repeat_id"], method
        if (key not in cells or method not in protocol["methods"] or identity in identities
                or not 0 <= entry["repeat_id"] < cells[key]["repeats"]):
            raise ValueError(f"unexpected or duplicate method measurement: {identity}")
        identities.add(identity)
        grouped[key, method].append(row)

    operating, nulls = [], []
    for key, cell in cells.items():
        graph, rates = benchmark_graphs()[cell["graph_id"]]
        states, _, _, joint = exact_joint(graph, rates, cell["lag"], cell["process"])
        expected_mean = float((joint * overlap_scores(states)).sum())
        meta = {field: cell.get(field) for field in (*CELL_FIELDS, "lag", "cutoff", "gap", "horizon",
                                                      "gap_transitions", "bridge_tv_allowance")}
        for method in protocol["methods"]:
            expected_sign = int(np.sign(expected_mean)) if (method == "overlap" and abs(expected_mean) > 1e-12) else 0
            summary = summarize_cell(grouped[key, method], cell["repeats"], expected_sign=expected_sign)
            designated_null = (key, method) in family
            item = meta | {"method": method, "designated_null": designated_null} | summary
            item["analytic_overlap_mean"] = expected_mean if method == "overlap" else None
            if designated_null:
                if family[key, method] != cell["repeats"]:
                    raise ValueError("null-family replication differs from the planned cell")
                assessment = null_assessment(summary["rejections"], summary["valid"], cell["repeats"], len(family),
                                             primary_null=key == PRIMARY_NULL,
                                             alpha=rules.get("null_alpha", .05),
                                             family_alpha=rules.get("familywise_alpha", .01),
                                             gross_limit=rules.get("primary_null_gross_screen_upper", .10))
                nulls.append(item | assessment)
            operating.append(item)

    null_by_method = {row["method"]: row for row in nulls if _cell_key(row) == PRIMARY_NULL}
    diagnosis_methods = {row["method"] for row in nulls if row["calibration"] == "diagnosis_required"}
    for row in operating:
        row.update(target_verdict=None, primary_calibration=None, exact_overlap_power=None,
                   exact_inside_wilson=None, late_power_upper=None, late_bound_consistent=None)
        key, method = _cell_key(row), row["method"]
        if key == PRIMARY and method in rules.get("primary_methods", ("overlap", "bowker", "detailed_balance")):
            control = null_by_method.get(method, {})
            calibration = ("diagnosis_required" if method in diagnosis_methods else
                           "passed" if control.get("gross_screen") == "passed"
                           else "incomplete")
            row["primary_calibration"] = calibration
            row["target_verdict"] = ("qualified" if calibration == "diagnosis_required" else
                                     verdict(row["rejections"], row["valid"],
                                             target=rules.get("power_target", .8))
                                     if row["status"] == "complete" and calibration == "passed"
                                     and not archive.unavailable_gates else "unresolved")
        if key[0:3] == PRIMARY[0:3]:
            if method == "overlap":
                exact = analytic[key[3]]["overlap_power"].get(str(key[4]))
                row["exact_overlap_power"] = exact
                if exact is not None and row["valid"]:
                    row["exact_inside_wilson"] = bool(row["wilson_low"] <= exact <= row["wilson_high"])
            if key[3] == "late":
                bound = analytic["late"]["power_upper"].get(str(key[4]))
                row["late_power_upper"] = bound
                if bound is not None and row["valid"]:
                    row["late_bound_consistent"] = row["wilson_low"] <= bound
    return operating, nulls


def _cost_rows(archive, operating, ledger):
    by_cell = defaultdict(list)
    for dataset in archive.snapshots.get("datasets", []):
        by_cell[_cell_key(dataset["cell"])].append(dataset)
    method_costs = defaultdict(list)
    for entry in archive.snapshots.get("metrics", []):
        row = entry["method_result"]
        if "charged_ns" in row.get("costs", {}):
            method_costs[_cell_key(entry["cell"]), row["method"]].append(row["costs"]["charged_ns"])
    cells = []
    for row in operating:
        key = _cell_key(row)
        values = by_cell[key]
        costs = [value["end_to_end_before_manifest_ns"] for value in values
                 if "end_to_end_before_manifest_ns" in value]
        per_method = method_costs[key, row["method"]]
        cells.append({field: row[field] for field in (*OBSERVED_FIELDS, "planned", "valid", "failed", "unstarted",
                                                       "failure_rate", "failure_reasons")} | {
            "median_dataset_before_manifest_ms": median(costs) / 1e6 if costs else None,
            "max_dataset_before_manifest_ms": max(costs) / 1e6 if costs else None,
            "median_method_charged_ms": median(per_method) / 1e6 if per_method else None,
            "peak_sampled_tree_rss_bytes": max((value.get("peak_tree_rss_bytes", 0) for value in values),
                                               default=None),
        })
    totals = defaultdict(Counter)
    for entry in ledger.entries():
        stage = str(entry.get("stage", "unspecified"))
        for key in COUNTERS:
            if key == "elapsed_seconds" and entry.get("charge", "compute") not in {"compute", "repair"}:
                totals[stage]["noncompute_seconds"] += entry.get(key, 0)
            else:
                totals[stage][key] += entry.get(key, 0)
    stages = [{"stage": stage} | {key: counts[key] for key in (*COUNTERS, "noncompute_seconds")}
              for stage, counts in sorted(totals.items())]
    return cells, stages


def _figure_data(operating, nulls, powers):
    core = [row for row in operating if _cell_key(row)[:3] == PRIMARY[:3]]
    selected = [row for row in operating if _cell_key(row) in {PRIMARY, PRIMARY_NULL, LATE}]
    pick = (*OBSERVED_FIELDS, "status", "rejections", "valid", "planned", "valid_rate",
            "wilson_low", "wilson_high")
    return {
        "core": [{field: row[field] for field in pick} for row in core],
        "nulls": [{field: row[field] for field in (*pick, "family_alarm", "gross_screen")} for row in nulls],
        "comparison": [{field: row[field] for field in pick} for row in selected],
        "theory": powers,
    }


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return path


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        fields = list(rows[0]) if rows else OBSERVED_FIELDS
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value, sort_keys=True) if isinstance(value, dict) else value
                          for key, value in row.items()} for row in rows)
    return path


def _draw_figures(directory, data, target):
    """Render only when the locked run delivered a valid empirical point."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    directory.mkdir(parents=True, exist_ok=True)
    colors = dict(zip(METHOD_LABELS, ("#29639a", "#935982", "#268567", "#a3652d", "#555961"),
                      strict=True))

    def errorbar(ax, row, x, color, *, label=None):
        rate = row["valid_rate"]
        if rate is not None:
            ax.errorbar(x, rate, yerr=[[rate - row["wilson_low"]], [row["wilson_high"] - rate]],
                        color=color, marker="o", markersize=4, capsize=3, linestyle="none", label=label)
        else:
            ax.scatter(x, -.035, marker="x", s=18, color=color, clip_on=False)

    def save(fig, filename):
        path = directory / filename
        fig.savefig(path, dpi=165, facecolor="white", bbox_inches="tight")
        plt.close(fig)
        return path

    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.labelcolor": "#26313c",
                         "axes.grid": True, "grid.alpha": .18, "axes.axisbelow": True}):
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), sharey=True)
        for ax, (lag, title) in zip(axes, (("short", "Lag 0.02"),
                                           ("reference", "Lag log(4/3)"), ("late", "Lag 2")), strict=True):
            theory = [row for row in data["theory"] if row["lag_id"] == lag]
            ax.plot([row["pairs"] for row in theory], [row["overlap_power"] for row in theory],
                    color=colors["overlap"], linestyle="--")
            if lag == "late":
                ax.plot([row["pairs"] for row in theory], [row["late_power_upper"] for row in theory],
                        color="#222222", linestyle="-.")
            rows = {(row["pairs"], row["method"]): row for row in data["core"] if row["lag_id"] == lag}
            for offset, method in enumerate(METHOD_LABELS):
                for pairs in (128, 512, 2048):
                    point = rows.get((pairs, method), {"valid_rate": None})
                    errorbar(ax, point, pairs * (1.09 ** (offset - 2)), colors[method])
            ax.axhline(target, color="#666666", linestyle=":", linewidth=1)
            ax.set(title=title, xscale="log", xlabel="Pairs per dataset", ylim=(-.065, 1.035),
                   xticks=[128, 512, 2048], xticklabels=["128", "512", "2,048"])
        axes[0].set_ylabel("Rejection probability")
        handles = [Line2D([], [], color=colors[key], marker="o", linestyle="none", label=label)
                   for key, label in METHOD_LABELS.items()]
        handles += [Line2D([], [], color=colors["overlap"], linestyle="--", label="Exact overlap power"),
                    Line2D([], [], color="#222222", linestyle="-.", label="Late-lag power bound"),
                    Line2D([], [], color="#666666", linestyle=":", label=f"{target:.0%} target"),
                    Line2D([], [], color="#666666", marker="x", linestyle="none", label="No valid outcome")]
        fig.suptitle("C4 DSP, independent labeled snapshot pairs", x=.09, ha="left", fontsize=14)
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
        fig.subplots_adjust(bottom=.29, top=.82)
        core = save(fig, "c4_power.png")

        fig, ax = plt.subplots(figsize=(11, 4.2))
        for index, row in enumerate(data["nulls"]):
            errorbar(ax, row, index + 1, colors[row["method"]])
        ax.axhline(.05, linestyle="--", color="#222222", label="Nominal 5%")
        title = f"Null family · {len(data['nulls'])} method–cell configurations"
        ax.set(title=title, xlabel="Method–cell index in null_calibration.csv",
               ylabel="Rejection probability")
        ax.legend(handles=[*handles[:5], Line2D([], [], color="#222222", linestyle="--", label="Nominal 5%"),
                           handles[-1]], loc="upper center", bbox_to_anchor=(.5, -.18),
                  frameon=False, ncol=4, fontsize=9)
        null = save(fig, "null_calibration.png")

        fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True)
        for ax, (key, title) in zip(axes, ((PRIMARY, "DSP · 512 · reference"),
                                           (PRIMARY_NULL, "Refresh · 512 · reference"),
                                           (LATE, "DSP · 2,048 · late")), strict=True):
            rows = {row["method"]: row for row in data["comparison"] if _cell_key(row) == key}
            for index, method in enumerate(METHOD_LABELS):
                errorbar(ax, rows.get(method, {"valid_rate": None}), index, colors[method])
            ax.axhline(.05, linestyle=":", color="#555555")
            ax.set(title=title, ylim=(-.065, 1.05), xticks=list(range(5)),
                   xticklabels=["Detailed\nbalance", "Bowker", "Overlap", "Two-bit", "Count"])
            ax.tick_params(axis="x", labelsize=8)
        axes[0].set_ylabel("Rejection probability")
        fig.suptitle("Five configurations on the same scheduled datasets", x=.08, ha="left", fontsize=14)
        fig.subplots_adjust(bottom=.15, top=.80)
        comparison = save(fig, "configurations.png")
    return [core, null, comparison]


def _scientific_files(directory, operating, nulls, analytic, powers, target):
    """Write the numerical evidence rendered by both report entry points."""
    outputs = [_write_json(directory / "tables/analytic.json", analytic)]
    if not operating:
        return outputs, []
    outputs.extend([_write_csv(directory / "tables/operating_points.csv", operating),
                    _write_csv(directory / "tables/null_calibration.csv", nulls)])
    observed = any(row["valid"] for row in operating)
    if not observed:
        return outputs, []
    data = _figure_data(operating, nulls, powers)
    outputs.append(_write_json(directory / "tables/figure_inputs.json", data))
    return outputs, _draw_figures(directory / "figures", data, target)


def _license_metadata(wheels):
    records = {}
    for package, wheel in wheels.items():
        meta = distribution(package).metadata
        records[package] = {
            "version": wheel["version"], "wheel_sha256": wheel["sha256"],
            "wheel_url": wheel["url"], "license_expression": meta.get("License-Expression"),
            "license": meta.get("License"), "license_files": meta.get_all("License-File", []),
            "license_classifiers": [value for value in meta.get_all("Classifier", [])
                                    if value.startswith("License ::")],
        }
    return records


def _rate(row):
    if not row or not row["valid"]:
        return f"— ({row['status'] if row else 'unplanned'})"
    return (f"{row['rejections']}/{row['valid']} "
            f"({row['wilson_low']:.1%}–{row['wilson_high']:.1%})")


def _pre_freeze_gates(archive, ledger):
    """Describe work completed or blocked before a protocol could be frozen."""
    if archive.protocol:
        return []
    checks = [
        ("0", "feasibility", "smoke.json"),
        ("1", "exact oracles", "correctness/oracles.json"),
        ("1", "supplied-source subset", "correctness/source_subset.json"),
        ("1", "sampler validation", "correctness/sampler_validation.json"),
        ("1", "inference validation", "correctness/inference_validation.json"),
        ("1", "correctness", "correctness/manifest.json"),
        ("2", "resource calibration", "correctness/calibration.json"),
        ("2", "worker recheck", "correctness/calibration_worker_recheck.json"),
        ("3", "mechanism pilot", "correctness/pilot.json"),
    ]
    records = []
    for stage, name, filename in checks:
        path = archive.results / filename
        if not path.is_file():
            continue
        evidence = _read_json(path)
        status = evidence.get("decision") or evidence.get("outcome") or "recorded"
        details = [text for text in (evidence.get("failure_reason"), evidence.get("error"),
                                     evidence.get("official_baseline", {}).get("error")) if text]
        if evidence.get("gross_mean_alarms"):
            details.append(f"Overlap pilot disagreed with the analytic expectation in "
                           f"{len(evidence['gross_mean_alarms'])} cells.")
        forecasts = {protocol: data.get("blocks", []) for protocol, data in evidence.get("forecasts", {}).items()
                     if data.get("fits") is False}
        if status in {"stop", "blocked", "reduced_protocol"}:
            for protocol, blocks in forecasts.items():
                details.append(f"The {protocol} forecast exceeded its limits"
                               + (f" for {', '.join(blocks)}." if blocks else "."))
        if evidence.get("selected_protocol"):
            details.append(f"The selected protocol was {evidence['selected_protocol']}.")
        records.append({"stage": stage, "name": name, "status": status, "details": details,
                        "path": filename, "resource_stop": status == "stop" and bool(forecasts)})

    environment = archive.results / "environment.json"
    if environment.is_file():
        host = _read_json(environment)
        details = []
        if host.get("python", {}).get("native_arm64") is False:
            details.append("The recorded host could not establish native Apple arm64 benchmark timing.")
        official = host.get("imports", {}).get("irreversibility.DiscreteMetrics.DetBalance", {})
        if official.get("error") and not any(row["name"] == "feasibility" for row in records):
            details.append(official["error"])
        records.insert(0, {"stage": "0", "name": "environment", "status": "blocked" if details else "recorded",
                           "details": details, "path": environment.name, "resource_stop": False})

    failures = {}
    gate_jobs = {"inspect", "setup", "smoke", "verify_oracles", "verify_source_subset", "sampler_validation",
                 "inference_validation", "stage_1_decision", "stage_2_decision", "stage_3_decision", "worker_startup"}
    for entry in ledger.entries():
        job = entry.get("job_id")
        if job in gate_jobs:
            failures[entry["stage"], job] = entry
    recorded_names = {row["name"] for row in records}
    covered_jobs = {"smoke": "feasibility", "verify_oracles": "exact oracles",
                    "verify_source_subset": "supplied-source subset"}
    completed_stages = {"1": "correctness", "2": "resource calibration", "3": "mechanism pilot"}
    for (stage, job), entry in failures.items():
        status = entry.get("decision") or entry.get("outcome")
        is_covered = (completed_stages.get(stage) in recorded_names
                      or covered_jobs.get(job, job.replace("_", " ")) in recorded_names)
        if not is_covered and status in {"stop", "blocked", "failed", "interrupted"}:
            records.append({"stage": stage, "name": job.replace("_", " "), "status": status,
                            "details": [entry["error"]] if entry.get("error") else [],
                            "path": "budget_ledger.jsonl", "resource_stop": False})
    return sorted(records, key=lambda row: row["stage"])


def _make_markdown(archive, analytic, operating, nulls, stages, ledger, fixtures, pre_freeze):
    protocol = archive.protocol
    rules = protocol.get("interpretation", {})
    primary = {row["method"]: row for row in operating if _cell_key(row) == PRIMARY}
    controls = {row["method"]: row for row in nulls if _cell_key(row) == PRIMARY_NULL}
    names = rules.get("primary_methods", ("overlap", "bowker", "detailed_balance"))
    outcomes = [primary.get(method, {}).get("target_verdict") for method in names]
    got_confirmed = any(row["valid"] for row in operating)
    reference, late = analytic["reference"], analytic["late"]
    lines = ["# Time-arrow challenge", ""]
    if outcomes and all(outcome == "supported" for outcome in outcomes):
        outcome = "supported"
        lines += [
            "The official detailed-balance statistic in `irreversibility==1.4.0`, conditional Bowker "
            "and overlap each met the 80% useful-power target on 512 independent, fully labeled "
            "C4 snapshot pairs at lag `log(4/3)`. The external statistic with the benchmark's "
            "conditional calibration suffices at this operating point.",
            "",
        ]
    elif any(outcome == "qualified" for outcome in outcomes):
        outcome = "inconclusive"
        lines += ["A calibration screen flagged a primary method. Its operating-point verdict remains qualified "
                  "pending diagnosis.", ""]
    elif outcomes and all(outcome == "contradicted" for outcome in outcomes):
        outcome = "contradicted"
        lines += ["Each primary method's upper 95% Wilson endpoint fell below the 80% useful-power target "
                  "at the fixed C4 operating point.", ""]
    elif not archive.protocol and not got_confirmed:
        stopped = pre_freeze and any(row["status"] in {"stop", "blocked", "failed", "interrupted", "running"}
                                     for row in pre_freeze)
        if pre_freeze and pre_freeze[-1]["resource_stop"]:
            outcome = "practical_infeasibility"
            lines += ["Measured resource limits prevented confirmation at the last recorded gate.", ""]
        elif stopped:
            outcome = "inconclusive"
            lines += ["The recorded pre-confirmation gates leave the external comparison unresolved.", ""]
        else:
            outcome = "analytic_only"
        lines += ["The C4 laws and the late-lag power limit were rederived. This directory contains no frozen "
                  "confirmation plan or empirical confirmation evidence.", ""]
    else:
        outcome = "inconclusive"
        lines += ["The available confirmation evidence leaves at least one primary verdict unresolved. "
                  "The method rows below give the separately justified decisions.", ""]
    if primary:
        lines += [
            "## Primary operating point", "",
            "| Method | DSP detections and pointwise 95% Wilson CI | Refresh rejections and CI | Calibration | 80% target |",
            "|---|---:|---:|---|---|",
        ]
        for method in names:
            row = primary.get(method)
            lines.append(f"| {METHOD_LABELS[method]} | {_rate(row)} | {_rate(controls.get(method))} | "
                         f"{row['primary_calibration'].replace('_', ' ') if row else 'unplanned'} | "
                         f"{row['target_verdict'] if row else 'unresolved'} |")
        lines.append("")
        overlap = primary.get("overlap", {})
        if overlap.get("sign_evaluable"):
            lines += [
                f"The exact two-sided overlap-test power is {reference['overlap_power']['512']:.4%}. "
                f"The observed rejection interval {'includes' if overlap['exact_inside_wilson'] else 'excludes'} "
                f"that value. The sign was correct in {overlap['correct_sign']}/{overlap['sign_evaluable']} "
                f"valid datasets, with {overlap['zero_sign']} ties and "
                f"{overlap['wrong_sign_rejections']} wrong-sign rejections. Sign accuracy uses the oracle "
                "direction and is separate from rejecting a two-sided test.",
                "",
            ]
    lines += ["## Observation limits", "",
              "The full-state C4 pair law is asymmetric at the reference lag. Its total variation "
              f"from the reversed pair is {reference['full_reversal_tv']:.6g} (9/64). For opposite vertices "
              f"0 and 2, the three-bit and four-bit TVs are {reference['three_bit_tv']:.6g} (9/128) "
              f"and {reference['four_bit_tv']:.6g} (27/256). The signed overlap mean is "
              f"{reference['overlap_mean']:.9g} (−9/128).", "",
              "The balanced C4 DSP and rate-3 refresh have the same stationary full-snapshot law, the same "
              "isolated two-bit reversal laws at every lag and the same individual coordinate trajectory laws "
              "(two-state rates 1 and 2). The specified restricted two-bit method applies a separate exact "
              "sign test to each pair of channels and Bonferroni combines them. Four-bit and joint-feature "
              "analyses can retain additional information. The C4 count process also has exactly the same "
              "two-state generator in both processes, with rates 1 for 1→2 and 2 for 2→1. Strong lumpability "
              "makes the entire stationary count trajectory reversible. These are projection laws.", "",
              f"At lag 2 the full labeled pair has KL divergence {late['refresh_kl_nats']:.12g} nats "
              "against the matched reversible refresh. For M independent pairs, the testing bound is "
              "`min(1, 0.05 + sqrt(M × KL / 2))`. It gives "
              f"{late['power_upper']['2048']:.4%} at M=2,048, below the useful target even with the full "
              f"observations. The numeric allowance is {late['numeric_allowance']:.0e}. "
              "This bound applies to a test controlling size on the matched refresh at that sampling design.",
              ""]
    if got_confirmed:
        measured = {(tuple(row[field] for field in CELL_FIELDS), row["method"]): row for row in operating}
        lines += [
            "| Method | Reference DSP, M=512 | Late DSP, M=2,048 |",
            "|---|---:|---:|",
        ]
        for method, label in METHOD_LABELS.items():
            lines.append(f"| {label} | {_rate(measured.get((PRIMARY, method)))} | "
                         f"{_rate(measured.get((LATE, method)))} |")
        checks = [row for row in operating if _cell_key(row) == LATE and row["valid"]]
        if checks:
            consistent = sum(row["late_bound_consistent"] for row in checks)
            lines += ["", f"For {consistent}/{len(checks)} late-lag methods the lower Wilson endpoint was "
                      "at or below the upward-rounded analytic power limit. Occasional rejections "
                      "are compatible with low attainable power."]
        overlap_rows = [row for row in operating if row["exact_inside_wilson"] is not None]
        if overlap_rows:
            compatible = sum(row["exact_inside_wilson"] for row in overlap_rows)
            lines += ["", f"The exact overlap probability fell in {compatible}/{len(overlap_rows)} measured "
                      "C4 DSP independent-pair Wilson intervals. Coverage is pointwise."]
            for row in overlap_rows:
                if not row["exact_inside_wilson"]:
                    lines.append(f"At the {row['lag_id']} lag with M={row['pairs']:,}, "
                                 f"{_rate(row)} was observed against exact overlap power "
                                 f"{row['exact_overlap_power']:.2%}.")
        breadth = [row for row in operating if row["graph_id"] != "c4_unit" and row["process"] == "dsp"
                   and row["method"] in {"two_bit", "count_bowker"} and row["valid"]]
        if breadth:
            lines += ["", "| Mechanism control (DSP) | Restricted two-bit | Count-only Bowker |",
                      "|---|---:|---:|"]
            by_graph = defaultdict(dict)
            for row in breadth:
                by_graph[row["graph_id"]][row["method"]] = row
            for graph, methods in by_graph.items():
                lines.append(f"| `{graph}` | {_rate(methods.get('two_bit'))} | "
                             f"{_rate(methods.get('count_bowker'))} |")
            lines += ["",
                      "Balanced K₂,₃ and unit C5 retain the two-bit symmetry. The unit C5 count trajectory "
                      "is reversible by lumpability. For alternating-rate C4 and P3, there are two "
                      "stationary count values, so the two-time count table is symmetric by equality of its "
                      "one-time marginals. Unequal closed-neighborhood rates on P3 and alternating-rate C4 "
                      "restore a two-bit contrast at the fixed tested lag. The measured rates are descriptive, "
                      "with the five methods sharing datasets."]
        lines.append("")
        bridge = [row for row in operating if row["design"] == "sequential" and row["method"] == "detailed_balance"]
        if bridge:
            lines += [
                "## One-trajectory bridge", "",
                "Each dataset uses disjoint retained windows, one stationary start, and M−1 intervening gaps. "
                "A coupling bounds the joint distance to the independent-pair experiment by 0.0001, so the "
                "within-window orientation cutoff is 0.0499 for the nominal 0.05 size bound. The horizon is "
                "`(M−1) × (lag + gap) + lag`; times are in unit-rate interarrival units.", "",
                "| Process | Pairs | Gap | Cutoff | Horizon | Detailed balance and 95% CI |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for row in bridge:
                lines.append(f"| {row['process']} | {row['pairs']:,} | {row['gap']:.6f} | {row['cutoff']:.4f} | "
                             f"{row['horizon']:,.3f} | {_rate(row)} |")
            lines += ["", "The long gaps make acquisition time part of the operating cost. Extending the same "
                      "calibration to overlapping or densely spaced windows would require a separate "
                      "dependence argument.", ""]
    lines += ["## Evidence and calibration", ""]
    if protocol:
        counts = archive.run.get("counts", {})
        if not counts:
            counts = {"planned": sum(cell["repeats"] for cell in protocol.get("cells", [])),
                      "passed": sum(row["status"] == "passed" for row in archive.snapshots.get("datasets", [])),
                      "failed": sum(row["status"] != "passed" for row in archive.snapshots.get("datasets", [])),
                      "method_rows": len(archive.snapshots.get("metrics", []))}
            counts["missing"] = counts["planned"] - counts["passed"] - counts["failed"]
        lines += [
            f"Frozen **{protocol['selected_protocol']}** protocol `{archive.protocol_sha256}` uses "
            f"{len(protocol['cells'])} cells. Confirmation has {counts['passed']:,}/{counts['planned']:,} valid "
            f"datasets, {counts['failed']:,} failed, {counts['missing']:,} missing and "
            f"{counts['method_rows']:,} method rows. The operating table lists every planned cell and its "
            f"replications. B={protocol.get('B', '—')} and chunk size {protocol.get('chunk_size', '—')} are frozen.",
            "",
        ]
        if archive.unavailable_gates:
            lines += ["Required gate evidence unavailable or unresolved: "
                      + ", ".join(archive.unavailable_gates) + ".", ""]
        if archive.run.get("stop_reason"):
            lines += [f"The controller stopped with reason `{archive.run['stop_reason']}`.", ""]
    else:
        lines += ["The analytic reproducer regenerates the C4 generator, stationary law, projected TVs, "
                  "sign-test power and KL testing limit from the graph and rates. These calculations are "
                  "conditional on stationary, independent pairs of complete labeled snapshots.", ""]
    if nulls:
        alarms = sum(row["family_alarm"] for row in nulls)
        incomplete = sum(not row["assessment_complete"] for row in nulls)
        smallest = min((row["binomial_tail"] for row in nulls if row["binomial_tail"] is not None), default=None)
        lines += [
            f"The frozen null family gave {alarms}/{len(nulls)} family alarms, with {incomplete} incomplete "
            f"assessments. The alarm threshold is `binom.sf(k−1, R_valid, 0.05) < {nulls[0]['family_threshold']:.6g}`."
            + (f" The smallest tail was {smallest:.4g}." if smallest is not None else ""),
            "",
            "Primary refresh also uses the separate gross screen of a 95% Wilson upper endpoint ≤10%. "
            "The simulation screens supplement the size argument. Conditional on the unordered pairs, "
            "reversible independent episodes have fair orientations. The omnibus Monte Carlo tests count "
            "ties as extreme and use `(1 + extreme)/(B + 1)`. The exact sign and Bonferroni tests have "
            "discrete p-values.",
            "",
            "Wilson intervals and valid rates use completed valid datasets. Operational detection divides "
            "by all planned datasets. Null tables also give the possible false-alarm range if all "
            "undelivered outcomes were nonrejections or rejections.",
            "",
        ]
        for row in nulls:
            if row["diagnosis"]:
                lines += [f"Calibration diagnosis pending for `{row['method']}` at "
                          f"`{'/'.join(map(str, _cell_key(row)))}`. {row['diagnosis']}", ""]
    if pre_freeze:
        lines += ["### Pre-confirmation gates", ""]
        for gate in pre_freeze:
            detail = " ".join(gate["details"])
            lines.append(f"- Stage {gate['stage']} {gate['name']} — **{gate['status'].replace('_', ' ')}**."
                         f"{' ' + detail if detail else ''} [Recorded evidence]({gate['path']})")
        lines.append("")
    _append_gate_notes(lines, archive)
    _append_resource_notes(lines, archive, stages, ledger)
    if got_confirmed:
        lines += ["## Maintainer replay", ""]
        if fixtures:
            links = ", ".join(f"[{process.upper() if process == 'dsp' else process}](fixtures/{process}/manifest.json)"
                              for process in fixtures)
            lines += [
                f"The compact archive includes {links} at the prespecified repeat 0. Each archived fixture has "
                "512 ordered episodes at lag log(4/3), with vertices 0 through 3 in fixed mask-bit order and "
                "cutoff 0.05. Keep episodes separate. The frozen manifest records the seed lineage, wheel "
                "identity and tolerances. [Compact fixture commands and charges](../README.md)", "",
            ]
        missing_fixtures = sorted(set(protocol.get("release_fixtures", {})) - fixtures.keys())
        if missing_fixtures:
            lines += ["Prespecified repeat-0 fixtures unavailable for replay are "
                      + ", ".join(missing_fixtures) + ".", ""]
        draw_note = ("and redraws null tables for the available prespecified fixtures."
                     if fixtures else "without drawing fixture null tables.")
        lines += [
            "Run `python -m time_arrow_challenge.cli reproduce-essentials --results results` with the "
            f"evidence archive. It verifies archived decisions and rebuilds observed statistics {draw_note}", "",
            "The claims apply to this synthetic graph family with known stationarity, ordered paired "
            "observations, fixed vertex labels and the declared acquisition design. An unknown record with "
            "a nonrejection permits the statement “no asymmetry detected by this configuration.”",
            "",
            "[Operating points](tables/operating_points.csv) · [Calibration](tables/null_calibration.csv) · "
            "[Cost and failures](tables/cost_failures.csv) · [Analytic checks](tables/analytic.json)",
            "",
            "[C4 power](figures/c4_power.png) · [Null calibration](figures/null_calibration.png) · "
            "[Five configurations](figures/configurations.png)", "",
        ]
    return outcome, "\n".join(lines)


def _append_gate_notes(lines, archive):
    directory = archive.results / "correctness"
    gate = archive.gates.get("correctness")
    if not gate:
        return
    for name in ("exact_oracles", "original_archive_subset", "sampler", "inference"):
        ref = gate["evidence"][name]
        _checked_file(_member(directory, ref["path"]), ref["sha256"])
    oracle = _read_json(directory / "oracles.json")
    sampler = _read_json(directory / "sampler_validation.json")
    inference = _read_json(directory / "inference_validation.json")
    panel = oracle["exhaustive"]
    lines += [
        f"The independent generator ran {panel['labeled_graphs']} labeled graphs through four vertices "
        f"and {panel['positive_rate_cases']} rate cases. The shipped research archive's separate "
        "through-four-vertex subset was rerun. The saved source archive and blueprint predate the "
        f"new execution. [Oracle checks](correctness/oracles.json) · [Source subset](correctness/source_subset.json)",
        "",
        f"The independent event reference and the age sampler were checked against the exact laws. The panel "
        f"used {sampler['draws']:,} draws with maximum standardized residual "
        f"{sampler['max_standardized_residual']:.3f} and {sampler['impossible_endpoints']} impossible "
        "endpoints. [Sampler validation](correctness/sampler_validation.json)",
        "",
        f"The official `GetStatistic` agreed with the independent count adapter on "
        f"{len(inference['observed_fixtures'])} observed and {len(inference['conditional_fixtures'])} conditional "
        "fixtures. Fixtures also tested reversal, ties, episode boundaries, orientation multiplicities "
        "and all five configurations. Float64 comparison thresholds include matrix absolute 1e-12, "
        "relative 1e-10 above 1e-8, and adapter error ≤1e-11 × max(1, |official|). "
        "[Inference validation](correctness/inference_validation.json)",
        "",
    ]
    failed = inference.get("fixture_checkpoint")
    if failed:
        lines += [
            "The first inference validation stopped on a one-channel diagnostic that read the wrong "
            "statistic field. One bounded repair corrected that validator and reused its completed fixture "
            "panel. It preceded confirmation and left the scoring logic unchanged. "
            f"[Preserved failed artifact](correctness/{failed['path']})", "",
        ]


def _append_resource_notes(lines, archive, stages, ledger):
    environment = archive.results / "environment.json"
    lines += ["## Machine and costs", ""]
    if environment.is_file():
        host = _read_json(environment)
        runtime = host.get("python", {})
        apple = host.get("sysctl", {}).get("machdep.cpu.brand_string")
        if archive.protocol and runtime.get("native_arm64") and apple:
            lines += [
                f"The runtime was native {runtime['architecture']} Python {runtime['version']} on "
                f"{apple} ({host['cpu_logical']} CPU cores, "
                f"{host['physical_memory_bytes'] / 2**30:.0f} GiB), macOS "
                f"{host['sw_vers'].splitlines()[1].split()[-1]}, on AC power. The serial CPU float64 run "
                "used NumPy and SciPy with Accelerate and thread-limit environment values set to one. "
                "[Recorded environment](environment.json)", "",
            ]
        elif runtime:
            lines += [f"The environment record identifies Python {runtime.get('version', 'unknown')} "
                      f"on {runtime.get('architecture', 'an unrecorded architecture')}. "
                      "[Recorded environment](environment.json)", ""]
    calibration = archive.gates.get("calibration", {})
    effective = archive.gates.get("effective_calibration", {})
    pilot = archive.gates.get("pilot", {})
    if calibration:
        isolated = [value["methods"]["detailed_balance"]["diagnostics"] for value in calibration["warm_isolated"]
                    if "detailed_balance" in value["methods"]]
        lines += [
            f"Initial cold startup was {calibration['startup']['elapsed_seconds']:.3f} s. "
            f"Across {len(isolated)} isolated warm scores, the median official statistic call was "
            f"{median(row['official_ns'] for row in isolated) / 1e6:.3f} ms and the count adapter was "
            f"{median(row['adapter_ns'] for row in isolated) / 1e6:.3f} ms. "
            "These are observed-statistic times. The per-method charged timings in the cost table include "
            "a shared-RNG allocation and have different boundaries. "
            "[Initial calibration](correctness/calibration.json)", "",
        ]
    if effective:
        maxima = effective["representative_maxima_seconds"]
        estimate = archive.protocol["effective_calibration"]["forecast_at_freeze"]["forecast_seconds"]
        warm = [row["elapsed_seconds"] for row in effective["end_to_end"]]
        lines += [
            "One bounded resource-accounting repair switched to a directly supervised subprocess, "
            "eliminating the separate standard-library resource tracker. The corrected cold startup was "
            f"{effective['startup']['elapsed_seconds']:.3f} s and the warmed end-to-end median across "
            f"{len(warm)} representative jobs was {median(warm) * 1e3:.3f} ms. "
            f"The representative maxima used in the forecast spanned {min(maxima.values()) * 1e3:.3f}–"
            f"{max(maxima.values()) * 1e3:.3f} ms. The full forecast at freeze was {estimate:.2f} s "
            "before the 20-minute reporting reserve. [Corrected calibration](correctness/calibration_worker_recheck.json)",
            "",
        ]
    if pilot:
        lines += [f"The {len(pilot['attempts'])}-dataset development pilot preceded the freeze. "
                  "Its RNG namespace and outcomes were kept separate from confirmation. "
                  "[Pilot](correctness/pilot.json)", ""]
    datasets = archive.snapshots.get("datasets", [])
    peak = max((row.get("peak_tree_rss_bytes", 0) for row in datasets), default=0)
    if peak:
        lines += [
            f"The confirmation peak sampled process-tree RSS was {peak / 2**20:.1f} MiB. Dataset timing "
            "columns measured inside the worker end before publication of the final attempt manifest. "
            "The controller ledger tracks end-to-end elapsed time, including acknowledgement and snapshots.",
            "",
        ]
    baseline = [row["method_result"] for row in archive.snapshots.get("metrics", [])
                if row["method_result"]["method"] == "detailed_balance"
                and "empty_either" in row["method_result"].get("diagnostics", {})]
    if baseline:
        empty = sum(value["diagnostics"]["empty_either"] > 0 for value in baseline)
        rows = sum(value["diagnostics"]["empty_either"] for value in baseline)
        symbols = sum(row.get("observed_alphabet_size", 0) for row in datasets)
        lines += [f"The official empty-direction convention affected {empty:,}/{len(baseline):,} detailed-balance "
                  f"datasets and {rows:,}/{symbols:,} observed state rows. Each affected row contributes zero.",
                  ""]
    if stages:
        lines += [
            "Ledger costs at the input checkpoint include failed attempts and repeated checks. "
            "Compute includes the recorded repair check. Package setup appears in the noncompute column. "
            "Stage 5 charges for the current rendering are appended after publication.",
            "",
            "| Stage | Compute s | Noncompute s | Scored evaluations | Null tables | Generated pairs | Extra endpoint draws | Written bytes |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in stages:
            lines.append(f"| {row['stage']} | {row['elapsed_seconds']:.2f} | {row['noncompute_seconds']:.2f} | "
                         f"{row['scored_datasets']:,} | {row['null_tables']:,} | {row['generated_pairs']:,} | "
                         f"{row['transition_draws']:,} | {row['bytes_written']:,} |")
        total = ledger.totals
        compute = sum(row["elapsed_seconds"] for row in stages)
        noncompute = sum(row["noncompute_seconds"] for row in stages)
        lines += [
            f"| Total | {compute:.2f} | {noncompute:.2f} | {total['scored_datasets']:,} | "
            f"{total['null_tables']:,} | {total['generated_pairs']:,} | {total['transition_draws']:,} | "
            f"{total['bytes_written']:,} |",
            "",
            "[Budget ledger](budget_ledger.jsonl) · [Stage totals](tables/stage_costs.csv)", "",
        ]


def _export_fixtures(archive):
    from shutil import copyfile

    outcomes = {row["dataset_id"]: row for row in archive.snapshots.get("datasets", [])}
    outputs = {}
    for process, expected in archive.protocol.get("release_fixtures", {}).items():
        row = outcomes.get(expected["dataset_id"])
        if not row or row["status"] != "passed":
            continue
        source = _member(archive.results, row["artifact_dir"])
        destination = archive.results / "fixtures" / process
        destination.mkdir(parents=True, exist_ok=True)
        outputs[process] = []
        for name, digest in row["artifacts"].items():
            file = _checked_file(_member(source, name), digest)
            outputs[process].append(Path(copyfile(file, destination / name)))
        outputs[process].append(Path(copyfile(source / "manifest.json", destination / "manifest.json")))
    return outputs


def _report_payload(archive, ledger):
    rules = archive.protocol.get("interpretation", {})
    alpha = rules.get("null_alpha", .05)
    target = rules.get("power_target", .8)
    allowance = archive.protocol.get("tolerances", {}).get("late_lag_bound_allowance", 1e-10)
    analytic, powers = _analytic(alpha, allowance)
    operating, nulls = _derived_rows(archive, analytic)
    costs, stages = _cost_rows(archive, operating, ledger)
    return (analytic, powers, operating, nulls, costs, stages, target)


def _prefixed_ledger(ledger):
    if not ledger.path.exists():
        return {"bytes": 0, "sha256": _digest(b""), "totals": ledger.totals}
    return {"bytes": ledger.path.stat().st_size, "sha256": _file_hash(ledger.path), "totals": ledger.totals}


def _release_manifest(archive, outputs, ledger, outcome):
    results = archive.results
    provenance = {}
    for filename in ("baseline-provenance.json", "environment.json", "smoke.json",
                     "install.json", "install-editable.json", "editable-source.json",
                     "correctness/oracles.json", "correctness/source_subset.json",
                     "correctness/sampler_validation.json", "correctness/inference_validation.json",
                     "reproduction.json"):
        path = results / filename
        if path.is_file():
            provenance[filename] = _file_hash(path)
    for ref in archive.protocol.get("gates", {}).values():
        path = _evidence_path(results, ref["path"])
        if path.is_relative_to(results) and path.is_file():
            provenance[path.relative_to(results).as_posix()] = ref["sha256"]
    return {
        "schema_version": 1, "outcome": outcome, "protocol_sha256": archive.protocol_sha256,
        "source_commit": archive.protocol.get("source_commit"),
        "protocol_sha256_file": _file_hash(archive.envelope_path) if archive.envelope_path else None,
        "run_manifest": ({"path": archive.run_path.relative_to(results).as_posix(),
                          "sha256": _file_hash(archive.run_path)}
                         if archive.run_path else None),
        "archived_snapshot_files": archive.run.get("files", {}),
        "locked_source_hashes": archive.protocol.get("source_hashes", {}),
        "reporting_source_hashes": {
            path.relative_to(results.parent).as_posix(): _file_hash(path)
            for name in ("README.md", "src/time_arrow_challenge/report.py",
                         "src/time_arrow_challenge/report_replay.py", "tests/test_report.py")
            if (path := results.parent / name).is_file()
        },
        "provenance_sha256": provenance,
        "ledger_input_prefix": _prefixed_ledger(ledger),
        "input_license": "Supplied unpublished PDF and ZIP. No redistribution license declared in inputs/manifest.json.",
        "dependencies": _license_metadata(archive.protocol.get("wheels", {})),
        "artifact_sha256": {file.relative_to(results).as_posix(): _file_hash(file) for file in outputs},
    }


def _charge(ledger, job, start, written, outcome, **details):
    ledger._append({"attempt_id": uuid4().hex, "stage": "5", "job_id": job, "charge": "compute",
                    "outcome": outcome, "elapsed_seconds": perf_counter() - start,
                    "bytes_written": written, **details})


def build_report(results_dir: Path) -> dict:
    """Summarize the archived results without generating pairs or null tables."""
    start = perf_counter()
    results = Path(results_dir).resolve()
    results.mkdir(parents=True, exist_ok=True)
    with BudgetLedger(results / "budget_ledger.jsonl") as ledger:
        outputs = []
        outcome = "failed"
        try:
            archive = _archive(results)
            analytic, powers, operating, nulls, costs, stages, target = _report_payload(archive, ledger)
            scientific, figures = _scientific_files(results, operating, nulls, analytic, powers, target)
            outputs += scientific + figures
            if costs:
                outputs.append(_write_csv(results / "tables/cost_failures.csv", costs))
            if stages:
                outputs.append(_write_csv(results / "tables/stage_costs.csv", stages))
            fixtures = _export_fixtures(archive)
            outputs.extend(file for files in fixtures.values() for file in files)
            pre_freeze = _pre_freeze_gates(archive, ledger)
            outcome, markdown = _make_markdown(archive, analytic, operating, nulls, stages, ledger,
                                               fixtures, pre_freeze)
            path = results / "REPORT.md"
            path.write_text(markdown)
            outputs.append(path)
            manifest = _release_manifest(archive, outputs, ledger, outcome)
            if pre_freeze:
                manifest["pre_confirmation_gates"] = pre_freeze
                manifest["provenance_sha256"].update({
                    gate["path"]: _file_hash(results / gate["path"])
                    for gate in pre_freeze if gate["path"] != ledger.path.name
                })
            outputs.append(_write_json(results / "release_manifest.json", manifest))
        except BaseException:
            outcome = "failed"
            raise
        finally:
            _charge(ledger, "build-report", start, sum(path.stat().st_size for path in outputs), outcome)
    return {"outcome": outcome, "report": str(path), "release_manifest": str(outputs[-1]),
            "tables": [str(file) for file in outputs if file.parent.name == "tables"],
            "figures": [str(file) for file in figures], "protocol_sha256": archive.protocol_sha256}


def _compare_outputs(results, regenerated):
    names = []
    for path in regenerated:
        name = f"tables/{path.name}"
        original = results / name
        if not original.is_file():
            raise ValueError(f"{name} must be generated by report before replay")
        if original.read_bytes() != path.read_bytes():
            raise ValueError(f"recomputed numerical artifact differs for {name}")
        names.append(name)
    return names


def reproduce_essentials(results_dir: Path) -> dict:
    """Audit the archive and rerandomize only the prespecified release fixtures."""
    from .report_replay import audit_archive, audit_fixture
    from threadpoolctl import threadpool_limits

    start = perf_counter()
    results = Path(results_dir).resolve()
    results.mkdir(parents=True, exist_ok=True)
    with BudgetLedger(results / "budget_ledger.jsonl") as ledger:
        record = {"schema_version": 1, "outcome": "failed", "fixtures": {}}
        replay_seconds = 0.
        temp_bytes = 0
        try:
            archive = _archive(results)
            record["protocol_sha256"] = archive.protocol_sha256
            record["scope"] = ("confirmation" if archive.run else
                               "frozen_without_run" if archive.protocol else "analytic_only")
            with threadpool_limits(limits=1), TemporaryDirectory(prefix="time-arrow-report-") as temp:
                analytic, powers, operating, nulls, costs, _, target = _report_payload(archive, ledger)
                audit = audit_archive(archive, ledger, analytic)
                fixtures = audit.pop("fixture_locations")
                record.update(audit)
                missing = sorted(set(archive.protocol.get("release_fixtures", {})) - fixtures.keys())
                if missing:
                    record["unavailable_fixtures"] = missing
                regenerated, figures = _scientific_files(Path(temp), operating, nulls, analytic, powers, target)
                if costs:
                    regenerated.append(_write_csv(Path(temp) / "tables/cost_failures.csv", costs))
                temp_bytes = sum(path.stat().st_size for path in regenerated + figures)
                record["numerical_outputs_compared"] = _compare_outputs(results, regenerated)
                record["figures_regenerated"] = [path.name for path in figures]
                for process, folder in fixtures.items():
                    before = ledger.stage_seconds.get("5", 0.)
                    try:
                        record["fixtures"][process] = audit_fixture(archive, ledger, process, folder)
                    finally:
                        replay_seconds += ledger.stage_seconds.get("5", 0.) - before
            record["outcome"] = "passed"
        except (OSError, KeyError, ValueError, RuntimeError, ArithmeticError) as error:
            record["error"] = f"{type(error).__name__}: {error}"
        finally:
            path = _write_json(results / "reproduction.json", record)
            _charge(ledger, "reproduce-essentials", start + replay_seconds, path.stat().st_size + temp_bytes,
                    record["outcome"])
    return record | {"verification_record": str(path)}


def _replay_compact_fixture(results, process):
    from .report_replay import audit_fixture
    from threadpoolctl import threadpool_limits

    with BudgetLedger(results / "budget_ledger.jsonl") as ledger, threadpool_limits(limits=1):
        archive = _archive(results)
        return audit_fixture(archive, ledger, process, results / "fixtures" / process)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Replay one archived C4 release fixture")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--fixture", choices=("dsp", "refresh"), required=True)
    args = parser.parse_args()
    print(json.dumps(_replay_compact_fixture(args.results.resolve(), args.fixture), indent=2, sort_keys=True))
