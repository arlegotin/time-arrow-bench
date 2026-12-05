"""Reproduce the four-cell NASA signed-drive orientation experiment."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "protocols/signed_drive_battery_v1.json"
OUTPUT = ROOT / "results/signed_drive_battery"
FREEZE = "151a37426d17d51e3b4bed0b570669bbf00cc618"
PROTOCOL_HASH = "340067fc23b76394df2e0884652d988fdfccb29b94b3a922f57ef40ed73242a7"
GRID = np.arange(10., 104., 3.)
TARGETS = {"endpoints": GRID[[0, -1]], "slope": GRID}
REST_LABEL = {1: "pulsed charge (rest)", -1: "pulsed load (rest)"}
RULES = ("command", "opposite", "rise", "fair_sign")


def nearest_indices(times, targets):
    if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("elapsed times missing, nonfinite or unordered")
    indices = []
    for target in targets:
        i = int(np.argmin(np.abs(times - target)))
        distance = abs(times[i] - target)
        if distance > 0.15 + 2 * math.ulp(float(target)):
            raise ValueError(f"no timestamp within 0.15 s of {target:g} s")
        indices.append(i)
    if len(set(indices)) != len(indices):
        raise ValueError("repeated selected time index")
    return np.array(indices)


def response_score(method, voltage):
    if method == "endpoints":
        return float(voltage[-1] - voltage[0])
    # Pair observations at opposite lags. This is the centered OLS numerator,
    # grouped so reversing the series changes its sign exactly, including ties.
    weights = GRID[16:] - GRID.mean()
    differences = voltage[16:] - voltage[15::-1]
    return math.fsum(weights * differences) / math.fsum((GRID - GRID.mean())**2)


def credits(score, sign):
    rise = float(score > 0) + 0.5 * (score == 0)
    command = rise if sign == 1 else 1. - rise
    return {"command": command, "opposite": 1. - command, "rise": rise, "fair_sign": 0.5}


def selected_series(steps, protocol):
    for series, (label, typ, sign) in protocol["series"].items():
        index = next((i for i, step in enumerate(steps) if step.comment == label), None)
        reason = "missing first occurrence" if index is None else None
        if index is not None and steps[index].type != typ:
            reason = f"expected logged type {typ}, found {steps[index].type}"
        yield series, index, label, typ, sign, reason
        if series.startswith("reference_"):
            rest_index = None if index is None or index + 1 >= len(steps) else index + 1
            rest_reason = reason
            if rest_index is None:
                rest_reason = "no adjacent post-pulse step"
            elif steps[rest_index].comment != REST_LABEL[sign] or steps[rest_index].type != "R":
                rest_reason = "adjacent step lacks required rest label or type"
            yield series.replace("reference_", "rest_"), rest_index, REST_LABEL[sign], "R", sign, rest_reason


def evaluate_cell(cell, steps, protocol):
    rows, audit = [], []
    for series, index, label, typ, sign, reason in selected_series(steps, protocol):
        step = None if index is None else steps[index]
        group = series.split("_")[0]
        for method, targets in TARGETS.items():
            row = {
                "cell": cell, "group": group, "series": series, "method": method,
                "step_1based": None if index is None else index + 1, "required_comment": label,
                "required_type": typ, "actual_comment": None if step is None else step.comment,
                "actual_type": None if step is None else step.type, "command_sign": sign,
                "sign_source": "preceding pulse" if group == "rest" else "operation label",
                "eligible": False, "exclusion": reason, "credits": None,
            }
            rows.append(row)
            if reason:
                continue
            times = np.atleast_1d(step.relativeTime)
            values = np.atleast_1d(step.voltage)
            try:
                indices = nearest_indices(times, targets)
                if len(values) != len(times) or not np.isfinite(values[indices]).all():
                    raise ValueError("missing voltage for required read")
            except ValueError as exc:
                row["exclusion"] = str(exc)
                continue
            read = values[indices]
            score = response_score(method, read)
            reverse = response_score(method, read[::-1])
            if reverse != -score:
                raise RuntimeError("reversed trace score failed the antisymmetry check")
            row.update(eligible=True, indices_1based=(indices + 1).tolist(),
                       elapsed_seconds=times[indices].tolist(), voltage_v=read.tolist(),
                       forward_score=score, reversed_score=reverse, credits=credits(score, sign))
            # The logged current is used only after the voltage decision is final.
            current = np.atleast_1d(step.current)
            amps = current[indices] if len(current) == len(times) else []
            median = float(np.median(amps)) if len(amps) and np.isfinite(amps).all() else None
            audit.append({"cell": cell, "series": series, "method": method,
                          "step_1based": index + 1, "median_current_a": median})
    return rows, audit


def summarize(rows, cells):
    results = {}
    for group, method in sorted({(r["group"], r["method"]) for r in rows}):
        subset = [r for r in rows if (r["group"], r["method"]) == (group, method)]
        by_cell = {}
        for cell in cells:
            eligible = [r for r in subset if r["cell"] == cell and r["eligible"]]
            signs = {r["command_sign"] for r in eligible}
            balanced = None
            if signs == {1, -1}:
                balanced = {rule: mean(r["credits"][rule] for r in eligible) for rule in RULES}
            by_cell[cell] = {"eligible_traces": len(eligible), "balanced_accuracy": balanced}
        complete = [c["balanced_accuracy"] for c in by_cell.values() if c["balanced_accuracy"] is not None]
        table = {"planned_cells": len(cells), "planned_traces": len(subset),
                 "eligible_traces": sum(r["eligible"] for r in subset),
                 "complete_cells": len(complete), "cells": by_cell,
                 "macro": {k: mean(c[k] for c in complete) for k in RULES} if complete else None}
        results.setdefault(group, {})[method] = table
    return results


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def measure(archive):
    if digest(PROTOCOL) != PROTOCOL_HASH:
        raise ValueError("frozen protocol digest mismatch")
    protocol = json.loads(PROTOCOL.read_text())
    if archive.stat().st_size != protocol["bytes"] or digest(archive) != protocol["sha256"]:
        raise ValueError("source archive size or SHA-256 mismatch")
    rows, currents, sources = [], [], {}
    with ZipFile(archive) as z:
        for cell in protocol["cells"]:
            [member] = [p for p in z.namelist() if p.endswith(f"/Matlab/{cell}.mat")]
            payload = z.read(member)
            sources[cell] = {"member": member, "bytes": len(payload),
                             "sha256": hashlib.sha256(payload).hexdigest()}
            data = loadmat(io.BytesIO(payload), squeeze_me=True, struct_as_record=False)["data"]
            decisions, current_audit = evaluate_cell(cell, data.step, protocol)
            rows.extend(decisions)
            currents.extend(current_audit)
            del data, payload
    summary = {"protocol_freeze": FREEZE, "protocol_sha256": PROTOCOL_HASH,
               "source": protocol["source"], "archive_url": protocol["archive"],
               "archive_sha256": protocol["sha256"], "archive_bytes": protocol["bytes"],
               "cells": sources, "results": summarize(rows, protocol["cells"])}
    return rows, currents, summary


def jsonlines(records):
    return "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--verify", action="store_true", help="recompute and compare published artifacts")
    args = parser.parse_args()
    rows, currents, summary = measure(args.archive)
    outputs = {"decisions.jsonl": jsonlines(rows), "current_audit.jsonl": jsonlines(currents),
               "summary.json": json.dumps(summary, indent=2, allow_nan=False) + "\n"}
    if not args.verify:
        OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, value in outputs.items():
        path = OUTPUT / name
        if args.verify:
            if path.read_bytes() != value.encode():
                raise SystemExit(f"verification failed for {path}")
        else:
            path.write_bytes(value.encode())
    print(f"{'Verified' if args.verify else 'Wrote'} {len(rows)} decisions, {len(currents)} current audits and cell-level summary.")


if __name__ == "__main__":
    main()
