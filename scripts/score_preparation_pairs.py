"""Score blinded choices for one preselected optical pair per independent preparation."""
import argparse
import csv
from collections import Counter
import hashlib
from io import StringIO
import json
from math import isfinite
from pathlib import Path

from scipy.stats import beta


LEDGER_FIELDS = (
    "prep_id chamber_id bead_id suspension_prep_id source_batch_id eligibility exclusion_reason pair_id "
    "compression_run_id compression_block_id compression_transition_id expansion_run_id "
    "expansion_block_id expansion_transition_id final_to_initial_stiffness ramp_duration_tau "
    "compression_side tie_side"
).split()
PREDICTION_FIELDS = ["pair_id", "instrument_choice", "combined_choice"]
ACCURACY_MARGIN = .05
SIDES = {"left", "right"}


def read_csv(path, expected):
    """Hash and parse the same bytes. Duplicate headers and ragged rows are ambiguous."""
    raw = path.read_bytes()
    reader = csv.reader(StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    header = next(reader, [])
    if len(header) != len(expected) or set(header) != set(expected):
        raise ValueError(f"{path}: required CSV columns are {','.join(expected)}")
    rows = []
    for values in reader:
        if len(values) != len(header):
            raise ValueError(f"{path}: wrong column count at line {reader.line_num}")
        rows.append(dict(zip(header, (value.strip() for value in values))))
    return rows, hashlib.sha256(raw).hexdigest()


def ledger_entries(rows):
    eligible = {}
    exclusions = Counter()
    seen = {key: set() for key in ("prep_id", "suspension_prep_id", "chamber_id", "bead_id", "pair_id")}
    used_transitions = set()
    for row in rows:
        unit = row["prep_id"]
        status = row["eligibility"]
        if status not in {"eligible", "excluded"}:
            raise ValueError(f"{unit}: eligibility must be eligible or excluded")
        if (status == "excluded") != bool(row["exclusion_reason"]):
            raise ValueError(f"{unit}: exclusion_reason is required only for excluded rows")
        required = ["prep_id", "suspension_prep_id"]
        if status == "eligible":
            required = [field for field in LEDGER_FIELDS if field != "exclusion_reason"]
        for field in required:
            if not row[field]:
                raise ValueError(f"{unit}: missing {field}")
        for field, values in seen.items():
            value = row[field]
            if value and value in values:
                raise ValueError(f"{unit}: duplicate {field} {value}")
            if value:
                values.add(value)
        for field, expected in (("final_to_initial_stiffness", 11.0), ("ramp_duration_tau", .1)):
            if row[field]:
                try:
                    value = float(row[field])
                except ValueError as error:
                    raise ValueError(f"{unit}: {field} must be a finite number") from error
                if not isfinite(value):
                    raise ValueError(f"{unit}: {field} must be a finite number")
                if status == "eligible" and value != expected:
                    raise ValueError(f"{unit}: {field} must be {expected}")
        for field in ("compression_side", "tie_side"):
            if row[field] and row[field] not in SIDES:
                raise ValueError(f"{unit}: {field} must be left or right")
        if status == "excluded":
            exclusions[row["exclusion_reason"]] += 1
            continue
        compression_block = (row["compression_run_id"], row["compression_block_id"])
        expansion_block = (row["expansion_run_id"], row["expansion_block_id"])
        if compression_block == expansion_block:
            raise ValueError(f"{unit}: the compression and expansion must come from separate blocks")
        for leg in ("compression", "expansion"):
            key = tuple(row[f"{leg}_{field}_id"] for field in ("run", "block", "transition"))
            if key in used_transitions:
                raise ValueError(f"{unit}: selected source transition is already counted {key}")
            used_transitions.add(key)
        eligible[row["pair_id"]] = row
    return eligible, exclusions


def prediction_entries(rows, eligible):
    predictions = {}
    for row in rows:
        pair = row["pair_id"]
        if pair not in eligible:
            raise ValueError(f"unevaluable or unknown pair_id {pair}")
        if pair in predictions:
            raise ValueError(f"duplicate prediction pair_id {pair}")
        for field in ("instrument_choice", "combined_choice"):
            if row[field] not in SIDES | {"tie"}:
                raise ValueError(f"{pair}: {field} must be left, right or tie")
        predictions[pair] = row
    missing = eligible.keys() - predictions.keys()
    if missing:
        raise ValueError(f"missing predictions for {', '.join(sorted(missing))}")
    return predictions


def score(ledger, predictions_file, planned_n, interim_descriptive=False):
    if planned_n < 1:
        raise ValueError("the prespecified planned N must be positive")
    rows, ledger_hash = read_csv(ledger, LEDGER_FIELDS)
    choices, predictions_hash = read_csv(predictions_file, PREDICTION_FIELDS)
    eligible, exclusions = ledger_entries(rows)
    predictions = prediction_entries(choices, eligible)
    n = len(eligible)
    decision = "incomplete_accrual" if n < planned_n else "over_enrollment"
    result = {
        "planned_n": planned_n, "enrolled": len(rows), "evaluable": n,
        "excluded": sum(exclusions.values()), "exclusion_reasons": dict(sorted(exclusions.items())),
        "ledger_sha256": ledger_hash, "predictions_sha256": predictions_hash,
        "outcomes": None, "accuracy": None, "lower_95_gain": None,
        "required_gain": ACCURACY_MARGIN, "decision": decision,
    }
    if n != planned_n and not interim_descriptive:
        return result

    outcome_names = {(True, True): "both_correct", (True, False): "combined_only_correct",
                     (False, True): "instrument_only_correct", (False, False): "both_incorrect"}
    counts = dict.fromkeys(outcome_names.values(), 0)
    for pair, row in eligible.items():
        answers = predictions[pair]
        truth, tie_side = row["compression_side"], row["tie_side"]
        combined = answers["combined_choice"]
        instrument = answers["instrument_choice"]
        combined_correct = (tie_side if combined == "tie" else combined) == truth
        instrument_correct = (tie_side if instrument == "tie" else instrument) == truth
        counts[outcome_names[combined_correct, instrument_correct]] += 1
    result["outcomes"] = counts
    if n:
        both = counts["both_correct"]
        combined_only, instrument_only = counts["combined_only_correct"], counts["instrument_only_correct"]
        result["accuracy"] = {"combined": (both + combined_only)/n, "instrument": (both + instrument_only)/n,
                              "combined_minus_instrument": (combined_only - instrument_only)/n}
    if n == planned_n:
        # Bonferroni simultaneous coverage of two one-sided Clopper-Pearson limits.
        lower = 0.0 if combined_only == 0 else beta.ppf(.025, combined_only, n-combined_only+1)
        upper = 1.0 if instrument_only == n else beta.ppf(.975, instrument_only+1, n-instrument_only)
        gain_bound = float(lower - upper)
        result["lower_95_gain"] = gain_bound
        result["decision"] = "margin_established" if gain_bound > ACCURACY_MARGIN else "margin_not_established"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True, help="frozen enrollment and selection ledger CSV")
    parser.add_argument("--predictions", type=Path, required=True, help="locked blinded predictions CSV")
    parser.add_argument("--planned-n", type=int, default=300, help="fixed evaluable N registered before enrollment (default 300)")
    parser.add_argument("--interim-descriptive", action="store_true",
                        help="also reveal descriptive counts outside the fixed endpoint")
    args = parser.parse_args()
    try:
        result = score(args.ledger, args.predictions, args.planned_n, args.interim_descriptive)
    except (ValueError, OSError, csv.Error) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
