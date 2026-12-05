"""Synthetic ledgers exercise the preparation-level endpoint without experimental data."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
from scipy.stats import binomtest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "score_preparation_pairs.py"
LEDGER = (
    "prep_id chamber_id bead_id suspension_prep_id source_batch_id eligibility exclusion_reason pair_id "
    "compression_run_id compression_block_id compression_transition_id expansion_run_id "
    "expansion_block_id expansion_transition_id final_to_initial_stiffness ramp_duration_tau "
    "compression_side tie_side"
).split()
PREDICTIONS = ["pair_id", "instrument_choice", "combined_choice"]


def enrolled(i, **updates):
    return dict(zip(LEDGER, [
        f"prep-{i}", f"chamber-{i}", f"bead-{i}", f"suspension-{i}", "shared-stock", "eligible", "", f"pair-{i}",
        f"run-{i}", "block-A", "45", f"run-{i}", "block-B", "72", "11.0", "0.10", "left", "right",
    ])) | updates


def predict(i, instrument, combined):
    return dict(zip(PREDICTIONS, [f"pair-{i}", instrument, combined]))


def write_csv(path, columns, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def run_cli(tmp_path, ledger, predictions, *flags):
    ledger_path, choices_path = tmp_path / "ledger.csv", tmp_path / "choices.csv"
    write_csv(ledger_path, LEDGER, ledger)
    write_csv(choices_path, PREDICTIONS, predictions)
    return subprocess.run([sys.executable, str(SCRIPT), "--ledger", str(ledger_path),
                           "--predictions", str(choices_path), *flags], capture_output=True, text=True)


def report(tmp_path, ledger, predictions, *flags):
    response = run_cli(tmp_path, ledger, predictions, *flags)
    assert response.returncode == 0, response.stderr
    return json.loads(response.stdout)


def excluded(i):
    row = dict.fromkeys(LEDGER, "")
    row.update(prep_id=f"prep-{i}", suspension_prep_id=f"suspension-{i}",
               eligibility="excluded", exclusion_reason="detector acquisition failed")
    return row


def test_separate_predictions_join_by_pair_and_common_ties_preserve_four_cells(tmp_path):
    ledger = [enrolled(0), enrolled(1, compression_side="right"), enrolled(2),
              enrolled(3), excluded(4)]
    predictions = [predict(3, "tie", "tie"), predict(0, "left", "left"),
                   predict(2, "left", "right"), predict(1, "left", "tie")]
    result = report(tmp_path, ledger, predictions, "--planned-n", "4")
    assert result["enrolled"] == 5
    assert result["evaluable"] == 4
    assert result["exclusion_reasons"] == {"detector acquisition failed": 1}
    assert result["outcomes"] == {"both_correct": 1, "combined_only_correct": 1,
                                  "instrument_only_correct": 1, "both_incorrect": 1}
    assert result["accuracy"] == {"instrument": .5, "combined": .5, "combined_minus_instrument": 0}
    assert result["decision"] == "margin_not_established"


def test_exact_bound_uses_all_evaluable_units_and_both_binomial_limits(tmp_path):
    n = 30
    rows = [enrolled(i) for i in range(n)]
    choices = ([predict(i, "right", "left") for i in range(16)] +
               [predict(i, "left", "right") for i in range(16, 18)] +
               [predict(i, "left", "left") for i in range(18, n)])
    result = report(tmp_path, rows, choices, "--planned-n", str(n))
    low = binomtest(16, n, alternative="greater").proportion_ci(confidence_level=.975).low
    high = binomtest(2, n, alternative="less").proportion_ci(confidence_level=.975).high
    assert result["lower_95_gain"] == pytest.approx(low - high)
    assert result["decision"] == "margin_established"


@pytest.mark.parametrize("choices, lower", [([("left", "right")]*12, -1.0),
                                           ([("right", "left")]*12, 2*.025**(1/12)-1)])
def test_extreme_discordances_have_finite_exact_bound(tmp_path, choices, lower):
    result = report(tmp_path, [enrolled(i) for i in range(12)],
                    [predict(i, *value) for i, value in enumerate(choices)], "--planned-n", "12")
    assert result["lower_95_gain"] == pytest.approx(lower)


def test_partial_accrual_hides_interim_results_unless_requested(tmp_path):
    rows, choices = [enrolled(0), excluded(1)], [predict(0, "right", "left")]
    result = report(tmp_path, rows, choices)
    assert (result["decision"], result["planned_n"], result["enrolled"], result["evaluable"]) == (
        "incomplete_accrual", 300, 2, 1)
    assert result["outcomes"] is None
    interim = report(tmp_path, rows, choices, "--interim-descriptive")
    assert interim["accuracy"]["combined_minus_instrument"] == 1
    assert interim["decision"] == "incomplete_accrual"
    assert interim["lower_95_gain"] is None


@pytest.mark.parametrize("rows", [[], [excluded(0), excluded(1)]])
def test_no_evaluable_preparations_have_no_estimate(tmp_path, rows):
    result = report(tmp_path, rows, [], "--interim-descriptive")
    assert result["enrolled"] == len(rows)
    assert result["excluded"] == len(rows)
    assert result["evaluable"] == 0
    assert result["accuracy"] is None
    assert result["lower_95_gain"] is None
    assert result["decision"] == "incomplete_accrual"


def test_excess_accrual_cannot_trigger_a_confirmatory_decision(tmp_path):
    result = report(tmp_path, [enrolled(i) for i in range(3)],
                    [predict(i, "right", "left") for i in range(3)], "--planned-n", "2")
    assert result["decision"] == "over_enrollment"
    assert result["evaluable"] == 3
    assert result["lower_95_gain"] is None


@pytest.mark.parametrize("rows, predictions, message", [
    ([enrolled(0), enrolled(1, prep_id="prep-0")], [], "prep_id"),
    ([enrolled(0), enrolled(1, suspension_prep_id="suspension-0")], [], "suspension_prep_id"),
    ([enrolled(0), enrolled(1, chamber_id="chamber-0")], [], "chamber_id"),
    ([enrolled(0), enrolled(1, bead_id="bead-0")], [], "bead_id"),
    ([enrolled(0), enrolled(1, pair_id="pair-0")], [], "pair_id"),
    ([enrolled(0), enrolled(1, compression_run_id="run-0", expansion_run_id="run-0")], [], "transition"),
    ([enrolled(0, expansion_block_id="block-A")], [], "block"),
    ([enrolled(0, final_to_initial_stiffness="10")], [], "final_to_initial_stiffness"),
    ([enrolled(0, ramp_duration_tau="NaN")], [], "ramp_duration_tau"),
    ([enrolled(0, tie_side="tie")], [], "tie_side"),
    ([enrolled(0, source_batch_id="")], [], "source_batch_id"),
    ([enrolled(0)], [], "missing"),
    ([excluded(0) | {"pair_id":"pair-0"}], [predict(0, "left", "right")], "unevaluable"),
    ([], [predict(0, "left", "right")], "unevaluable"),
    ([enrolled(0)], [predict(0, "tie", "unknown")], "combined_choice"),
    ([enrolled(0)], [predict(0, "tie", "tie"), predict(0, "right", "left")], "pair_id"),
    ([excluded(0) | {"exclusion_reason":""}], [], "exclusion_reason"),
    ([enrolled(0, exclusion_reason="bad channel")], [], "exclusion_reason"),
])
def test_rejects_ambiguous_units_doses_pair_selection_and_predictions(tmp_path, rows, predictions, message):
    response = run_cli(tmp_path, rows, predictions)
    assert response.returncode != 0
    assert message in response.stderr
    assert not response.stdout


def test_local_block_numbers_can_repeat_in_distinct_runs(tmp_path):
    row = enrolled(0, compression_run_id="run-A", expansion_run_id="run-B",
                   compression_block_id="1", expansion_block_id="1")
    result = report(tmp_path, [row], [predict(0, "left", "right")], "--planned-n", "1")
    assert result["evaluable"] == 1
    assert result["outcomes"]["instrument_only_correct"] == 1


def test_excluded_unit_retains_observed_off_protocol_dose_and_duration(tmp_path):
    row = excluded(0) | {"final_to_initial_stiffness": "10", "ramp_duration_tau": ".2",
                         "exclusion_reason": "drive measured at 10x over 0.2 initial relaxation times"}
    result = report(tmp_path, [row], [])
    assert result["enrolled"] == result["excluded"] == 1
    assert result["evaluable"] == 0
    assert result["exclusion_reasons"] == {row["exclusion_reason"]: 1}


@pytest.mark.parametrize("value", ["not measured", "NaN", "inf"])
def test_observed_excluded_dose_must_be_finite_when_present(tmp_path, value):
    response = run_cli(tmp_path, [excluded(0) | {"final_to_initial_stiffness": value}], [])
    assert response.returncode != 0
    assert "final_to_initial_stiffness" in response.stderr
