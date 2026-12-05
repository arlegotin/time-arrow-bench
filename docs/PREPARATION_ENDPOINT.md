# Score the optical preparation-level endpoint

This handoff answers one question. At a final stiffness of 11 times the initial stiffness and a ramp duration of 0.1 initial relaxation times, how much does adding bead displacement improve the probability of choosing the actual compression from a compression and a reversed expansion? Both methods see the same pair. The analysis unit is one independently prepared sample. The tool takes the lab’s locked enrollment ledger and the two methods’ blinded answers. It reports an endpoint when the prespecified number of evaluable preparations is reached. [Acquisition design and original power calculations](PROSPECTIVE_ACQUISITION.md)

## Before assessment

1. Register the fixed number of **evaluable independent preparations** (`planned_n`), the recruitment and missing-pair rules, and the primary comparison before enrollment. The worked design uses 300. Under its assumed combined-only and instrument-only success probabilities of 0.20 and 0.05, respectively, the chance of establishing a gain above five percentage points is 82.7%. Archive the fixed analysis command with the study record.
2. Establish independent preparation IDs from the physical preparation log. A split suspension can feed multiple chambers, but all those chambers share one `suspension_prep_id` and contribute **one** primary bead and pair in total. Prespecify how to choose the chamber and bead. Keep other chambers, beads and runs in the acquisition log. Freshly prepared suspensions can share a commercial source lot if the laboratory can substantiate their independence for this experiment. If a batch, day or other shared operation introduces dependence between nominal units, use that higher unit for allocation and analysis, and assign the grouping identifier accordingly. Record instrument, day, material provenance, and development versus assessment allocation with the raw run accessions.
3. On separate development preparations, freeze the full measurement and scoring procedure, including the instrument-only rule, its timing inputs, and the instrument-plus-bead rule. Run the fixed-power and same-drive detector controls specified in the acquisition design. Keep all models and calibration choices fixed for assessment as registered.
4. Prespecify eligibility, how transitions are sampled, allowable missingness, and how the lab will document failures. For each primary preparation, randomly select one eligible compression and independently select one eligible expansion from a separate trial block, using the instrument and eligibility logs before examining the scored response. Present the expansion backwards at matched indicated power. Record a randomized display order and a second independent, fair left/right draw for ties. Both methods use that same tie draw on this pair. Retain all enrolled units, including any with a failed acquisition.
5. The custodian seals the enrollment and selection ledger before predictions. Deliver only the opaque pair ID and the permitted oriented measurements to each scorer. Remove acquisition order, run IDs and other label-revealing metadata from the scoring inputs. Each scorer chooses the side containing actual compression, or declares an exact tie under its fixed rule. Lock the resulting choices before the custodian joins them to the key. Keep file digests, lock dates and assignment records outside the scoring files.

The lab verifies independent preparation, sample selection, counterbalancing, detector controls and blinding from its records. The software checks the supplied identities and choices. Different text identifiers for aliquots of a single suspension would invalidate a preparation-level inference.

## Enrollment and predictions

Use UTF-8 CSVs with the following headers. IDs may be alphanumeric. The opaque pair ID must reveal no information about the displayed truth, sample or run. The two files may have different row orders.

**Enrollment ledger** (custodian only)

```csv
prep_id,chamber_id,bead_id,suspension_prep_id,source_batch_id,eligibility,exclusion_reason,pair_id,compression_run_id,compression_block_id,compression_transition_id,expansion_run_id,expansion_block_id,expansion_transition_id,final_to_initial_stiffness,ramp_duration_tau,compression_side,tie_side
```

| Fields | Lab record |
|---|---|
| `prep_id`, `suspension_prep_id` | Unique enrollment accession and identity of the independent preparation or parent cluster. Assign both at enrollment. Each appears once in the ledger. |
| `chamber_id`, `bead_id`, `source_batch_id` | Selected chamber, bead, and source material lot. Chamber and bead IDs are unique. Link them to the physical preparation records. |
| `eligibility`, `exclusion_reason` | `eligible` requires all fields except the reason. `excluded` requires both enrollment IDs and a nonempty reason, and permits missing downstream fields. Preserve known IDs for excluded units. For an off-protocol exposure, enter the measured condition in the numeric fields and describe the deviation in the exclusion reason. |
| `pair_id` | Unique random identifier for the selected pair. An excluded unit can retain its assigned pair ID. |
| `compression_run_id`, `expansion_run_id` and their block and transition IDs | Globally accessioned raw runs, within-run block IDs, and a transition locator within each run and block. The two legs must come from distinct (run ID, block ID) combinations. Separate runs can both use block 1. |
| `final_to_initial_stiffness`, `ramp_duration_tau` | Eligible preparations require 11 and 0.1. For an excluded preparation, retain each measured value, including any off-protocol stiffness or duration. Leave an unmeasured value blank. |
| `compression_side`, `tie_side` | Each is `left` or `right`. The first identifies the actual compression in the displayed pair. The second resolves any ties on that pair. |

**Blinded choice file**

```csv
pair_id,instrument_choice,combined_choice
```

Each eligible pair must have one row with a `left`, `right` or `tie` choice for each method. Leave excluded pairs out of this file. Keep their ledger rows and reasons. A missing prediction for an eligible pair prevents scoring. Resolve discrepancies against the sealed records under the registered rules.

## Run and interpret

```sh
.venv/bin/python scripts/score_preparation_pairs.py --ledger enrollment.csv --predictions blinded_choices.csv --planned-n 300
```

Use the registered value of `--planned-n`. The JSON report includes both input SHA-256 digests, total enrollment, evaluable count, exclusions and their reasons. When the evaluable count is below or above the design value, the report returns `incomplete_accrual` or `over_enrollment`. Both states withhold the formal bound and decision. The optional `--interim-descriptive` flag reveals descriptive results for all evaluable records at such a count if authorized in the study plan. With zero evaluable units, accuracy and its bound are undefined. Preserve all rows when addressing an enrollment discrepancy.

At the fixed endpoint the decision table counts both correct, combined only correct, instrument only correct, and both incorrect. Let `a` denote the combined-only count, `b` the instrument-only count, and `n` the evaluable count, including concordant pairs. The estimated gain in accuracy is `(a − b) / n`. Take a one-sided 97.5% Clopper–Pearson lower limit on the combined-only probability using `a` of `n`, and subtract the one-sided 97.5% upper limit on the instrument-only probability using `b` of `n`. Under the independent multinomial sampling model, the resulting lower bound on gain has at least 95% coverage. The first limit is zero when `a = 0`. The second is one when `b = n`.

The decision is `margin_established` only if that lower bound strictly exceeds 0.05. Otherwise the result is `margin_not_established`. The observed gain and bound show how much uncertainty remains. Inference pertains to the registered measurement and exclusion rules. Report the enrolled and evaluable denominators together so readers can judge the effect of missing preparations.
