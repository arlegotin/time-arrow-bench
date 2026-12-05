# Two voltage readings oriented all eight programmed battery pulses

On each of four NASA cells, voltage rose during the selected charge pulse and fell during the selected discharge pulse. The difference between two voltages 93 seconds apart, combined with the cycler's recorded command, identified the chronological order in **8 of 8 pulses**. A fitted slope using 32 voltage readings gave the same decisions. After the cycler switched the current off, the changes went the other way in **8 of 8 following rests**. [NASA experiment description](https://data.nasa.gov/dataset/randomized-battery-usage-1-random-walk)

## Decisions and physical units

The two-read rule uses readings nearest 10 and 103 seconds after step onset. The table gives chronological end-minus-start voltage changes, rounded to the nearest millivolt. A positive change after a charge command or negative change after a discharge command identifies the presentation as chronological. During rest, the label refers to the preceding pulse.

| Physical cell | Charge pulse (mV) | Following rest (mV) | Discharge pulse (mV) | Following rest (mV) | First random charge (mV) | First random discharge (mV) |
|---|---:|---:|---:|---:|---:|---:|
| RW9 | +220 | −32 | −42 | +28 | +101 | −63 |
| RW10 | +217 | −31 | −42 | +29 | Ineligible | −33 |
| RW11 | +212 | −30 | −42 | +28 | Ineligible | −167 |
| RW12 | +213 | −28 | −42 | +28 | Ineligible | −186 |

The two reading budgets yielded the same eligible traces and accuracy. All eligible traces had a nonzero score. Every accuracy in the table below averages the two signs within each complete physical cell, then gives each complete cell equal weight. A fair independent sign gives expected accuracy 0.50 by construction.

| Experiment | Reads | Eligible / planned traces | Complete / planned cells | Logged sign | Opposite sign | Voltage rise alone | Fair sign |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reference pulse, primary | 2 | 8/8 | 4/4 | 1.00 | 0.00 | 0.50 | 0.50 |
| Reference pulse | 32 | 8/8 | 4/4 | 1.00 | 0.00 | 0.50 | 0.50 |
| Post-pulse rest | 2 | 8/8 | 4/4 | 0.00 | 1.00 | 0.50 | 0.50 |
| Post-pulse rest | 32 | 8/8 | 4/4 | 0.00 | 1.00 | 0.50 | 0.50 |
| First random charge and discharge | 2 | 5/8 | 1/4 | 1.00 | 0.00 | 0.50 | 0.50 |
| First random charge and discharge | 32 | 5/8 | 1/4 | 1.00 | 0.00 | 0.50 | 0.50 |

All five eligible random-step traces followed their commands. Only RW9 contributed a paired result. The first random charge for RW10 and RW12 contained a single timestamp at 0.01 s. RW11's first charge contained two copies of 0.03 s. None reached either endpoint. NASA ends a random step after five minutes or at its voltage limits, so the complete-pair result covers a selected subset. Later charges were never substituted.

## How to interpret the rests

Each reference pulse lasted 600 seconds. Its immediately following 1,200-second rest covered the same 10–103 s observation window. The independent current diagnostic gave 32-read medians of −1 A on all four charge pulses, +1 A on all four discharges, and 0 A on all eight rests, using NASA's current convention. The observed sign change during rest is consistent with terminal-voltage relaxation after current removal. It establishes that zero external current can coexist with an oriented transient. The outcome identifies the recorded time order given a command and phase. Measuring entropy production or testing an equilibrium null would require independent physical evidence.

The experiment contains four physical cells. Within each one, the first discharge pulse was step 6 and the first charge pulse was step 3036 (MATLAB indices). Thus the discharge preceded the charge in every cell. Their histories and initial states of charge differ. Manufacturing batches were uncontrolled. The two budgets, presentations, signs, and adjacent rests reuse those cells. The accuracies are descriptive. Two readings use the same elapsed span as 32, so the result establishes a reduction in sensor reads for these decisions while holding observation time fixed.

## Frozen protocol and replay

Before scoring, the study fixed the archive digest, four cell IDs, operation labels, first-occurrence rule, nearest-time tolerance, and metrics. The time grid for 32 reads goes from 10 to 103 seconds in 3-second increments, with a 0.15-second tolerance. The slope uses ordinary least squares against these nominal times. The opposite presentation reverses the order of the same readings. A score of zero receives half credit. The reported decision count credits each trace once. Outcomes use only the selected voltages and the independently logged cycler operation. Measured current is audited afterward. [Frozen protocol at 151a374](../../protocols/signed_drive_battery_v1.json)

The download is 446,404,182 bytes with SHA-256 `b4bdaf590b45c2e784174d1ad6e1556cac7b806fe5c0472092112fba46e96675`. The deposited MD5 is `4c140b2223fbd31c5f17f6c4ff470d9e`. NASA's archive includes Brian Bole's protocol notes in `README_RW_ChargeDischarge_RT.Rmd`. The battery data are attributed to B. Bole, C. Kulkarni, and M. Daigle and distributed in NASA's Zenodo deposit under CC BY 4.0. [NASA data and license](https://zenodo.org/records/15277374)

With the repository dependencies installed, run from the study checkout. Replaying reopens all four original MATLAB files and compares the decision ledger, current audit, and summary byte for byte.

```sh
curl -fL 'https://data.nasa.gov/docs/legacy/ames/1.Battery_Uniform_Distribution_Charge_Discharge_DataSet_2Post.zip' -o ../time-arrow-nasa-random-walk-1.zip
.venv/bin/python scripts/run_signed_drive_battery.py --archive ../time-arrow-nasa-random-walk-1.zip --verify
```

The ledger records method-specific eligibility, archive step number, actual times, voltage readings, both presentation scores and rule credits. The current audit records median amperes separately for each eligible decision. The summary includes the four individual file hashes and all cell-level accuracies. [Decision ledger](decisions.jsonl) · [Current audit](current_audit.jsonl) · [Summary](summary.json)
