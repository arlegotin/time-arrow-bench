# Reading the direction of measured colloid motion

The median held-out change in phase-only orientation accuracy was **-1.9 percentage points** when a budget of 32 position readings per trajectory was allocated to bursts instead of sparse pairs. The corresponding median change against the development-selected sparse comparator (`sparse.sine`) was **-1.9 points**. The prespecified numerical screen **failed**.

The optical field has a 4.135 µm period. The primary score uses position modulo one period and the mean sine of 3 s phase increments. Sparse pairs give 16 increments. Four bursts give 28. Every schedule spans 558 s. Increasing phase was scored in the direction determined from the development-date unwrapped current (axis sign -1). A tie earns half credit. Each displayed percentage is the fraction correctly oriented within a recording, averaged equally over segments of each parent recording and then over parents on the same date. The driven files share preparation 2411. These are conditional accuracies on archived tracks, with exactly three held-out measurement dates. Dates in the tables use DDMM.

![Phase-only orientation accuracy by date](orientation.png)

## Held-out accuracy

| Date | Condition | Eligible / parsed / workbook tracks | Sparse sine | Burst sine | Regular sine | Sparse principal | Burst principal | Regular principal | Sparse sector | Burst sector | Regular sector | Unwrapped endpoint |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2911 | driven | 354/354/354 | 53.1% | 51.2% | 54.7% | 52.3% | 52.6% | 50.7% | 50.9% | 52.0% | 49.1% | 49.8% |
| 2911 | passive | 108/108/108 | 46.3% | 54.6% | 44.4% | 50.0% | 50.9% | 47.2% | 53.7% | 57.9% | 44.4% | 48.1% |
| 3011 | driven | 300/300/300 | 59.8% | 65.4% | 62.6% | 53.3% | 63.9% | 58.3% | 53.0% | 64.4% | 50.8% | 73.9% |
| 3011 | passive | 107/107/107 | 62.6% | 49.5% | 43.9% | 53.3% | 49.5% | 44.9% | 63.1% | 50.0% | 51.4% | 47.7% |
| 0112 | driven | 245/245/245 | 65.8% | 62.2% | 68.3% | 61.2% | 66.0% | 63.8% | 54.5% | 56.9% | 63.4% | 74.5% |
| 0112 | passive | 99/99/99 | 47.5% | 51.5% | 49.5% | 55.6% | 48.5% | 52.5% | 52.5% | 43.9% | 50.5% | 48.5% |

Across the three dates, the highest descriptive equal-date mean for a phase-only rule was 61.9% (regular.sine). This ranking uses the held-out results. The prespecified comparison above uses only the sparse rule selected on 2811. Unwrapped endpoint displacement uses the full position coordinate and has the same value under all schedules.

## Passive controls and acquisition sensitivity

| Date | Sparse sine | Burst sine | Regular sine | Eligible / parsed |
|---|---:|---:|---:|---:|
| 0112 | 47.5% | 51.5% | 49.5% | 99/99 |
| 0611 | 53.1% | 54.9% | 55.8% | 113/113 |
| 0711 | 40.4% | 54.5% | 48.5% | 99/99 |
| 0911 | 42.7% | 46.0% | 47.6% | 124/124 |
| 1411 | 53.2% | 46.0% | 46.8% | 126/126 |
| 1611 | 49.8% | 48.3% | 49.7% | 244/244 |
| 1711 | 35.5% | 47.3% | 48.4% | 93/93 |
| 2911 | 46.3% | 54.6% | 44.4% | 108/108 |
| 3011 | 62.6% | 49.5% | 43.9% | 107/107 |

Median held-out driven burst-minus-sparse change using each calibration setting.

| Setting | Signed sine, pp | Sector current, pp |
|---|---:|---:|
| nominal | -1.9 | +2.4 |
| half_sector | -1.9 | +0.3 |
| short_period | -1.9 | +4.8 |
| long_period | -1.9 | -0.1 |

The half-sector offset changes only the sector comparator. The other sensitivities use 99% or 101% of the nominal optical period. Complete method-by-date sensitivities are in [accuracy.json](evaluate/accuracy.json).

| Date | Burst minus sparse sine, pp | Burst minus selected sparse, pp | Driven parents / segments |
|---|---:|---:|---:|
| 2911 | -1.9 | -1.9 | 2/4 |
| 3011 | +5.6 | +5.6 | 2/3 |
| 0112 | -3.7 | -3.7 | 2/3 |

## Orienting a target track with a separate reference particle

After the development files showed opposite camera currents, a second protocol was frozen in local commit `8776803` before evaluating the other dates. For each recording, a hash of eligible particle IDs selected one reference before scores were read. Two chronological unwrapped endpoint positions of that particle set a direction. The reference was excluded from every accuracy calculation. All methods use the same reference and the same remaining tracks, with the same rule on passive recordings. The extra cost is two unwrapped positions per recording in addition to the 32 phase readings per target.

| Date | Eligible / scored, both conditions | Extra reference reads | Driven sparse sine | Driven burst sine | Gain, pp | Driven regular sine | Driven regular principal | Driven unwrapped | Passive burst sine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2911 | 462/457 | 10 | 72.3% | 79.3% | +7.0 | 78.8% | 74.5% | 99.1% | 44.9% |
| 3011 | 407/403 | 8 | 71.1% | 78.1% | +7.0 | 77.3% | 69.8% | 98.4% | 49.1% |
| 0112 | 344/340 | 8 | 77.3% | 79.6% | +2.2 | 79.4% | 71.9% | 98.8% | 48.0% |

The target is the orientation of a separately presented particle track, given a reference particle whose chronological orientation is known. Reversing the entire movie flips both signs together. Shared motion can correlate two passive particles, so this endpoint alone cannot establish microscopic irreversibility or a 5% false-positive rate. The reference measures a camera-frame current and supplies no independent actuator label. [Supplemental protocol](../../protocols/colloid_reference_v1.json) · [Reference IDs and costs](reference/evaluate/reference_tracks.csv) · [All date-level comparisons](reference/evaluate/accuracy.json).

## Development and recording checks

On 2811 the mean unwrapped endpoint velocities were -0.01464 µm/s under drive and 0.00011 µm/s under passive conditions. The source paper reports on the order of 12 spatial periods of transport per half hour under drive. The archive reports a stage velocity of 0.053 µm/s. The velocities above describe particles over the centered window. The separate full-recording estimates in the three driven development files were about −0.029, −0.029 and +0.029 µm/s (463a, 464a and 464b). The native sign pooled across files therefore understates transport magnitude. The public metadata label each file as driven and supply no signed actuator direction. The primary test uses a single camera-axis sign. A time-forward track moving in the opposite camera direction can score as reversed. The trained sign is an assumption of that measurement rule.

The extraction requires all 84 frame positions in the union of the three schedules, with no interpolation. Each individual scoring rule gets 32. For two equally central starts the last choice is deterministic from the recording name and a frozen hash, independent of coordinates. The physical results have no randomization p-value. The source positions come from full-rate tracking. A camera taking only the retained readings could give different localization or identity errors. The archive contains complete frame sequences for all 1,224 passive tracks and all 1,168 driven tracks. Edge exclusions and recorded dropout were zero in both groups. The archive cannot quantify detections or tracks discarded by the original tracking pipeline. The eligibility ledger includes all supplied particle IDs. The source MD5 and SHA-256, frame range, three temporal occupancy histograms, transport and dropout by thirds, and edge statistics are stored per recording.

Every matched recording passed the gross trend and eligibility screens. These finite checks permit residual drift.

## Evidence and replay

The two stages retain per-track scores, eligibility decisions, recording and date summaries, and hashes. Each source file was checked against the public archive. Replay reads the original coordinates and rebuilds both stages. Use Python 3.12 with the repository's locked dependencies and run the commands from the study root.

```sh
PYTHONPATH=src .venv/bin/python -m scripts.fetch_colloids
cache_dir=$(.venv/bin/python -c 'from scripts.fetch_colloids import default_cache; print(default_cache())')
PYTHONPATH=src .venv/bin/python -m scripts.run_colloid_transfer --verify results/colloid_transfer --cache "$cache_dir"
PYTHONPATH=src .venv/bin/python -m scripts.colloid_reference --verify results/colloid_transfer
PYTHONPATH=src .venv/bin/python -m scripts.report_colloid_transfer results/colloid_transfer
```

Source data by Dieball, Mohebi-Satalsari, Zuccolotto-Bernez, Egelhaaf, Escobedo Sanchez and Godec, CC BY 4.0. [Data and file checksums](https://doi.org/10.5281/zenodo.13908799) · [Experimental methods](https://doi.org/10.1039/D4SM01189A) · [Development freeze](develop/freeze.json) · [Held-out decisions](evaluate/triage.json) · [Eligibility](evaluate/eligibility.csv) · [Per-recording diagnostics](evaluate/recordings.json) · [Per-recording accuracy](evaluate/recording_accuracy.csv)
