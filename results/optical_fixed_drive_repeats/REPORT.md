# The drive clock reveals which way the laser was changing

Ten additional public recordings used the same fast optical drive. A classifier that saw only the times at which the laser reached specified power levels ranked a real compression above a reversed expansion in **98.59%** of comparisons. Including the bead raised the figure to **99.18%**, an average gain of **0.58 percentage points**. The bead alone scored **78.75%**. The five-point improvement specified before scoring was out of reach on these files: even a perfect rule could gain only 1.41 points on the selected instrument baseline.

These are results from **9,981 evaluation cycle pairs in ten recordings**, all in one documented bead/amplitude group. The archive identifies no separate chamber for these files. The independently prepared chamber endpoint has no eligible sample count in this data. [Original measurements and notebooks](https://doi.org/10.5281/zenodo.17201161) · [Experimental methods](https://doi.org/10.1140/epjp/s13360-025-07181-4)

## The fixed-drive test

Both displayed paths go from low to high power. One comes from a real compression and the other from playing an expansion backwards. Accuracy here means the fraction of all possible compression–expansion pairings within one file ranked correctly, with half credit for ties (AUC). The final average weights each file equally.

The program finished at eleven times its initial stiffness. Each ramp lasted 0.1 initial relaxation times. Only version 0 had been used for the earlier study. Its first 100 aligned cycles calibrated the detector. Of the remaining 898, the first 449 trained two candidate instrument classifiers and the next 449 determined which one would be used. Timing alone scored 98.80% on that selection block, compared with 97.18% for timing and measured power together. Both specifications were refit on all 898 cycles. The higher-scoring timing rule became the instrument baseline.

The timing features are the 31 unsigned intervals between the 32 retained power levels, plus the total 5–95% crossing time. Every leg is presented in order of increasing power. Absolute time, run number, class label, signed interval and bead position are absent from this score. The combined rule adds the selected timing score and the bead's mean squared displacement after standardizing each on version 0. The destination files supply their own power-monitor percentiles solely for alignment. The detector calibration, weights, feature choice, scaling and score direction all transfer from version 0.

| Recording | Cycle pairs | Timing only | Timing + power | Bead, 2 reads | Bead, 32 reads | Timing + 2 bead reads | Timing + 32 bead reads | Gain over timing (pp) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 998 | 97.75% | 98.40% | 77.42% | 78.27% | 98.84% | 98.87% | +1.12 |
| 2 | 998 | 98.66% | 99.21% | 78.38% | 78.86% | 99.21% | 99.29% | +0.63 |
| 3 | 998 | 97.98% | 98.12% | 78.87% | 79.81% | 98.88% | 98.90% | +0.92 |
| 4 | 998 | 98.38% | 98.88% | 77.66% | 78.85% | 99.01% | 99.14% | +0.76 |
| 5 | 998 | 98.65% | 98.95% | 78.35% | 78.46% | 99.13% | 99.17% | +0.52 |
| 6 | 998 | 98.80% | 99.02% | 79.60% | 80.93% | 99.24% | 99.28% | +0.47 |
| 7 | 999 | 99.02% | 99.05% | 76.37% | 77.11% | 99.22% | 99.28% | +0.26 |
| 8 | 998 | 98.86% | 98.98% | 76.81% | 78.22% | 99.20% | 99.27% | +0.41 |
| 9 | 998 | 99.22% | 99.20% | 76.28% | 76.84% | 99.27% | 99.33% | +0.12 |
| 10 | 998 | 98.62% | 98.52% | 79.35% | 80.12% | 99.17% | 99.26% | +0.64 |

The gain was positive in all ten files, ranging from +0.12 to +1.12 points. The prespecified screen required an equal-file mean gain greater than five points and positive gains in at least eight files. **The screen failed.** As a separate diagnostic, scoring adjacent ramps from the same cycle gave 99.88% for timing and 99.78% with 32 bead readings. The earlier-versus-later constant-power check scored 48.94%. Evaluation alignment used 42,399,970 power-monitor readings. Seven unmatched leading expansions were excluded. The 10,979 full retained cycle segments including development had distinct raw two-channel SHA-256 values. This check identifies exact duplicates only. [Frozen transfer protocol, ecae8b4](../../protocols/optical_fixed_drive_repeats_v1.json) · [Exact counts, selection and fitted weights](summary.json) · [Scores and raw segment identifiers](cycles.csv.gz)

The earlier report's 69.78% timing result used the first 100 version-0 pairs to fit the instrument classifier. That fit scores 73.01% on the ten additional files when evaluated unchanged. The new fit used 898 post-calibration version-0 pairs and transferred at 98.59%. Both the number of training pairs and the part of the recording they covered changed. [Earlier instrument comparison](../signed_drive_optical/REPORT.md)

## A timing difference smaller than one sample interval

The total ramp width had the largest absolute weight in the fitted timing classifier. In a **post hoc** diagnostic, we measured only the time it took the smoothed monitor signal to traverse a fixed range. The direction of the rule came from development data: shorter indicated compression. Integer 5–95% widths typically took 107 samples on compression and 108 on expansion. This single integer width ranked the histories correctly in 92.21% of comparisons.

Linearly interpolating the threshold crossings between samples gave mean 10–90% crossing times of **939.58 μs on compression and 948.88 μs on expansion**. The gap was **9.30 μs**, at a sampling interval of 10 μs. This one timing feature scored **99.97%** averaged across the evaluation files. Interpolated 5–95% width scored 99.92%. Both interpolated rules scored 100% on adjacent-cycle comparisons. Fractional crossing times are estimates from the recorded waveform. The archive cannot separate the effects of command generation, actuation, photodetection, digitization or preprocessing. These diagnostic values reuse recordings already examined and are outside the frozen improvement screen. [Per-recording ramp widths, ties and ranks](timing_width.csv)

![Compression and expansion duration distributions measured using the laser-power photodiode](timing_width.png)

The figure shows the 9,981 evaluation ramps of each kind. It pools cycles for visualization. The reported ranking metrics weight each recording equally.

## Can we match away the timing difference in software?

An exploratory check used the public files to find actual compression and expansion ramps recorded with similar clocks. We set the matching rules after the width diagnostic and before computing the matched outcomes. Comparisons are within each file and between different cycles. Selection uses the power monitor alone. “Disjoint” means each recorded leg can be used at most once in the matched pairs. Even disjoint legs can share a bead and recording. [Matching protocol, 835fd7e](../../protocols/optical_timing_overlap.json) · [Per-file keys, eligible counts and score outcomes](overlap.json)

| Instrument characteristics required to match | Possible cross-cycle comparisons | Max. disjoint leg pairs | Files with matches | 32-read bead AUC | Residual fractional-duration AUC |
|---|---:|---:|---:|---:|---:|
| None | 9,952,056 | 9,981 | 10 | 78.75% | 99.97% |
| Same whole-sample ramp width | 1,464,629 | 1,843 | 10 | 79.51% | 99.87% |
| Same width and all 31 sampling gaps | 27,020 | 436 | 10 | 81.90% | 99.77% |
| Also same interpolated 10–90% duration rounded to 1 μs | 99 | 27 | 9 | 79.05% | 73.68% |

The AUC columns weight each file with at least one match equally. Under the strictest rule, only 38 compressions and 62 expansions could be matched at all. No match survived in recording 7, and 47 of the 99 possible comparisons came from recording 1. Counting every comparison equally gave 87 bead wins out of 99 and 57 shorter-width wins out of 99. These figures differ from the equal-file estimates because the contributing recordings and legs have unequal weights.

Matching all integer timing inputs makes the frozen timing-only classifier tie by construction. The fractional-duration diagnostic still scores 99.77% at that tier. Even in the strictest, thinly supported subset, equal rounded duration leaves a residual timing difference. The archive is therefore useful as a test of whether a detector mistakes the drive waveform for bead information. It offers little support for estimating a bead-specific gain with the waveform balanced. The experiment is retrospective and driven. It does not estimate microscopic entropy production.

## Scope of the source search

The authors assign different beads to the two amplitude datasets. Within a condition the acquisition code loops over numbered files. It supplies no mapping from those numbers to bead, chamber, preparation, day or acquisition chronology. The earlier public deposit contains the same 198 protocol arrays: uncompressed sizes and ZIP CRC-32 values agree with the canonical archive. The companion study reports the same physical drive and deposits derived work values, without the two raw detector channels or a chamber manifest. The accessible repeat recordings support a same-setting instrument check. They do not establish a replication across independently prepared chambers. [Earlier deposit](https://doi.org/10.5281/zenodo.17015366) · [Canonical archive](https://doi.org/10.5281/zenodo.17201161) · [Companion deposit](https://doi.org/10.5281/zenodo.19705797)

## Reproduce locally from public data

Use the locked Python environment described in the [study instructions](../../docs/OBSERVING_IRREVERSIBILITY.md). The downloader retrieves only the eleven fixed-drive members, verifies their SHA-256 hashes and reuses a verified version 0. They occupy 746,240,880 bytes uncompressed. The original source data are CC BY 4.0. [Source manifest, member checksums and attribution](../../inputs/optical_fixed_drive_repeats.json)

```sh
.venv/bin/python -m scripts.fetch_optical_repeats --cache ../time-arrow-optical-cache
.venv/bin/python -m scripts.run_optical_fixed_drive_repeats --cache ../time-arrow-optical-cache --verify results/optical_fixed_drive_repeats
.venv/bin/python -m scripts.diagnose_optical_ramp_width --cache ../time-arrow-optical-cache --verify results/optical_fixed_drive_repeats/timing_width.csv --figure results/optical_fixed_drive_repeats/timing_width.png
.venv/bin/python -m scripts.check_optical_timing_overlap --cache ../time-arrow-optical-cache --verify results/optical_fixed_drive_repeats/overlap.json
```

A compact public export can replay these checks with `python scripts/verify_public_release.py --root . --optical-repeats-cache ../time-arrow-optical-cache`.
