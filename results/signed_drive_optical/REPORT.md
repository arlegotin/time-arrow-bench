# Can the bead tell how it reached the same laser power?

A bead held by an optical trap wanders farther when the trap is loose. If the laser tightens the trap quickly, the bead takes time to settle. That delay gives a way to distinguish **a real compression** from **an expansion played backwards**, even though the laser power rises in both presentations. We gave the larger mean squared bead displacement to the real compression. With 32 bead readings the rule ranked the two histories correctly in **55.7–80.7%** of within-recording comparisons. Two readings gave **52.7–78.8%**. The four results come from two beads, each measured at one drive amplitude and two speeds. [Source experiment](https://doi.org/10.1140/epjp/s13360-025-07181-4) · [Data and calibration notebooks](https://doi.org/10.5281/zenodo.17201161)

![Correct ranking at each amplitude and speed for two bead scores and the timing control](orientation.png)

## What 32 bead readings added

A random choice would rank the pair correctly 50% of the time. Here the percentage is the fraction of all possible compression–expansion pairings in the evaluation portion of the **same file** for which the score is larger on compression, counting ties as half. This is the empirical area under the ROC curve (AUC). The adjacent-pair column compares consecutive ramps from the same cycle. The 100 calibration cycles at the start of each file are excluded from both calculations.

| Bead and final stiffness | Ramp duration | Held-out cycle pairs | 32 bead readings | 2 bead readings | Gain from 30 extra reads | Adjacent pairs, 32 reads | Power mismatch alone¹ |
|---|---:|---:|---:|---:|---:|---:|---:|
| A, 2× initial | 0.1 relaxation times | 896 | 60.55% | 60.01% | +0.54 pp | 62.17% | 50.60% |
| A, 2× initial | 2.0 relaxation times | 898 | 55.65% | 52.70% | +2.95 pp | 54.01% | 50.29% |
| B, 11× initial | 0.1 relaxation times | 898 | 80.75% | 78.82% | +1.93 pp | 81.18% | 51.11% |
| B, 11× initial | 2.0 relaxation times | 898 | 65.84% | 61.69% | +4.15 pp | 66.04% | 50.38% |

¹ This prespecified diagnostic compares the mean measured power at the 32 selected samples and credits whichever sign does better. Each sample on a ramp is chosen near the same indicated power as its counterpart. A second comparator used uncalibrated detector voltage squared about a common training center. Its four AUCs were 60.66%, 55.74%, 80.85% and 65.72%, in table order. [Frozen primary protocol, commit ad8c847](../../protocols/signed_drive_optical_v1.json) · [All results and exact counts](summary.json) · [Per-pair scores and selected indices](decisions.csv.gz)

The primary score averages squared displacement. Reversing the same list of calibrated displacements leaves that average unchanged. It succeeds here because the two records come from **different physical histories**, each observed at the same set of power levels. This comparison measures memory of the imposed protocol. It does not by itself orient an isolated trace, establish a stationary arrow, or measure entropy production. The result is consistent with the physical lag described by the source experiment.

## How much information did the apparatus give away?

After seeing the primary results, we checked whether the *timing* of the samples or small discrepancies throughout the power waveform identified the history. Separately for each file, we fitted four fixed linear classifiers on the 100 reserved calibration pairs and used the original held-out pairs for all comparisons. None received absolute time, file IDs, or a label indicating which leg came first. The fixed classifiers and inputs were recorded in commit `7e3940f` before fitting. These comparisons reuse the primary evaluation data. [Exploratory protocol](../../protocols/optical_drive_waveform_sensitivity.json) · [Instrument models, splits and scores](waveform.json)

| Bead / ramp | Power samples | Timing only | Power + timing | Power + timing + bead | Gain from adding bead to that model |
|---|---:|---:|---:|---:|---:|
| A / fast | 49.96% | 58.44% | 56.07% | 59.01% | +2.94 pp |
| A / slow | 50.87% | 50.09% | 51.19% | 52.29% | +1.11 pp |
| B / fast | 45.58% | 69.78% | 56.22% | 57.80% | +1.58 pp |
| B / slow | 49.02% | 57.53% | 53.88% | 59.52% | +5.64 pp |

Instrument timing reached **69.8%** on the fast, strongly driven record. In that condition the simple bead score reached **80.7%** and the fitted model with all features reached **57.8%**. Adding features and fitting weights on 100 pairs can produce a worse ranking. The positive gain over the specified power-plus-timing classifier is descriptive. These comparisons leave open how well a better instrument-only model would do on a new preparation.

## Controls, acquisition and limits

- **Constant-power check.** Near the end of each high-power plateau we used 32 bead readings from each of two adjacent intervals. The earlier interval had greater mean squared displacement in 47.4%, 49.2%, 51.1% and 50.2% of eligible pairs. The denominators were 896, 883, 898 and 898. Fifteen plateaus in the second condition failed the fixed power threshold. Constant-power periods can retain relaxation from the preceding ramp.
- **Orienting an individual ramp with its command sign known.** For compression, the bead-only early-versus-late squared displacement rule scored 53.2%, 54.8%, 72.7% and 84.5%. For expansion it scored 50.4%, 58.7%, 57.1% and 79.0%. The measured drive itself gave the correct order on all 7,180 legs, as expected from the ramp selection. This is a different task from comparing two histories at matched power.
- **Information cost.** The 2 and 32 counts refer to bead readings *per test leg*. Alignment used the full 100 kHz power-monitor signal (26,056,264 reads across four files). Estimating the two detector centers per file used 1,699,663 bead readings in the reserved calibration intervals. The raw experiment recorded both channels continuously. These results concern retained response data after calibration.
- **Calibration and replication.** The source authors report a laser-power-dependent detector gain and distinct particles for the two amplitudes. We applied the published amplitude-specific gain coefficients and linearly interpolated the two training centers. Axial bead motion or electronic response can affect this approximation. The four files come from two reported particle groups on one apparatus. Independent chamber preparations and same-amplitude cross-bead reproducibility are unverified. Thousands of within-bead cycles cannot give a population confidence interval across preparations. [Source manifest and hashes](../../inputs/optical_drive_17201161.json) · [Design for a replication](../../docs/PROSPECTIVE_ACQUISITION.md)

## Reproduction

From the checkout, use the Python 3.12 environment and locked dependencies described in the [study instructions](../../docs/OBSERVING_IRREVERSIBILITY.md). The downloader retrieves four compressed members from the remote archive, about 211 MB transferred and 417 MB uncompressed. Each member is verified against a pinned SHA-256. These commands create a cache beside the checkout and regenerate both comparisons from the original detector data.

```sh
.venv/bin/python -m scripts.fetch_optical_drive --cache ../time-arrow-optical-cache
.venv/bin/python -m scripts.run_signed_drive_optical --cache ../time-arrow-optical-cache --verify results/signed_drive_optical
.venv/bin/python -m scripts.check_optical_waveform --cache ../time-arrow-optical-cache --verify results/signed_drive_optical/waveform.json
.venv/bin/python -m scripts.plot_signed_drive
```

A separate [four-cell battery experiment](../signed_drive_battery/report.md) used the cycler's recorded charge/discharge direction to orient individual voltage traces. With both source datasets available, a clean public export can replay both studies with `python scripts/verify_public_release.py --root . --optical-cache ../time-arrow-optical-cache --battery-archive ../time-arrow-nasa-random-walk-1.zip`.
