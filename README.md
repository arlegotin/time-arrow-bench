# When four sites hide the arrow of time

Imagine watching four lights on a square. Whenever a light switches on, it switches its two neighbors off. A single event can turn **two opposite lights into one**. Playing that event backward would require one event to switch two lights on.

Now put a counter in front of the square and record only the number of lights on. Once the system has settled, the whole count history has exactly the same probability law as the count history of a reversible system. You could leave the counter running forever and it still couldn't tell you which system you're watching.

**Time Arrow Bench** uses that square as a known-answer test for time-series methods. It lets you change what the observer sees while holding the system fixed. Keep the labels and you can ask a second question. If you have only so much time to watch, does taking more snapshots help?

## What changed when we sampled faster

At the same short recording duration, overlap detection jumped from **548 of 1,000 to 1,000 of 1,000** simulated recordings. The two schedules saw the same four sites on the same trajectories. One used 128 widely spaced pairs and the other used 4,799 overlapping pairs. Each pair looked across the same time gap. The overlap gain was **45.2 percentage points** (95% interval 41.2–48.8).

| Test | Detections with sparse → dense sampling | False positives with sparse → dense sampling |
|---|---:|---:|
| Overlap | 548 → 1,000 | 47 → 37 |
| Bowker | 428 → 1,000 | 48 → 48 |
| Detailed balance | 426 → 1,000 | 50 → 48 |

Each count is out of 1,000 recordings. We calibrated each schedule on whole trajectories from the specified reversible control, so overlapping pairs could stay dependent. At the longer duration, sparse sampling already detected asymmetry in more than 99% of recordings with all three tests. This is a fixed-time result for a known model and control. Dense sampling used more snapshots. [Full v0.2 report](results/dense_recording/REPORT.md) · [Thresholds and intervals](results/dense_recording/summary.json)

## What survives the measurement

| What the test gets | What happens |
|---|---|
| **Two labeled snapshots**, gap 0.288, 512 pairs | Detailed balance and conditional Bowker each detected **197/200**. The overlap statistic detected **199/200**. All three passed the preset 80% power target. |
| **Only the total count** | The reversible control and the irreversible process produce the same count histories. A longer count record gives you more of the same information. |
| **One site bit from each snapshot** | All isolated two-bit laws in the unit-rate square are time-symmetric. The restricted two-bit test detected **7/200** at the reference gap. Joint snapshots across multiple sites can carry information that those individual pairs miss. |
| **Two labeled snapshots**, gap 2, 2,048 pairs | Detailed balance detected **10/200**. The model gives an upper power bound of **19.55%** for any test at that budget that limits false positives to 5% on the matched control. |

![Detection rates on the four-cycle at three gaps and three sample budgets. The ordinate shows rejection probability. At the reference gap the full-state methods reach around 98–100 percent with 512 pairs. At gap 2 they stay near five percent and below the analytic ceiling.](results/figures/c4_power.png)

The primary Wilson intervals were **95.7–99.5%** for detailed balance and Bowker and **97.2–99.9%** for overlap. On 400 datasets from the matched reversible control, the three methods rejected 27, 28, and 14 times respectively. All passed the prespecified calibration screen. None of the 101 null alarms fired across the full study. These are dataset-level detection rates, with the three full-state methods evaluated on the same observations. [Full report](results/REPORT.md) · [All 150 method-by-condition rows](results/tables/operating_points.csv) · [Null checks](results/tables/null_calibration.csv)

## Why the control matters

The square has six possible occupied configurations in stationarity, four single lights and two opposite pairs. Each occurs with probability 1/6. Our reversible control redraws from those same six configurations at rate 3. In the original process, one occupied site becomes two at rate 1, and two become one at rate 2. In the redraw control, a third of the redraws land on a pair and two thirds land on a singleton. Its count changes at exactly the same rates. That gives the two systems the same **whole count trajectory**, including the waiting times.

With labels, you can count how many sites the snapshots share. The overlap statistic multiplies that number by the difference in occupancy between the two snapshots. Swapping the snapshots flips its sign. We compare it with a conventional symmetry test and the official `irreversibility==1.4.0` detailed-balance statistic. For the full-state tests, we calibrate with within-pair swaps on independently sampled pairs. The overlap witness also gives an exact reference power for this square, which lets us check the simulation against a calculation. [Analytic checks](results/tables/analytic.json) · [Comparator and calibration details](results/REPORT.md)

## What you can reuse

- **Two datasets for trying your own test.** The [irreversible fixture](results/fixtures/dsp/) and its [reversible control](results/fixtures/refresh/) each contain 512 independent pairs of the four-site snapshots. Each `observations.npz` stores the two masks per pair in `starts` and `ends`. If you try your own test, share the scores and how you calibrated them. [Open a GitHub issue](https://github.com/arlegotin/time-arrow-bench/issues)
- **A map of where the tests lose power.** At the very short gap 0.02 and 512 pairs, detailed balance detected 126/200. At the reference gap it detected 197/200. The graph controls also show how changing event rates can restore a two-bit signal.
- **A benchmark with ground truth and a complete record.** The 5,000-dataset run covers 30 conditions. The archived replay rebuilt 5,000 count tables and all 25,000 observed scores. The two fixed fixtures have separate p-value replay records.

The v0.1 study used a dependence bound for widely separated windows in a single recording. The v0.2 study adds a way to compare dense and sparse acquisition under a specified reversible trajectory model. [v0.1 report](results/REPORT.md) · [v0.2 protocol](docs/superpowers/specs/2026-12-02-dense-recording-design.md)

## Try it

The recorded environment was native arm64 Python 3.12.9 on an Apple M3 Max. From the repository root:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.lock.txt
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python scripts/verify_public_release.py --root .
.venv/bin/python -m scripts.run_dense_recording --verify results/dense_recording
```

The first check rebuilds the two fixture scores. The second rebuilds the dense-recording analysis from both schedules' count tables across 7,998 trajectories. For the audit of all 5,000 original datasets, extract the release bundle and run the first check with `--full` from the extracted root. [Download the v0.2 evidence bundle](https://github.com/arlegotin/time-arrow-bench/releases/tag/v0.2.0)

## Credit and reuse

**Time Arrow Bench by Artem Legotin.** Cite version **0.2.0**, DOI **10.5281/zenodo.24774211**, for the study of dense recordings. The original comparison also has its own citation, version **0.1.0**, DOI **10.5281/zenodo.24763142**. Original software uses **AGPL-3.0-only**. Original writing, figures, and results use **CC BY 4.0**. Development, analysis, and editing used AI assistance under the project owner's direction. [v0.2 DOI](https://doi.org/10.5281/zenodo.24774211) · [v0.1 DOI](https://doi.org/10.5281/zenodo.24763142) · [Citation file](CITATION.cff) · [License scope](LICENSING.md) · [Prior work](THIRD_PARTY_NOTICES.md)
