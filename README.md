# Time Arrow Bench

**When four lights hide the arrow of time**

Put four lights on a square. Each has its own independent clock, averaging one ring per unit time. When a clock rings, its light turns on and its two neighbors turn off. One event can take the square from `1010` to `0100`. You can't make the reverse move in one event. The system has a direction in time.

Now record only **how many** lights are on. Once the system has settled, the entire count history has exactly the same probability law as the count history of a reversible system, down to the waiting times. You can keep counting forever and still get no evidence about which system you're watching.

Time Arrow Bench is a known-answer test for methods that ask whether a recording looks statistically different when played backward. The square is small enough to solve by hand. The experiments show how much of that answer you can recover from different measurements.

## Can the same idea read the direction of real retinal activity?

We trained on 13 public mouse retinal recordings and tested on all 11 control recordings from a second study. Given a minute played forward and backward, the original rule tracking which cells stayed active picked the correct direction **62.7%** of the time. A rule using only the number of active cells also reached **62.7%**, scoring above chance in every held-out recording. Adding cell overlap to that count rule scored **59.7%**. The count trace carries direction in these recordings, even in minutes that start and end at the same count. [Retinal results, figure and replay commands](results/retinal_waves/REPORT.md) · [Frozen protocol](protocols/retinal_waves_v1.json)

## Which measurements transfer to a physical experiment?

A new study proves which subsets of graph sites reveal direction and tests three 32-reading schedules on measured colloidal particles. The original fixed-camera-sign comparison failed its held-out improvement criterion. With a separate particle to establish the local direction, bursts gained 2.2–7.0 points over sparse pairs across three dates; regular sampling came within one point of bursts on each. Unwrapped target endpoints reached 98.4–99.1% orientation accuracy with the same reference. [Study and replay commands](docs/OBSERVING_IRREVERSIBILITY.md) · [Physical results](results/colloid_transfer/REPORT.md) · [Sensor-placement proof](docs/SENSOR_PLACEMENT.md)

Two further archives have independent measurements of the drive. In an optical trap, a bead's displacement distinguished compression from reversed expansion at matched laser power in **55.7–80.7%** of comparisons on two beads. Timing of the instrument readings alone reached **69.8%** in the strongest condition. In four battery cells, two voltage readings and the known cycler command correctly oriented **8 of 8** reference pulses. During all eight following zero-current rests, the voltage change reversed sign. [Optical results and apparatus controls](results/signed_drive_optical/REPORT.md) · [Battery results](results/signed_drive_battery/report.md) · [Independent-preparation study design](docs/PROSPECTIVE_ACQUISITION.md)

At one fixed drive setting, the optical archive contains ten further recordings. A model trained on the original recording scored **98.59%** using instrument timing alone and **99.18%** after adding the bead. Compression crossed the middle 80% of the power range about **9.30 μs faster** on average. These recording-level results explain why the data are a demanding control for any claim about what the bead contributes. [Fixed-drive comparison and timing controls](results/optical_fixed_drive_repeats/REPORT.md)

## Did the test miss the arrow, or did the measurement lose it?

| What changes | What the follow-up measures |
|---|---|
| **Use both kinds of directional transition.** | At the short gap, a statistic designed from the four-light model detected asymmetry in **976/1,000** datasets. Detailed balance detected **590/1,000** on the same pairs. On the matched reversible control, the two tests rejected **24/1,000** and **53/1,000**. |
| **Wait longer between the two snapshots.** | At the long gap with 2,048 labeled pairs, the best two-sided rule for the specified pair-matched null and the two equally weighted directions has just **5.43% power** at 5% size. It has access to the exact probability tables. |
| **Move the same 256 readings into bursts.** | Overlap detection on the four lights rose from **62.1% to 86.7%** at the same duration, read count, and pair lag. Both schedules were calibrated against two specified reversible path models. |
| **Measure one bit on a seven-light ring.** | Ask whether exactly two lights are on. Three evenly spaced readings are blind. Move the middle reading earlier or later and the probability of `111` changes under the two reflected schedules. Four evenly spaced readings also reveal the arrow, though at 2,048 independent episodes even a test with the exact law has at most **11.58% power** against the matched word control. |

The short-gap result measures information the conventional statistics leave unused on this model. The seven-light result separates the existence of an arrow from the number of readings needed to detect it. [Full follow-up report and replay commands](results/detectability_frontier/REPORT.md) · [Seven-light proof](docs/SEVEN_LIGHTS.md)

## What survives in the original comparison

| What you record | What the benchmark finds |
|---|---|
| **The total count over time** | The whole record has the same law in both models. Every count-only test has the same chance of rejecting either model. |
| **One site bit from each snapshot** | Every isolated two-bit law is symmetric under time reversal. The prespecified two-bit test detected **7/200** at the reference lag. |
| **Which sites are lit**, 512 independent pairs, gap 0.288 | Detailed balance and Bowker each detected **197/200**. Overlap detected **199/200**, against **99.49% exact power** for its sign test. |
| **Which sites are lit**, 2,048 independent pairs, gap 2 | Detailed balance and Bowker each detected **10/200**. The original upper bound was **19.55% power** for any test with at most 5% false positives on its reversible redraw control. |
| **Which sites are lit**, one short recording sampled densely | At the same duration and pair gap, overlap detection rose from **548/1,000 to 1,000/1,000**, while reversible rejections went from **47/1,000 to 37/1,000**. |

## Where the information goes

**Counting erases it exactly.** In stationarity the six possible configurations are equally likely. Four have one light on and two have opposite pairs on. In the clock process, a singleton becomes a pair at rate 1 and a pair becomes a singleton at rate 2. A reversible model redraws one of the six configurations at rate 3. One third of the redraws give a pair and two thirds give a singleton. That gives the very same count rates and therefore the same count path law.

**Labels preserve an imbalance.** For two snapshots, multiply the change in the number of lit sites by the number of sites that stayed lit. Specifically, use the number lit in the first minus the number lit in the second, times the overlap. Swapping the snapshots flips the score. For an observation gap $t$, its mean is

$$
-\frac{2}{3}\left(e^{-3t}-e^{-4t}\right).
$$

The magnitude peaks at $t=\log(4/3)$ and falls toward zero as the snapshots get farther apart. The matched reversible model gives **the same frequency of nonzero scores**, with equally many signs in expectation. Which sign occurs carries the information. [Worked derivations](docs/MATHEMATICS.md)

**A late snapshot loses power.** At gap 2 the labeled-pair law is still asymmetric. The original report bounded power at **19.55%** against the reversible redraw model. The v0.3.0 calculation uses a control that matches every unordered pair and computes the exact optimum for the two directions weighted equally. That gives the **5.43%** figure above. The plot uses the original comparison. [Original probability tables](results/tables/analytic.json) · [v0.3.0 likelihood calculation](results/detectability_frontier/REPORT.md)

![Detection rates on the four-cycle at three gaps and three sample budgets. At the reference gap the full-state methods reach around 98–100 percent with 512 pairs. At gap 2 they stay near five percent and below the analytic ceiling.](results/figures/c4_power.png)

## When a faster camera helps

We compared 128 widely spaced pairs and 4,799 overlapping pairs from the same simulated recordings. Each pair looked across the same gap and both schedules had the same total recording time. The overlap gain was **45.2 percentage points** (95% interval 41.2–48.8).

| Test | Detections, sparse → dense | Reversible rejections, sparse → dense |
|---|---:|---:|
| Overlap | 548 → 1,000 | 47 → 37 |
| Bowker | 428 → 1,000 | 48 → 48 |
| Detailed balance | 426 → 1,000 | 50 → 48 |

Each count is out of 1,000 recordings. Dense sampling used more snapshots. We calibrated on complete trajectories from the specified reversible control, which accounts for the dependence between overlapping pairs under that control. At the longer duration, sparse detection already exceeded 99% for all three tests. The 5,000-dataset original comparison also shows that standard tests work well when the measurement retains the signal. [Dense-recording report](results/dense_recording/REPORT.md) · [Original comparison](results/REPORT.md) · [All original operating points](results/tables/operating_points.csv)

## Use the benchmark

Take the 512 independent pairs in either fixture and try your own test. Each `observations.npz` stores the later and earlier masks as `ends` and `starts`. Keep the episodes separate. [Irreversible fixture](results/fixtures/dsp/observations.npz) · [Matched reversible fixture](results/fixtures/refresh/observations.npz)

The v0.4.0 evidence archive includes the original 5,000 synthetic datasets, the follow-up simulations, and the recording-level results and score ledgers for the retinal, colloid, optical-trap and battery studies. Download the archive and `SHA256SUMS`, check the digest, and run the commands below from the extracted directory with Python 3.12. The retinal decision ledger can also be replayed directly from a clone. [Download v0.4.0](https://github.com/arlegotin/time-arrow-bench/releases/tag/v0.4.0) · [Retinal raw-data replay](results/retinal_waves/REPORT.md#reproduce-the-result)

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.lock.txt
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python scripts/verify_public_release.py --root . --full
.venv/bin/python -m scripts.run_retinal_waves --verify results/retinal_waves
.venv/bin/python -m scripts.run_dense_recording --verify results/dense_recording
.venv/bin/python -m scripts.run_c4_frontier --verify results/detectability_frontier/c4
.venv/bin/python -m scripts.run_word_frontier --verify results/detectability_frontier/words
.venv/bin/python -m scripts.run_fixed_budget --verify results/detectability_frontier/fixed_budget
```

The first verification command rederives 25,000 observed scores from the original observations. The others rebuild the decisions and intervals for the later studies. From a Git clone, omit `--full` to check the two original fixtures. [Evidence formats and replay scope](results/detectability_frontier/REPORT.md#replay-and-reuse)

## Cite and credit

**Artem Legotin (2026). _Time Arrow Bench: When four sites hide the arrow of time_ (v0.4.0). Zenodo. DOI 10.5281/zenodo.24861626.** Cite the version you used. [v0.4.0 DOI](https://doi.org/10.5281/zenodo.24861626) · [v0.4.0 release](https://github.com/arlegotin/time-arrow-bench/releases/tag/v0.4.0) · [v0.3.0 DOI](https://doi.org/10.5281/zenodo.24777633) · [v0.2.1 mathematics edition](https://doi.org/10.5281/zenodo.24774953) · [v0.2.0 dense study](https://doi.org/10.5281/zenodo.24774211) · [v0.1.0 original study](https://doi.org/10.5281/zenodo.24763142) · [Machine-readable citation](CITATION.cff)

Original writing, figures, synthetic data and result compilations use **CC BY 4.0**, which requires credit when you share the covered material. Original software uses **AGPL-3.0-only**, which requires preserving applicable notices and meeting its corresponding-source terms. Development, analysis, and editing used AI assistance under the project owner's direction. [License scope and reuse credit](LICENSING.md) · [Prior work and attribution](THIRD_PARTY_NOTICES.md)
