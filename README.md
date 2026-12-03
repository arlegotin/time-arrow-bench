# Time Arrow Bench

**When four lights hide the arrow of time**

Put four lights on a square. Each has its own independent clock, averaging one ring per unit time. When a clock rings, its light turns on and its two neighbors turn off. One event can take the square from `1010` to `0100`. You can't make the reverse move in one event. The system has a direction in time.

Now record only **how many** lights are on. Once the system has settled, the entire count history has exactly the same probability law as the count history of a reversible system, down to the waiting times. You can keep counting forever and still get no evidence about which system you're watching.

Time Arrow Bench is a known-answer test for methods that ask whether a recording looks statistically different when played backward. The square is small enough to solve by hand. The experiments show how much of that answer you can recover from different measurements.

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

The v0.3.0 archive includes the original 5,000 synthetic datasets, the dense study’s count tables for 7,998 trajectories, and the follow-up’s evidence for 6,000 pair datasets, 4,000 word datasets, and 6,998 trajectories. It includes the frozen protocols and analysis tools. Download the archive and `SHA256SUMS` from the release, then run the checks from the extracted root in Python 3.12. [Complete v0.3.0 archive](https://github.com/arlegotin/time-arrow-bench/releases/tag/v0.3.0)

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.lock.txt
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python scripts/verify_public_release.py --root . --full
.venv/bin/python -m scripts.run_dense_recording --verify results/dense_recording
.venv/bin/python -m scripts.run_c4_frontier --verify results/detectability_frontier/c4
.venv/bin/python -m scripts.run_word_frontier --verify results/detectability_frontier/words
.venv/bin/python -m scripts.run_fixed_budget --verify results/detectability_frontier/fixed_budget
```

The first verification command rederives 25,000 observed scores from the original observations. The others rebuild the decisions and intervals for the later studies. From a Git clone, omit `--full` to check the two original fixtures. [Evidence formats and replay scope](results/detectability_frontier/REPORT.md#replay-and-reuse)

## Cite and credit

**Artem Legotin (2026). _Time Arrow Bench: When four sites hide the arrow of time_ (v0.3.0). Zenodo. DOI 10.5281/zenodo.24777633.** Cite the version you used. [v0.3.0 DOI](https://doi.org/10.5281/zenodo.24777633) · [v0.2.1 mathematics edition](https://doi.org/10.5281/zenodo.24774953) · [v0.2.0 dense study](https://doi.org/10.5281/zenodo.24774211) · [v0.1.0 original study](https://doi.org/10.5281/zenodo.24763142) · [Machine-readable citation](CITATION.cff)

Original writing, figures, and synthetic research outputs use **CC BY 4.0**, which requires credit when you share the covered material. Original software uses **AGPL-3.0-only**, which requires preserving applicable notices and meeting its corresponding-source terms. Development, analysis, and editing used AI assistance under the project owner's direction. [License scope and reuse credit](LICENSING.md) · [Prior work and attribution](THIRD_PARTY_NOTICES.md)
