# Time Arrow Bench

**When four lights hide the arrow of time**

Put four lights on a square. Each has its own independent clock, averaging one ring per unit time. When a clock rings, its light turns on and its two neighbors turn off. One event can take the square from `1010` to `0100`. You can't make the reverse move in one event. The system has a direction in time.

Now record only **how many** lights are on. Once the system has settled, the entire count history has exactly the same probability law as the count history of a reversible system, down to the waiting times. You can keep counting forever and still get no evidence about which system you're watching.

Time Arrow Bench is a known-answer test for methods that ask whether a recording looks statistically different when played backward. The square is small enough to solve by hand. The experiments show how much of that answer you can recover from different measurements.

| What you record | What the benchmark finds |
|---|---|
| **The total count over time** | The whole record has the same law in both models. Every count-only test has the same chance of rejecting either model. |
| **One site bit from each snapshot** | Every isolated two-bit law is symmetric under time reversal. The prespecified two-bit test detected **7/200** at the reference lag. |
| **Which sites are lit**, 512 independent pairs, gap 0.288 | Detailed balance and Bowker each detected **197/200**. Overlap detected **199/200**, against **99.49% exact power** for its sign test. |
| **Which sites are lit**, 2,048 independent pairs, gap 2 | Detailed balance and Bowker each detected **10/200**. Any test with at most 5% false positives on the matched control has at most **19.55% power** at this budget. |
| **Which sites are lit**, one short recording sampled densely | At the same duration and pair gap, overlap detection rose from **548/1,000 to 1,000/1,000**, while reversible rejections went from **47/1,000 to 37/1,000**. |

## Where the information goes

**Counting erases it exactly.** In stationarity the six possible configurations are equally likely. Four have one light on and two have opposite pairs on. In the clock process, a singleton becomes a pair at rate 1 and a pair becomes a singleton at rate 2. A reversible model redraws one of the six configurations at rate 3. One third of the redraws give a pair and two thirds give a singleton. That gives the very same count rates and therefore the same count path law.

**Labels preserve an imbalance.** For two snapshots, multiply the change in the number of lit sites by the number of sites that stayed lit. Specifically, use the number lit in the first minus the number lit in the second, times the overlap. Swapping the snapshots flips the score. For an observation gap $t$, its mean is

$$
-\frac{2}{3}\left(e^{-3t}-e^{-4t}\right).
$$

The magnitude peaks at $t=\log(4/3)$ and falls toward zero as the snapshots get farther apart. The matched reversible model gives **the same frequency of nonzero scores**, with equally many signs in expectation. Which sign occurs carries the information. [Worked derivations](docs/MATHEMATICS.md)

**A late snapshot loses power.** At gap 2 the labeled-pair law is still asymmetric. It is close enough to the matched reversible law that even 2,048 independent pairs cannot give more than 19.55% detection power at 5% false positives. The cap comes from the probability laws. The plot shows how the tested methods behave below it. [Probability tables and bound](results/tables/analytic.json)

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

The complete archive includes the original 5,000 synthetic datasets, the dense study’s count tables for 7,998 trajectories, the frozen protocols, and the analysis tools. Download the archive and `SHA256SUMS` from the release. From the extracted root, run the replay in Python 3.12.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.lock.txt
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python scripts/verify_public_release.py --root . --full
.venv/bin/python -m scripts.run_dense_recording --verify results/dense_recording
```

The first command after installation rederives 25,000 observed scores from the original observations. The second rebuilds the dense study’s decisions and intervals. From a Git clone, omit `--full` to check the two fixtures. [Complete v0.2.1 archive](https://github.com/arlegotin/time-arrow-bench/releases/tag/v0.2.1)

## Cite and credit

**Artem Legotin (2026). _Time Arrow Bench: When four sites hide the arrow of time_ (v0.2.1). Zenodo. DOI 10.5281/zenodo.24774953.** Cite the version you used. This edition adds the worked four-site derivations and includes both studies. [v0.2.1 DOI](https://doi.org/10.5281/zenodo.24774953) · [v0.2.0 dense study](https://doi.org/10.5281/zenodo.24774211) · [v0.1.0 original study](https://doi.org/10.5281/zenodo.24763142) · [Machine-readable citation](CITATION.cff)

Original writing, figures, and synthetic research outputs use **CC BY 4.0**, which requires credit when you share the covered material. Original software uses **AGPL-3.0-only**, which requires preserving applicable notices and meeting its corresponding-source terms. Development, analysis, and editing used AI assistance under the project owner's direction. [License scope and reuse credit](LICENSING.md) · [Prior work and attribution](THIRD_PARTY_NOTICES.md)
