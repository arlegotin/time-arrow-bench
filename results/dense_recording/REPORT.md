# Sampling the four lights faster recovered the arrow of time

At a fixed recording time of **690.485 model-time units**, observing the same four sites more often raised overlap detection from **548/1,000 to 1,000/1,000**. That is a gain of **45.2 percentage points** (paired 95% interval 41.2–48.8). On separate reversible recordings, the overlap test rejected 47/1,000 with sparse sampling and 37/1,000 with dense sampling. Bowker and detailed balance also detected asymmetry in all 1,000 dense recordings. At the longer duration used in v0.1.0, all three already detected asymmetry in more than 99% of sparse recordings.

| Recording time | Test | Detection, sparse → dense | Reversible rejections, sparse → dense |
|---:|---|---:|---:|
| 690.485 | Overlap, primary | 548 → 1,000 | 47 → 37 |
| 690.485 | Bowker | 428 → 1,000 | 48 → 48 |
| 690.485 | Detailed balance | 426 → 1,000 | 50 → 48 |
| 3,014.515 | Overlap | 995 → 1,000 | 66 → 56 |
| 3,014.515 | Bowker | 997 → 1,000 | 49 → 40 |
| 3,014.515 | Detailed balance | 997 → 1,000 | 53 → 40 |

Each table entry is out of 1,000 trajectories. The primary result passed the prespecified gain and false-positive screens. The longer-duration overlap gain was 0.5 points, with a paired interval of −0.3 to 1.3 points. The detection rate of 1,000/1,000 corresponds to a Wilson interval of 99.6–100% for a fixed calibrated test. [Full intervals, thresholds and counts](summary.json)

## The comparison

Both schedules saw the same simulated stationary trajectory over the same available recording time. Every pair had lag `log(4/3)`. Sparse sampling used 128 or 512 windows with the v0.1.0 bridge spacing formula. Dense sampling used 4,799 or 20,956 overlapping windows whose starts were half that lag apart. Dense sampling kept the recording time fixed and collected more labeled snapshots. The bridge's `1e-4` bound applies to the joint sparse-window law. [v0.1.0 report](https://github.com/arlegotin/time-arrow-bench/blob/v0.1.0/results/REPORT.md)

The dense comparisons account for dependence by calibrating against **whole trajectories** from the matched rate-3 reversible refresh model. Each horizon used 1,999 fresh calibration trajectories, then 1,000 held-out packing trajectories and 1,000 held-out refresh trajectories. The top-100 rank rule gives a 5% false-positive rate under that refresh model averaged over calibration draws. The measured rates and intervals are conditional on the realized calibration thresholds. The experiment establishes the gain for a model with known dynamics and a specified reversible control. Applying this approach to empirical recordings would require a control that captures their temporal dependence. [Frozen follow-up design](../../docs/superpowers/specs/2026-12-02-dense-recording-design.md)

## Reproduce the result

Use the benchmark's locked Python environment. Run from the repository root.

```sh
.venv/bin/python -m scripts.run_dense_recording --verify results/dense_recording
```

The verifier recomputes the scores, decisions, intervals and summary from 7,998 trajectories with two count tables each. To regenerate the tables from the frozen seed, use `--output` with a new directory. The frozen v0.1.0 evidence is archived separately. [Follow-up evidence](counts_scores_decisions.npz) · [v0.1.0 DOI](https://doi.org/10.5281/zenodo.24763142)
