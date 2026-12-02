# Time-arrow challenge

The official detailed-balance statistic in `irreversibility==1.4.0`, conditional Bowker and overlap each met the 80% useful-power target on 512 independent, fully labeled C4 snapshot pairs at lag `log(4/3)`. The external statistic with the benchmark's conditional calibration suffices at this operating point.

## Primary operating point

| Method | DSP detections and pointwise 95% Wilson CI | Refresh rejections and CI | Calibration | 80% target |
|---|---:|---:|---|---|
| Overlap witness | 199/200 (97.2%–99.9%) | 14/400 (2.1%–5.8%) | passed | supported |
| Conditional Bowker | 197/200 (95.7%–99.5%) | 28/400 (4.9%–9.9%) | passed | supported |
| Detailed balance (irreversibility 1.4.0) | 197/200 (95.7%–99.5%) | 27/400 (4.7%–9.6%) | passed | supported |

The exact two-sided overlap-test power is 99.4854%. The observed rejection interval includes that value. The sign was correct in 200/200 valid datasets, with 0 ties and 0 wrong-sign rejections. Sign accuracy uses the oracle direction and is separate from rejecting a two-sided test.

## Observation limits

The full-state C4 pair law is asymmetric at the reference lag. Its total variation from the reversed pair is 0.140625 (9/64). For opposite vertices 0 and 2, the three-bit and four-bit TVs are 0.0703125 (9/128) and 0.105469 (27/256). The signed overlap mean is -0.0703125 (−9/128).

The balanced C4 DSP and rate-3 refresh have the same stationary full-snapshot law, the same isolated two-bit reversal laws at every lag and the same individual coordinate trajectory laws (two-state rates 1 and 2). The specified restricted two-bit method applies a separate exact sign test to each pair of channels and Bonferroni combines them. Four-bit and joint-feature analyses can retain additional information. The C4 count process also has exactly the same two-state generator in both processes, with rates 1 for 1→2 and 2 for 2→1. Strong lumpability makes the entire stationary count trajectory reversible. These are projection laws.

At lag 2 the full labeled pair has KL divergence 2.06723045623e-05 nats against the matched reversible refresh. For M independent pairs, the testing bound is `min(1, 0.05 + sqrt(M × KL / 2))`. It gives 19.5494% at M=2,048, below the useful target even with the full observations. The numeric allowance is 1e-10. This bound applies to a test controlling size on the matched refresh at that sampling design.

| Method | Reference DSP, M=512 | Late DSP, M=2,048 |
|---|---:|---:|
| Detailed balance (irreversibility 1.4.0) | 197/200 (95.7%–99.5%) | 10/200 (2.7%–9.0%) |
| Conditional Bowker | 197/200 (95.7%–99.5%) | 10/200 (2.7%–9.0%) |
| Overlap witness | 199/200 (97.2%–99.9%) | 12/200 (3.5%–10.2%) |
| Restricted two-bit | 7/200 (1.7%–7.0%) | 3/200 (0.5%–4.3%) |
| Count-only Bowker | 13/200 (3.8%–10.8%) | 14/200 (4.2%–11.4%) |

For 5/5 late-lag methods the lower Wilson endpoint was at or below the upward-rounded analytic power limit. Occasional rejections are compatible with low attainable power.

The exact overlap probability fell in 8/9 measured C4 DSP independent-pair Wilson intervals. Coverage is pointwise.
At the late lag with M=512, 14/200 (4.2%–11.4%) was observed against exact overlap power 4.04%.

| Mechanism control (DSP) | Restricted two-bit | Count-only Bowker |
|---|---:|---:|
| `k23_balanced` | 1/100 (0.2%–5.4%) | 100/100 (96.3%–100.0%) |
| `p3_unit` | 70/100 (60.4%–78.1%) | 2/100 (0.6%–7.0%) |
| `c5_unit` | 3/100 (1.0%–8.5%) | 4/100 (1.6%–9.8%) |
| `c4_unbalanced` | 20/100 (13.3%–28.9%) | 6/100 (2.8%–12.5%) |

Balanced K₂,₃ and unit C5 retain the two-bit symmetry. The unit C5 count trajectory is reversible by lumpability. For alternating-rate C4 and P3, there are two stationary count values, so the two-time count table is symmetric by equality of its one-time marginals. Unequal closed-neighborhood rates on P3 and alternating-rate C4 restore a two-bit contrast at the fixed tested lag. The measured rates are descriptive, with the five methods sharing datasets.

## One-trajectory bridge

Each dataset uses disjoint retained windows, one stationary start, and M−1 intervening gaps. A coupling bounds the joint distance to the independent-pair experiment by 0.0001, so the within-window orientation cutoff is 0.0499 for the nominal 0.05 size bound. The horizon is `(M−1) × (lag + gap) + lag`; times are in unit-rate interarrival units.

| Process | Pairs | Gap | Cutoff | Horizon | Detailed balance and 95% CI |
|---|---:|---:|---:|---:|---:|
| dsp | 512 | 5.611001 | 0.0499 | 3,014.515 | 99/100 (94.6%–99.8%) |
| refresh | 512 | 5.611001 | 0.0499 | 3,014.515 | 5/100 (2.2%–11.2%) |
| dsp | 2,048 | 6.073588 | 0.0499 | 13,021.808 | 100/100 (96.3%–100.0%) |
| refresh | 2,048 | 6.073588 | 0.0499 | 13,021.808 | 6/100 (2.8%–12.5%) |

The long gaps make acquisition time part of the operating cost. Extending the same calibration to overlapping or densely spaced windows would require a separate dependence argument.

## Evidence and calibration

Frozen **full** protocol `e826358468116a3d56a27526eec9ed3047dc02babe702803730b60b8922e615a` uses 30 cells. Confirmation has 5,000/5,000 valid datasets, 0 failed, 0 missing and 25,000 method rows. The operating table lists every planned cell and its replications. B=999 and chunk size 128 are frozen.

The frozen null family gave 0/101 family alarms, with 0 incomplete assessments. The alarm threshold is `binom.sf(k−1, R_valid, 0.05) < 9.90099e-05`. The smallest tail was 0.02819.

Primary refresh also uses the separate gross screen of a 95% Wilson upper endpoint ≤10%. The simulation screens supplement the size argument. Conditional on the unordered pairs, reversible independent episodes have fair orientations. The omnibus Monte Carlo tests count ties as extreme and use `(1 + extreme)/(B + 1)`. The exact sign and Bonferroni tests have discrete p-values.

Wilson intervals and valid rates use completed valid datasets. Operational detection divides by all planned datasets. Null tables also give the possible false-alarm range if all undelivered outcomes were nonrejections or rejections.

The independent generator ran 75 labeled graphs through four vertices and 150 rate cases. A separate supplied research archive's through-four-vertex subset was rerun before release. The attachment itself is kept private. The public release includes the derived check record. [Oracle checks](correctness/oracles.json) · [Source subset](correctness/source_subset.json)

The independent event reference and the age sampler were checked against the exact laws. The panel used 176,000 draws with maximum standardized residual 3.019 and 0 impossible endpoints. [Sampler validation](correctness/sampler_validation.json)

The official `GetStatistic` agreed with the independent count adapter on 24 observed and 24 conditional fixtures. Fixtures also tested reversal, ties, episode boundaries, orientation multiplicities and all five configurations. Float64 comparison thresholds include matrix absolute 1e-12, relative 1e-10 above 1e-8, and adapter error ≤1e-11 × max(1, |official|). [Inference validation](correctness/inference_validation.json)

The first inference validation stopped on a one-channel diagnostic that read the wrong statistic field. One bounded repair corrected that validator and reused its completed fixture panel. It preceded confirmation and left the scoring logic unchanged. [Preserved failed artifact](correctness/inference_validation_failed_f4e10260.json)

## Machine and costs

The runtime was native arm64 Python 3.12.9 on Apple M3 Max (14 CPU cores, 36 GiB), macOS 26.7.1, on AC power. The serial CPU float64 run used NumPy and SciPy with Accelerate and thread-limit environment values set to one. [Recorded environment](environment.json)

Initial cold startup was 0.841 s. Across 18 isolated warm scores, the median official statistic call was 7.230 ms and the count adapter was 0.028 ms. These are observed-statistic times. The per-method charged timings in the cost table include a shared-RNG allocation and have different boundaries. [Initial calibration](correctness/calibration.json)

One bounded resource-accounting repair switched to a directly supervised subprocess, eliminating the separate standard-library resource tracker. The corrected cold startup was 1.235 s and the warmed end-to-end median across 6 representative jobs was 18.547 ms. The representative maxima used in the forecast spanned 10.952–39.222 ms. The full forecast at freeze was 177.65 s before the 20-minute reporting reserve. [Corrected calibration](correctness/calibration_worker_recheck.json)

The 40-dataset development pilot preceded the freeze. Its RNG namespace and outcomes were kept separate from confirmation. [Pilot](correctness/pilot.json)

The confirmation peak sampled process-tree RSS was 329.1 MiB. Dataset timing columns measured inside the worker end before publication of the final attempt manifest. The controller ledger tracks end-to-end elapsed time, including acknowledgement and snapshots.

The official empty-direction convention affected 0/5,000 detailed-balance datasets and 0/31,200 observed state rows. Each affected row contributes zero.

Ledger costs at the input checkpoint include failed attempts and repeated checks. Compute includes the recorded repair check. Package setup appears in the noncompute column. Stage 5 charges for the current rendering are appended after publication.

| Stage | Compute s | Noncompute s | Scored evaluations | Null tables | Generated pairs | Extra endpoint draws | Written bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 57.98 | 90.00 | 17 | 0 | 0 | 0 | 631,505 |
| 1 | 36.10 | 0.00 | 191 | 4,123 | 0 | 176,000 | 1,322,702 |
| 2 | 36.65 | 0.00 | 206 | 106,976 | 46,308 | 24,703 | 3,519,357 |
| 3 | 10.39 | 0.00 | 40 | 39,960 | 54,272 | 0 | 1,358,534 |
| 4 | 63.31 | 0.00 | 5,001 | 4,995,000 | 5,478,400 | 511,600 | 176,894,437 |
| 5 | 96.99 | 0.00 | 38 | 13,998 | 4,096 | 4,096 | 45,776,846 |
| Total | 301.42 | 90.00 | 5,493 | 5,160,057 | 5,583,076 | 716,399 | 229,503,381 |

[Budget ledger](budget_ledger.jsonl) · [Stage totals](tables/stage_costs.csv)

## Maintainer replay

The compact archive includes [DSP](fixtures/dsp/manifest.json), [refresh](fixtures/refresh/manifest.json) at the prespecified repeat 0. Each archived fixture has 512 ordered episodes at lag log(4/3), with vertices 0 through 3 in fixed mask-bit order and cutoff 0.05. Keep episodes separate. The frozen manifest records the seed lineage, wheel identity and tolerances. [Compact fixture commands and charges](../README.md)

Run `python scripts/verify_public_release.py --full` from the extracted public evidence archive. It verifies archived decisions and rebuilds all observed statistics from the saved pairs. The two fixed fixture replays and their p-values are recorded in [the original audit](reproduction.json).

The claims apply to this synthetic graph family with known stationarity, ordered paired observations, fixed vertex labels and the declared acquisition design. An unknown record with a nonrejection permits the statement “no asymmetry detected by this configuration.”

[Operating points](tables/operating_points.csv) · [Calibration](tables/null_calibration.csv) · [Cost and failures](tables/cost_failures.csv) · [Analytic checks](tables/analytic.json)

[C4 power](figures/c4_power.png) · [Null calibration](figures/null_calibration.png) · [Five configurations](figures/configurations.png)
