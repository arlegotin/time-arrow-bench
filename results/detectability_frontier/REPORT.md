# Where the arrow of time survives the measurement

In the four-light model, a test that uses both kinds of directional transition detected **976 of 1,000** short-gap datasets. The best existing comparator detected **590 of 1,000** on those same datasets. At the long gap, a test given the exact laws can reach only **5.43% power** in a matched two-sided comparison at 5% size. The short-gap measurement contained useful information. The long-gap measurement supplied very little at the tested budget.

A seven-light ring adds a case where moving a reading changes the answer. With a one-bit sensor, three evenly spaced reads have symmetric word probabilities. Two reflected three-read schedules at the same duration have different probabilities of `111`. The difference is exact and small. A separate six-phase positive control confirms that four-word tests work when the signal is large enough.

## The four lights have a stronger test at the short gap

The original overlap statistic uses singleton-to-pair transitions that share a lit site. The other singleton-to-pair transitions carry a bias in the opposite direction. Multiplying the occupancy difference by `2 × shared sites − 1` combines both contributions as a single signed count. The exact conditional sign test has **97.645% power** at gap 0.02 and 512 pairs. Its exact size is 2.564% because the sign count is discrete. [Derivation](../../docs/MATHEMATICS.md#the-four-cycles-full-directional-score)

The reversible control for pairs averages each ordered-pair probability with its reverse. Every unordered pair is equally likely in the two models, including pairs with no change. Observed power and control rejections below are each out of 1,000 fresh datasets. Detailed balance uses the official `irreversibility==1.4.0` statistic with the benchmark's conditional calibration.

| Lag and pair count | Overlap | Bowker | Detailed balance | Both directions | Exact power, both directions | Optimal two-sided power under the stated null |
|---|---:|---:|---:|---:|---:|---:|
| 0.02 at 512, primary | 583 | 547 | 590 | **976** | 97.65% | 99.81% |
| 0.288 at 128 | 539 | 480 | 490 | **870** | 86.88% | 90.99% |
| 2 at 2,048 | 39 | 43 | 52 | 45 | 5.04% | 5.43% |

| Lag and pair count | Overlap control rejections | Bowker | Detailed balance | Both directions |
|---|---:|---:|---:|---:|
| 0.02 at 512 | 19 | 49 | 53 | 24 |
| 0.288 at 128 | 24 | 55 | 58 | 41 |
| 2 at 2,048 | 44 | 46 | 50 | 40 |

The primary setting passed its frozen screens. The graph-informed score's Wilson interval was **96.45–98.38%**. Its paired gain over detailed balance was **38.6 percentage points** (95% interval 34.5–42.3). Gains over overlap and Bowker were 39.3 and 42.9 points. All control rejection rates were below the prespecified 8% screen. The gains demonstrate how much information a statistic can leave unused on this model. The score uses the square to choose which transition directions contribute together. [All intervals and probability tables](c4/summary.json)

The optimal-power column is a randomized likelihood-ratio reference for the simple null that matches unordered pairs and the equal mixture of the two global directions. It has access to the true probability tables. The late-lag binary-KL upper bound is **9.76%** for the pair-matched null. The same bound tightens the original late comparison against the redraw null from **19.55% to 12.48%**. These bounds apply to their stated nulls, independent-pair budget, and lag. The likelihood reference also specifies how the two directions are weighted.

## Seven lights change what the reader has to see

The seven-site monitor records whether exactly two lights are on. For equally spaced readings, any stationary binary sequence has symmetric word probabilities through length three. On this ring, the probabilities of `0101` and `1010` differ at every positive equal gap. The same contrast appears with opposite sign in the probability of `111` at three readings with successive gaps `(t, 2t)` versus `(2t, t)`. At `t = 0.15` all three-reading designs span 0.45 time units, and the mirrored designs' `111` probabilities differ by about 0.00022333. [Proof and exact schedules](../../docs/SEVEN_LIGHTS.md)

The four-word control averages the frequency of each word with that of its reverse. It matches the shorter word laws too. At gap 0.15, any 5%-size test against this control has at most **11.58% power** with 2,048 independent four-reading episodes. The binary-KL bound puts the necessary sample count for 80% power at **451,555 episodes or more**. For the prespecified alternating-word sign test, calculated power is 3.01% at 2,048, 61.72% at one million, and 89.26% at two million. These figures are bounded-truncation evaluations of the binomial power sum. The unequal-spacing result is a statement about which schedules carry information. The measured tests below use equally spaced words.

The stronger positive control is a biased random walk over six hidden phases with binary readout `001011`. All results in the table are out of 1,000 datasets per law. Each cell gives rejections on the forward law and on its matched reversible control, in that order. The same four-word reversal draws calibrate Bowker and the empirical total variation statistic.

| Model and episodes per dataset | Two-word Bowker | Three-word Bowker | Four-word Bowker | Four-word total variation | Four-word fixed-pair sign |
|---|---:|---:|---:|---:|---:|
| Seven-light count bit, 2,048 | 37 / 46 | 36 / 46 | 45 / 42 | 45 / 34 | 28 / 32 |
| Six-phase positive control, 128 | 41 / 37 | 45 / 56 | **1,000 / 57** | **1,000 / 36** | **972 / 47** |

The positive control passed its frozen gate. Its fixed-pair sign test detected 97.2% (95% Wilson interval 95.98–98.06%) against **96.03%** calculated power. Its matched-null rejection rate of 4.7% (95% interval 3.55–6.19%) was unusually high relative to its conservative exact size of 2.93%. Observing 47 or more rejections in 1,000 draws has probability **0.00138** at that exact size. An independent rational calculation reproduced the exact size, and an integer binomial calculation reproduced all saved fixed-pair decisions. The rate passed the prespecified 8% screen and the discrepancy is recorded here with the original run. The seven-light results remain near the size of the tests at this budget, as the information bound predicts. [Word laws and all intervals](words/summary.json) · [Prior binary-word result](https://doi.org/10.1103/PhysRevE.108.014201)

## The same 256 readings go further in bursts

The v0.2 study fixed total duration and increased the number of readings. Here both schedules use 256 distinct snapshots over **690.485** time units and keep the pair lag fixed. The sparse schedule gives 128 pairs. Sixteen bursts of sixteen closely spaced readings give 224 overlapping pairs. Both schedules observe the same path per replicate, and each covers the full duration.

The first reversible trajectory control redraws states at rate 3. The second uses the symmetric part of the packing generator. The controls have the same stationary distribution and count trajectory as packing. Their labeled path laws differ. Each calibration uses 1,999 independent control recordings and rejects in the top 100 ranks with uniform tie breaking. The rule that requires rejection under both calibrations has size at most 5% on either stated control, averaged over its calibration draws.

| Statistic using both nulls | Sparse detections | Burst detections | Paired gain and 95% interval | Sparse → burst false positives on refresh | Sparse → burst false positives on symmetric generator |
|---|---:|---:|---:|---:|---:|
| Overlap | 621 | 867 | **24.6 pp** (19.1–29.9) | 44 → 43 | 43 → 46 |
| Both directions | 879 | 950 | **7.1 pp** (3.3–10.9) | 40 → 40 | 42 → 48 |

Each count is out of 1,000 held-out paths. For overlap the intersection made the same decisions as the refresh calibration. For the directional score requiring both controls cost 1.3 points on sparse readings and 0.1 points on bursts. The experiment isolates the allocation of a fixed snapshot budget for this model, and the held-out rates describe the realized thresholds. [Schedules, generators, and separate calibration results](fixed_budget/summary.json)

For a single trajectory, the null class matters. The equal mixture of a stationary path law and its time reversal is itself reversible. A test required to have size at most $\alpha$ uniformly over all stationary reversible processes has power at most $2\alpha$ against either component of that mixture, because their two rejection probabilities average to at most $\alpha$. The two specified controls make the calibration question concrete. Transfer to unknown systems calls for a justified dependence model or independent recordings with whole-episode reversal. [Exact tests for specified Markov-chain settings](https://doi.org/10.1111/biom.12009)

## Replay and reuse

The three arms preserve counts, scores, decisions, exact probability inputs or generators, and the seeds needed to repeat the calibrations. From the repository root in the locked Python environment:

```sh
.venv/bin/python -m scripts.run_c4_frontier --verify results/detectability_frontier/c4
.venv/bin/python -m scripts.run_word_frontier --verify results/detectability_frontier/words
.venv/bin/python -m scripts.run_fixed_budget --verify results/detectability_frontier/fixed_budget
```

Each runner also supports `--output NEW_DIR` to regenerate the prespecified evidence. The two independent-episode runners rebuild their count tables from the saved seed recipe before recalculating the decisions. The trajectory verifier checks the saved count tables and rebuilds the scores and whole-trajectory ranks. [Frozen study design](../../docs/superpowers/specs/2026-12-03-detectability-frontier-design.md) · [Evidence checksums](SHA256SUMS)
