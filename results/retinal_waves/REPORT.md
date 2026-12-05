# Can cell identities tell which way a retinal recording is playing?

The original four-light model has a surprising property. Knowing how many lights are on loses the entire arrow of time. Knowing which lights stay on reveals it. We tested the same idea on real waves of activity in developing mouse retina. The task was to choose which of two versions of a minute of activity was recorded forward. A random choice earns 50%.

**Counting active cells reached 62.7% on recordings from a second study. The original overlap rule also reached 62.7%. Adding overlap to the trained count rule scored 59.7%.** The count rule scored above 50% in all 11 held-out recordings. Adding overlap improved two recording scores, tied six and lowered three. The frozen criterion for an improvement was at least five percentage points on average and a gain in at least six recordings. The observed change was **−2.9 points**. [Frozen comparison](../../protocols/retinal_waves_v1.json) · [Results by recording](recordings.csv)

![The accuracy for adjacent cell counts and counts plus overlap in each of 11 held-out recordings. Six recordings tie, two improve, and three decline. The largest decline is in recording 11.](accuracy.png)

## What transferred

| Information available to the rule | Held-out accuracy | Correct / tied / wrong minutes |
|---|---:|---:|
| Counts in two adjacent bins, weights learned on the first study | **62.7%** | 92 / 9 / 53 |
| The same counts plus the number of cells active in both bins | **59.7%** | 88 / 8 / 58 |
| Counts in three consecutive bins, weights learned on the first study | 61.4% | 92 / 5 / 57 |
| The original four-light overlap score | 62.7% | 84 / 25 / 45 |
| The original score with overlap replaced by its uniform-mask count expectation | 61.0% | 83 / 22 / 49 |
| Overlap after subtracting the mean for each unordered count pair in that recording | 43.8% | 62 / 11 / 81 |

The original rule weighted changes in the active count by how many of the same cells stayed active. Keeping their identities gained 1.6 points over replacing overlap with its expectation for uniformly chosen active cells. The learned count comparator erased that advantage. The two rules that reached 62.7% also made different calls. The overlap rule picked the right direction outright on 84 minutes and tied on 25. The count rule picked correctly on 92 and tied on nine. Each tie earns half a point. [All 336 development and evaluation windows](windows.csv)

A count rule could exploit a simple change between the start and the end of a clip. We checked this **after** the primary analysis. In 99 of the 154 external minutes, the first and last bins had the same count. The trained two-count rule still scored **67.2%** on those minutes. This locates some of the direction information inside the minute. The subgroup result is descriptive. [Endpoint counts and decisions](windows.csv)

## What the shuffle tells us

We shuffled the observed sets of active cells among timestamps with **exactly the same number of active cells**, separately within each minute. This preserves the entire count trace, each cell’s number of active bins and the repertoire of simultaneously active cells. It disrupts which cells stay active from one bin to the next. All count scores remained identical for all 99 shuffles of every held-out recording.

The original overlap rule fell from **62.7%** on the real sequence to **55.2%** averaged across shuffles. The combined rule went from **59.7% to 52.0%**. The cell patterns have temporal structure that matters to these scores. The comparison with counts answers a different question about prediction. The temporal structure gave the combined rule no accuracy gain over learning the count sequence alone.

| Rule | Observed | Middle 95% of shuffle accuracies | Upper rank including observed, out of 100 |
|---|---:|---:|---:|
| Original overlap | 62.7% | 49.4–62.5% | 4 |
| Counts plus overlap | 59.7% | 46.4–57.5% | 2 |
| Count-pair-adjusted overlap | 43.8% | 41.2–55.7% | 82 |

Each draw gives the 11 recordings equal weight. The rank counts draws at least as high as the observation and includes the observation itself. The range describes randomized cell assignments conditional on these recordings. The unchanged order of the counts can retain an arrow even after shuffling. [All 1,089 surrogate recording scores](surrogates.csv) · [Summary with all six rules](summary.json)

## Data and measurement

The first study contributed all 13 wild-type Xu recordings in the archive, from postnatal day four and five acquisition dates. The external test used all 11 numbered wild-type Kirkby control recordings from days five and six. Both studies used a 100-μm electrode grid and supplied sorted spike trains. Light can affect waves at these ages. The Kirkby source describes light and dark experiments, and the archive gives the control files no light-epoch labels. Animal and bilateral-eye links are unavailable. The comparison describes the archived recordings, with no confidence interval that treats animals, elapsed minutes or cells as independent. Age, preparation conditions and study identity change together. [Archive methods and study inventory](https://doi.org/10.1186/2047-217X-3-3) · [Xu et al.](https://doi.org/10.1016/j.neuron.2011.04.028) · [Kirkby and Feller](https://doi.org/10.1073/pnas.1222150110)

For each recording we selected one sorted unit at each of 16 spatially spread electrodes using only coordinates and the archive’s unit order. A bit is one when a selected unit fires at least once during a 100-ms bin. We retained every disjoint minute in the common interior interval from 60 through 900 seconds, excluding the right endpoint. This gives 14 minutes per recording. Identities remain local to each recording. In the held-out study an average bin contained 0.38 active selected units. Only 7.4% of adjacent transitions had both a count change and a nonzero overlap. Among count-changing transitions, 99.4% belonged to a count pair also observed in the reverse direction in the same recording. [Input manifest with checksums, timestamps and unit counts](../../inputs/retinal_waves_v1.csv) · [Recording diagnostics](recordings.csv)

We committed the protocol locally at `96ce610` before computing direction scores. Every method uses the same fixed windows. Score signs for the original, uniform-mask and adjusted-overlap rules were fixed on the five development dates. The learned methods compare frequencies of count pairs or triples with their reversals using smoothed development tables. The combined model also uses the number of persistent cells at fixed endpoint counts. Each likelihood score sums local evidence inside a minute. Their use here measures orientation accuracy. The adjusted-overlap diagnostic uses orientation-blind averages from all 14 minutes of its own recording. The external recording labels never enter fitting. [Scoring implementation](../../scripts/retinal_wave_scores.py) · [Frozen choices and exact smoothing](../../protocols/retinal_waves_v1.json)

## What this adds to existing work

Earlier work found that interactions among neurons contribute to the local arrow of time in retinal responses to visual scenes. Longer sequences can reveal irreversibility even in the activity of one neuron. A 2026 benchmark also found that the performance of time-asymmetry statistics varies across simulated systems. This repo supplies a complementary real-data test. A known-answer mathematical example predicts exactly when counts are blind. These independently sourced recordings measure how well its simple overlap rule transfers against count-only alternatives. The result supports using the adjacent-count rule for orientation at this scale in this archive. A different population, bin width or identity-based method would require its own held-out evaluation. A physical dissipation rate or circuit mechanism would require another measurement. [Lynn et al. on retinal interactions](https://doi.org/10.1103/PhysRevE.106.034102) · [GrandPre et al. on longer trajectories](https://arxiv.org/abs/2412.19772) · [2026 comparison across 35 systems](https://doi.org/10.1103/4nb2-398s)

## Reproduce the result

From the repository root with its Python 3.12 environment, replay the decision ledgers offline. Add `--plot accuracy.png` to redraw the figure from the reported scores.

```sh
.venv/bin/python -m scripts.run_retinal_waves --verify results/retinal_waves
```

A fresh raw replay downloads 24 files totaling 2,777,712 bytes. Install the optional HDF5 reader, fetch with the GitHub CLI, and rerun. The downloader checks each file against the pinned source hash and reuses an existing cache. The verifier regenerates the windows, per-recording metrics, all shuffle decisions and the summary. To write a new result directory, use `--output PATH` in place of `--verify results/retinal_waves`. [CC0 data record](https://doi.org/10.5524/100089) · [Pinned author mirror](https://github.com/sje30/waverepo/tree/a1be18b93979fa2861c8e206472b57500bb7fb92)

```sh
.venv/bin/python -m pip install --no-deps h5py==3.14.0
.venv/bin/python -m scripts.retinal_wave_inputs --fetch --cache ~/retinal-wave-cache
.venv/bin/python -m scripts.run_retinal_waves --cache ~/retinal-wave-cache --verify results/retinal_waves
```

To compare the same rules on another 16-site recording, encode each time bin as one unsigned 16-bit mask with a stable bit for each site. Give `fit` a two-dimensional array of development windows, one window per row. Call `score` separately for each held-out recording. Each returned vector contains one signed score per window. The fitted count and joint rules give positive values to the learned forward direction. Calibrate the sign of the hand-designed rules on development data. [Reusable functions and conditional shuffle](../../scripts/retinal_wave_scores.py)
