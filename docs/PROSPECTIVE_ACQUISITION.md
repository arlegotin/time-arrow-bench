# A replication with independently prepared optical samples

The archival optical comparison includes two beads. Changing bead also changes drive amplitude. To tell whether the result transfers to a new preparation, run the **same drive on different independently prepared chambers** and measure how much the bead adds to the instrument record. This is a proposed experiment. No new chambers were measured in this repository.

The exact-setting public-data check is now complete. Across ten previously unused files, timing alone reached 98.59%, leaving 1.41 points of headroom on their within-file ranking task. The prespecified five-point screen failed. The remaining preparation-level design below is conditional on finding independent units in an archive and documenting the controls. The paired endpoint tool accepts a locked enrollment ledger and blinded predictions if suitable data become available. [Fixed-drive evidence](../results/optical_fixed_drive_repeats/REPORT.md) · [Preparation-level data format and scorer](PREPARATION_ENDPOINT.md)

## What to collect

1. Use one prespecified bead per freshly prepared chamber for the primary analysis. Record chamber, suspension batch, bead, day and instrument IDs. If several chambers share a preparation that could affect the result, randomize and count at that preparation level. Extra cycles and beads within a chamber improve its measurement and cannot increase the count of independent preparations.
2. As a single primary condition, use the larger modulation (final stiffness eleven times initial) at a ramp duration of 0.1 initial relaxation times. This choice follows the descriptive archive result. Apply the same amplitude and duration in every preparation. Balance compression-first and expansion-first blocks. Use equal holds, log the signed command and the monitoring photodiode on a shared clock, and save raw horizontal position plus detector calibration. Also retain equal-duration constant-power trials. These measure possible drift and relaxation under the acquisition procedure.
3. Before opening the assessment data, use separate development preparations to freeze calibration, a common bandwidth for both directions, power-level alignment and an instrument-only comparator that can see the saved timing as well as the power waveform. Test optical and electronic pickup with an immobilized bead or equivalent detector reference under the **same drive**. Retain all commanded transitions and reasons for missing reads. Count the continuous drive-monitor and calibration costs separately from the 2 or 32 bead readings.
4. For a held-out preparation, prespecify one randomly selected eligible compression and one independently selected expansion from separate trial blocks. Present the latter backwards at the same indicated power levels. Randomize their display order. The instrument-only and instrument-plus-bead rules each make one forced choice on the same pair. Code a tie using a prespecified fair coin. Preserve any incomplete preparation in the enrollment ledger. Freeze handling of incomplete pairs before collection and recruit for the required number of *evaluable* preparations.
5. The main scientific question is whether adding the bead improves on the waveform-only choice. Record the two discordant counts: preparations where only the combined rule is correct, and where only the instrument rule is correct. Keep crossed bead/amplitude results and any other ramp speeds secondary. A stationary, unforced time-reversal test would require a separately defined protocol and controls.

## How large a study would answer it?

For the main paired comparison, require the lower bound on accuracy improvement to exceed five percentage points. Take a one-sided 97.5% exact binomial lower limit on the combined-only probability and subtract a one-sided 97.5% upper limit on the instrument-only probability. The simultaneous lower bound has at least 95% coverage across independent preparations. If the true discordant probabilities were 0.20 and 0.05, respectively, the probabilities of clearing that requirement would be 22.1% with 100 preparations, 58.9% with 200 and 82.7% with 300. Those probabilities are planning assumptions. Near-perfect instrument performance leaves too little room for a five-point improvement. Run instrument development and the immobilized-bead control before investing in that comparison.

A different, easier question asks whether the bead-only ranking beats chance. With one pair per independent preparation, a one-sided exact binomial test at 2.5% gives the following minimum fixed sample sizes for 80% power. This table illustrates why thousands of cycles on two beads cannot substitute for independent preparations.

| Assumed chance of a correct choice | Evaluable preparations | Correct choices required |
|---:|---:|---:|
| 55% | 786 | 421 |
| 60% | 199 | 114 |
| 65% | 90 | 55 |
| 70% | 49 | 32 |

The rows describe alternative design assumptions and are unsuitable as sequential stopping rules. Reproduce both calculations with `.venv/bin/python scripts/plan_paired_acquisitions.py`. [Exact design calculations](../scripts/plan_paired_acquisitions.py)

## What the public archives establish about independence

| Source | Independently available drive and experimental units | Consequence for this study |
|---|---|---|
| Tavares Martins et al., optical trap | A separate photodiode measures modulated laser power. The authors assign a different bead to each amplitude. The public notebook identifies no distinct chamber per file. | Two bead/amplitude groups, each with a fast and a slow recording. The same-amplitude, new-preparation question stays open. [Dataset and calibration notebooks](https://doi.org/10.5281/zenodo.17201161) |
| NASA PCoE, randomized battery use | Four named physical cells with programmed charge/discharge operations, measured voltage and an independently logged current channel. | A forced-response check on four cells. Pulse order and history differ. Manufacturing batches are uncontrolled. [NASA data description](https://data.nasa.gov/dataset/randomized-battery-usage-1-random-walk) |
| Di Terlizzi et al., switching optical trap | The public columns contain time, position and restoring force. The physical experiment measured trap position, but the deposited traces require both response columns to reconstruct it. | An inferred command cannot serve as an independent actuator record for this comparison. [Dryad archive](https://doi.org/10.5061/dryad.h44j0zpsw) · [Supplement, §S9A](https://pure.mpg.de/rest/items/item_3609824_3/component/file_3609827/content) |
| Monter et al., driven stage | The apparatus records stage position and camera exposure. The experimental logs organize runs by protocol and repetition, with no identifiable independent preparation for each run. | A candidate for a signed spatial drive. Counting runs as preparations would overstate replication. [Data and logbooks](https://doi.org/10.5281/zenodo.16979959) |
| Fantetti et al., reciprocating steel contacts | Separate shaker-force and specimen-response measurements. The Imperial summary identifies remounted or remachined contacts across multiple run IDs. | A candidate for a closed friction-loop test. Group reused pairs before counting specimens and retain load, area and apparatus as design factors. [Archive, specimen summaries and methods](https://data.mendeley.com/datasets/gy587m7gx7/1) |

For a direct repeat of the original colloid experiment, record signed stage velocity synchronized to the camera in each independently prepared suspension. Blind the evaluator to acquisition dates and keep an unwrapped two-position comparator alongside equal-budget phase-only rules. This preserves the transport question from the original experiment. Varying trap stiffness tests a different physical mechanism. [Original colloid results](../results/colloid_transfer/REPORT.md)
