# Choosing what to record

With 512 independent pairs of two-site readings on a four-vertex cycle with unit-rate clocks in stationarity, observing the two opposite sites (0,2) gave 949 detections in 1,000 datasets, versus 49 for the adjacent sites (0,1). The lag was $\log(4/3)$ and both used the same conditional Bowker rule. The corresponding matched-null counts were 46 and 57. The [graph proof](SENSOR_PLACEMENT.md) gives an exact criterion for which retained site sets can ever reveal direction, including for heterogeneous clock rates. All 65,534 small graph/rate/sensor checks agreed with the criterion.

The physical test used positions of colloidal particles in a periodic optical field. Each of three schedules retained 32 positions in the same 558 s. For the original camera-sign rule the driven burst-minus-sparse changes in orientation accuracy were **−1.9, +5.6 and −3.7 percentage points** on the three held-out measurement dates. The prespecified acquisition screen failed. Ordinary unwrapped velocities on development recordings showed strong transport in **opposite camera directions** across files labeled driven. The archive documents drive speed and gives no signed setting for each file. [Physical study, denominators and evidence](../results/colloid_transfer/REPORT.md) · [Source experiment](https://doi.org/10.1039/D4SM01189A)

A supplemental analysis of the same recordings selected one reference particle per recording before reading scores, measured its two unwrapped endpoints in known chronological order, and excluded it from the targets. Given that reference, bursts improved forced orientation of the other tracks over sparse short-lag pairs by **7.0, 7.0 and 2.2 points**. Regularly spaced phase readings were within **one point** of bursts on each date. If an instrument retains unwrapped position, two endpoints of the target achieved **98.4–99.1%** accuracy with the same reference. The reference sign is additional information shared by all comparators. Reversing the entire movie reverses both the reference and the target, so the supplemental result answers a conditional orientation question. The three dates share a preparation. Neither experiment measures the detection power of an unknown biological or physical system. [Supplemental protocol](../protocols/colloid_reference_v1.json) · [All ten supplemental accuracies](../results/colloid_transfer/reference/evaluate/accuracy.json)

On a separately solvable stationary diffusion with weak drift, bursts increased the probability of rejecting reversibility from **31.5% to 50.7%** at a nominal 5% significance level. A regular schedule reached **89.2%**. Each replicate comprised eight independent trajectories with exact whole-path orientation randomization. A scalar cosine channel loses the entire direction, and a regular full-phase sensor can also lose it at a half-turn alias. These controls distinguish information absent from the recordings from information missed by a statistic. [Synthetic report and gate](../results/phase_benchmark/REPORT.md)

## Reproduce the study

Use Python 3.12 and the packages pinned in `requirements.lock.txt`. From the repository root, install the package in an environment and run:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python -m scripts.run_sensor_placement --verify results/sensor_placement
.venv/bin/python -m scripts.run_phase_benchmark --verify results/phase_benchmark
.venv/bin/python -m scripts.fetch_colloids
cache_dir=$(.venv/bin/python -c 'from scripts.fetch_colloids import default_cache; print(default_cache())')
.venv/bin/python -m scripts.run_colloid_transfer --verify results/colloid_transfer --cache "$cache_dir"
.venv/bin/python -m scripts.colloid_reference --verify results/colloid_transfer
.venv/bin/python -m scripts.report_colloid_transfer results/colloid_transfer
```

The downloader checks all 26 objects, 5,697,957,770 bytes in total, against the source MD5 and pinned SHA-256 digests. Its default user cache is outside the checkout. Use `--cache DIR` to choose another location and pass that path to the physical verifier. The original simulation runner has a 4 GiB project-size budget. The public export verifier can run the entire observation study in one command from an exported snapshot with `.venv/bin/python scripts/verify_public_release.py --root . --study-cache "$cache_dir"`.

The protocols, analysis code and development decisions were committed locally at `8776803` before scoring the held-out coordinates. The original plan predates both physical studies. The reference-track protocol was added after the opposing camera currents were found in development. It preserves the original primary result and its failure criteria. The original public v0.3.0 DOI identifies the earlier synthetic release. The public v0.4.0 release includes the follow-up evidence. [Frozen primary protocol](../protocols/phase_budget_v1.json) · [Physical development decisions](../results/colloid_transfer/develop/freeze.json) · [Reference selection lock](../results/colloid_transfer/reference/develop/freeze.json) · [Raw data and license](https://doi.org/10.5281/zenodo.13908799)
