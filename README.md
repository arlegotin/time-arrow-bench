# Time Arrow Bench

**Can you tell whether a recording is playing backward?** Time Arrow Bench gives you a four-light system where the answer is known. Counting how many lights are on hides every clue to time direction. Tracking *which* lights stay on reveals it. Use the paired datasets below to test your own detector.

## What we found

- **Four lights.** Each time a light’s clock rings, it switches on and its two neighbors switch off. Once the system settles, a count record and its reverse are equally likely, however long you record. At a short interval between snapshots, tracking which lights stayed on detected the difference in **199 of 200** simulated datasets. [Why counting loses the signal](docs/MATHEMATICS.md) · [Test results](results/REPORT.md)
- **Mouse retinas.** We set the rules on 13 recordings and tested them on 154 one-minute clips from 11 recordings in another study. Counting active cells picked the forward direction **62.7%** of the time. Tracking which cells stayed active also scored **62.7%**. Combining them scored **59.7%**. Ties earned half credit. Chance was 50%. [Retinal results and figure](https://github.com/arlegotin/time-arrow-bench/blob/v0.4.0/results/retinal_waves/REPORT.md)
- **Optical trap.** Across ten recordings, instrument timing alone distinguished compression from reversed expansion in **98.6%** of pair comparisons. Adding the bead measurement raised that to **99.2%**. Most of the clue came from the instrument. [Timing controls](https://github.com/arlegotin/time-arrow-bench/blob/v0.4.0/results/optical_fixed_drive_repeats/REPORT.md)

## Try it on two small datasets

Each file contains **512 independent pairs of snapshots**. Each bit represents one light. Use `dsp` for the irreversible system and `refresh` for its reversible control. Keep each earlier snapshot (`starts`) paired with its later snapshot (`ends`). [Four-light data](results/fixtures/dsp/observations.npz) · [Reversible control](results/fixtures/refresh/observations.npz)

Look at pairs where at least one light stayed on. The number of lit lights **grew 52 times and shrank 13 times** in the irreversible system. In the reversible control, it grew 32 times and shrank 38 times.

<details>
<summary>Run the example with Python 3.12 and NumPy</summary>

Run these commands from the repository root.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install numpy==2.3.5
.venv/bin/python - <<'PY'
import numpy as np

for name in ("dsp", "refresh"):
    with np.load(f"results/fixtures/{name}/observations.npz") as data:
        earlier, later = data["starts"], data["ends"]
    stayed_on = (earlier & later) != 0
    before, after = np.bitwise_count(earlier), np.bitwise_count(later)
    grew = np.count_nonzero(stayed_on & (after > before))
    shrank = np.count_nonzero(stayed_on & (after < before))
    print(f"{name}: grew {grew}, shrank {shrank}")
PY
```

</details>

## Explore or reproduce the studies

- **Choose what to measure.** See how sensor placement and the timing of readings change what a detector can see. [Sensor placement and colloids](https://github.com/arlegotin/time-arrow-bench/blob/v0.4.0/docs/OBSERVING_IRREVERSIBILITY.md) · [Sampling at a fixed budget](results/detectability_frontier/REPORT.md) · [Battery pulses](https://github.com/arlegotin/time-arrow-bench/blob/v0.4.0/results/signed_drive_battery/report.md)
- **Reproduce the results.** Replay the retinal comparison from a 2.8 MB public download, or download the full evidence archive with its checksums and frozen protocols. [Retinal replay instructions](https://github.com/arlegotin/time-arrow-bench/blob/v0.4.0/results/retinal_waves/REPORT.md#reproduce-the-result) · [Full v0.4.0 release](https://github.com/arlegotin/time-arrow-bench/releases/tag/v0.4.0)

**Citation** · Artem Legotin, *Time Arrow Bench*, v0.4.0 (2026). Original code uses AGPL-3.0-only. Original writing, figures and result compilations use CC BY 4.0. Development and editing used AI assistance. [Version DOI](https://doi.org/10.5281/zenodo.24861626) · [License and credits](LICENSING.md) · [Data sources](THIRD_PARTY_NOTICES.md)
