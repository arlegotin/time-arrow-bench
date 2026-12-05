"""Post hoc ranking by drive-monitor transition width for the fixed-drive recordings."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import run_optical_fixed_drive_repeats as experiment
    from . import run_signed_drive_optical as optical
else:
    import run_optical_fixed_drive_repeats as experiment
    import run_signed_drive_optical as optical


OUTPUT = experiment.OUT / "timing_width.csv"
METRICS = ("integer_05_95", "interpolated_05_95", "interpolated_10_90")


def transition_widths(power, leg):
    """Widths in sample intervals between thresholds of the normalized, smoothed PD."""
    if leg.start < 3 or leg.stop + 3 >= len(power):
        raise ValueError("insufficient three-sample padding around retained transition")
    values = power[leg.start - 3:leg.stop + 4]
    if values[0] > values[-1]:
        values = values[::-1]
    times = []
    for level in (.05, .1, .9, .95):
        crossings = np.flatnonzero((values[:-1] <= level) & (values[1:] > level))
        if len(crossings) != 1:
            raise ValueError(f"expected a unique crossing of {level} at transition {leg.start}")
        j = crossings[0]
        times.append(j + (level - values[j]) / (values[j+1] - values[j]))
    return leg.stop - leg.start, times[3] - times[0], times[2] - times[1]


def build(cache, figure_path=None):
    manifest = experiment.MANIFEST.read_bytes()
    if hashlib.sha256(manifest).hexdigest() != experiment.MANIFEST_HASH:
        raise ValueError("fixed-drive source manifest differs from the original study")
    members = json.loads(manifest)["files"]
    sample_rate = json.loads(optical.MANIFEST.read_text())["sample_rate_hz"]
    rows, test_durations_us = [], []
    for member in members:
        path = cache / member["name"]
        if not optical.verified(path, member):
            raise ValueError(f"{path}: missing or failed SHA-256 verification")
        raw = np.load(path, mmap_mode="r", allow_pickle=False)
        if list(raw.shape) != member["shape"] or raw.dtype.str != member["dtype"]:
            raise ValueError(f"{path}: raw geometry differs from manifest")

        # The PD channel sets both transition thresholds and the eligible cycle pairs.
        _, norm, _, pairs, _ = optical.align(raw[:, 1], member["duration_tau_r"])
        development = member["version"] == 0
        if development:
            pairs = pairs[optical.TRAIN:]
        if not pairs:
            raise ValueError(f"{path}: no eligible width comparisons")
        widths = np.array([[transition_widths(norm, leg) for leg in pair] for pair in pairs])
        if figure_path is not None and not development:
            test_durations_us.append(widths[:, :, 2] * (1e6 / sample_rate))
        if development:
            # Use only the development file's integer widths to orient all three metrics.
            up, down = widths[:, :, 0].T
            sign = int(np.sign(up.mean() - down.mean()))
        for i, method in enumerate(METRICS):
            up, down = widths[:, :, i].T
            ranked = optical.rank(sign * up, sign * down)
            row = {"version": member["version"], "role": "development" if development else "held_out",
                   "width_method": method, "n_pairs": len(pairs), "sample_interval_us": 1e6 / sample_rate,
                   "width_score_sign": sign}
            for name, values in (("up", up), ("down", down)):
                q25, median, q75 = np.percentile(values, [25, 50, 75])
                row.update({f"{name}_mean_samples": values.mean(), f"{name}_q25_samples": q25,
                            f"{name}_median_samples": median, f"{name}_q75_samples": q75})
            row.update(auc=ranked["auc"], adjacent_accuracy=ranked["adjacent_accuracy"],
                       all_ties=ranked["all_ties"], adjacent_ties=ranked["adjacent_ties"])
            rows.append(row)
    if figure_path is not None:
        plot_durations(np.concatenate(test_durations_us), figure_path)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def plot_durations(values, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    bins = np.arange(np.floor(values.min()), np.ceil(values.max()) + 0.5, 0.5)
    for durations, color, label in zip(
            values.T, ("#216489", "#ab512d"), ("Compression", "Expansion"), strict=True):
        ax.hist(durations, bins=bins, weights=np.full(len(durations), 100 / len(durations)),
                histtype="stepfilled", alpha=.56, color=color, label=label)
    ax.set(xlabel="Time to cross 10%–90% of the power range (μs)",
           ylabel="Percent of ramps per 0.5 μs bin")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=optical.default_cache())
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, default=OUTPUT, help="Destination CSV path")
    mode.add_argument("--verify", nargs="?", const=OUTPUT, type=Path,
                      help="Replay and compare with the saved CSV (defaults to the study result)")
    parser.add_argument("--figure", type=Path, help="Draw the distribution of held-out 10–90% widths")
    args = parser.parse_args()
    result = build(args.cache, args.figure)
    if args.verify:
        path = args.verify / OUTPUT.name if args.verify.is_dir() else args.verify
        if path.read_bytes() != result:
            raise ValueError(f"replay differs: {path}")
        print(f"Verified {path}")
    else:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_bytes(result)
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
