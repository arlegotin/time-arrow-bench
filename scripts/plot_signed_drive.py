"""Plot specimen-level optical ranking results from the two study summaries."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(result_dir, destination):
    primary = json.loads((result_dir / "summary.json").read_text())["conditions"]
    audit = json.loads((result_dir / "waveform.json").read_text())["conditions"]
    waveforms = {(row["amplitude"], row["duration_tau_r"]): row for row in audit}
    cases = sorted(primary, key=lambda row: (row["amplitude"], row["duration_tau_r"]))
    figure, ax = plt.subplots(figsize=(8, 3.65), layout="constrained")
    y = np.arange(len(cases))[::-1]
    optical = [case["methods"]["primary"]["auc"] for case in cases]
    endpoints = [case["methods"]["endpoints"]["auc"] for case in cases]
    timing = [waveforms[(case["amplitude"], case["duration_tau_r"])]["models"]["timing"]["auc"] for case in cases]
    ax.axvline(50, color="0.5", linestyle=":", linewidth=1.3, label="Chance")
    for idx, (values, name, color, marker) in enumerate((
        (optical, "32 bead readings", "#1a5987", "o"),
        (endpoints, "2 bead readings", "#ba5532", "s"),
        (timing, "Instrument timing only", "#48724d", "^"),
    )):
        ax.scatter(100*np.array(values), y + (1-idx)*.17, color=color, marker=marker, s=48, label=name)
    ax.set_yticks(y, [f"{'2×' if case['amplitude']==1 else '11×'} final stiffness, "
                      f"{'fast' if case['duration_tau_r']==.1 else 'slow'}" for case in cases])
    ax.set(xlabel="Correct ranking of a compression and a reversed expansion (%)",
           xlim=(45, 85), ylim=(-.55, len(cases)-.45), xticks=np.arange(45, 86, 5))
    ax.grid(axis="x", alpha=.13)
    ax.legend(loc="lower center", bbox_to_anchor=(.44, 1.0), frameon=False, ncol=2)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    figure.savefig(destination, dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/signed_drive_optical"))
    parser.add_argument("--output", type=Path, default=Path("results/signed_drive_optical/orientation.png"))
    args = parser.parse_args()
    plot(args.results, args.output)
