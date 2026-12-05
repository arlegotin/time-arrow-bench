"""Fit on Xu2011, orient Kirkby2013 minutes and replay the frozen retinal-wave study."""

import argparse
import csv
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "protocols/retinal_waves_v1.json"
PROTOCOL_HASH = "b01c0f6f99cbd13e79181264996d8f57826e0d4442a77e1e560bd7494cb57241"
METHODS = ("overlap", "uniform_count", "count2", "count3", "joint", "residual")
COUNT_METHODS = ("uniform_count", "count2", "count3")
DEVELOP, EVALUATE = "Xu2011", "Kirkby2013"
PRODUCTS = ("windows.csv", "recordings.csv", "surrogates.csv", "summary.json")
TOL = 1e-10
DRAWS = 99


def credits(scores):
    """Credit for selecting the chronological version of a window."""
    values = np.asarray(scores, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite orientation score")
    return .5 + .5 * ((values > TOL).astype(int) - (values < -TOL).astype(int))


def choose_sign(grouped_files, method):
    by_group = defaultdict(list)
    for group, scores in grouped_files:
        by_group[group].append(float(credits(scores[method]).mean()))
    accuracy = mean(mean(files) for files in by_group.values())
    return -1 if accuracy < .5 - 1e-14 else 1


def control_summary(observed, draws):
    macro = draws.mean(axis=1)
    return {
        "mean_accuracy": float(macro.mean()),
        "central_95pct_draws": np.quantile(macro, [.025, .975]).tolist(),
        "upper_rank_including_observed": (1 + int((macro >= observed - 1e-14).sum())) / (1 + len(macro)),
    }


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def equal_endpoint_counts(rows):
    """Post hoc check for arrows within minutes whose count starts and ends alike."""
    scores = [float(r["count2"]) for r in rows if int(r["first_count"]) == int(r["last_count"])]
    return {"windows": len(scores), "count2_accuracy": float(credits(scores).mean()) if scores else None}


def summarize(window_rows, surrogate_rows):
    """Reconstruct evaluation accuracies and controls directly from the saved decisions."""
    external = defaultdict(list)
    for row in window_rows:
        if row["study"] == EVALUATE:
            external[row["recording"]].append(row)
    if len(external) != 11 or any(len(rows) != 14 for rows in external.values()):
        raise ValueError("incomplete external minutes")
    observed = {}
    ties = Counter()
    for rec, rows in sorted(external.items()):
        if sorted(int(r["start_s"]) for r in rows) != list(range(60, 900, 60)):
            raise ValueError("duplicate or missing external window")
        observed[rec] = {}
        for method in METHODS:
            c = credits([float(r[method]) for r in rows])
            observed[rec][method] = float(c.mean())
            ties[method] += int((c == .5).sum())
    macro = {m: mean(r[m] for r in observed.values()) for m in METHODS}

    lookup = {(int(r["draw"]), r["recording"]): r for r in surrogate_rows}
    if len(lookup) != len(surrogate_rows) or set(lookup) != {
        (i, rec) for i in range(DRAWS) for rec in external
    }:
        raise ValueError("incomplete or duplicated surrogate grid")
    controls = {}
    for method in METHODS:
        draws = np.array([[float(lookup[i, rec][method]) for rec in observed] for i in range(DRAWS)])
        if method in COUNT_METHODS and not np.allclose(draws, [r[method] for r in observed.values()], atol=1e-14, rtol=0):
            raise ValueError("count classifier changed after conditional shuffling")
        controls[method] = control_summary(macro[method], draws)
    gain = macro["joint"] - macro["count2"]
    files_won = sum(r["joint"] > r["count2"] + 1e-14 for r in observed.values())
    return {
        "external_recordings": len(external), "external_windows": sum(map(len, external.values())),
        "accuracy": macro, "tied_windows": dict(ties), "per_recording_accuracy": observed,
        "joint_minus_count2_pp": 100 * gain, "positive_gain_recordings": files_won,
        "practical_gain_criterion_met": gain >= .05 - 1e-14 and files_won >= 6,
        "overlap_minus_uniform_count_pp": 100 * (macro["overlap"] - macro["uniform_count"]),
        "conditional_controls": controls,
        "posthoc_equal_endpoint_counts": equal_endpoint_counts(row for rows in external.values() for row in rows),
    }


def run(cache, output):
    from scripts.retinal_wave_inputs import load_recordings
    from scripts.retinal_wave_scores import diagnostics, fit, score, shuffle_masks

    if sha256(PROTOCOL.read_bytes()).hexdigest() != PROTOCOL_HASH:
        raise ValueError("retinal study protocol hash differs from frozen version")
    records = [(s, g, r, masks.reshape(14, 600)) for s, g, r, masks in load_recordings(cache)]
    if Counter(s for s, _, _, _ in records) != {DEVELOP: 13, EVALUATE: 11}:
        raise ValueError("unexpected study split")
    if len({r for _, _, r, _ in records}) != len(records):
        raise ValueError("duplicate recording")
    dev = sorted((r, g, windows) for s, g, r, windows in records if s == DEVELOP)
    external = sorted((r, g, windows) for s, g, r, windows in records if s == EVALUATE)
    if len({g for _, g, _ in dev}) != 5:
        raise ValueError("expected five source acquisition dates")

    model = fit(np.concatenate([w for _, _, w in dev]))
    grouped_files = [(group, score(w, model)) for _, group, w in dev]
    signs = dict.fromkeys(METHODS, 1)
    for method in ("overlap", "uniform_count", "residual"):
        signs[method] = choose_sign(grouped_files, method)

    window_rows, recording_rows, surrogate_rows = [], [], []
    for study, subset in ((DEVELOP, dev), (EVALUATE, external)):
        for idx, (rec, group, windows) in enumerate(subset):
            raw = score(windows, model)
            backward = score(windows[:, ::-1], model)
            fixed = {m: raw[m] * signs[m] for m in METHODS}
            meta = {"study": study, "group": group, "recording": rec}
            per_file = dict(meta, **diagnostics(windows))
            for method in METHODS:
                if not np.allclose(raw[method], -backward[method], rtol=0, atol=TOL):
                    raise ValueError(f"{rec}: reversal disagrees for {method}")
                c = credits(fixed[method])
                if not np.array_equal(c, 1 - credits(backward[method] * signs[method])):
                    raise ValueError(f"{rec}: reversed decision disagrees for {method}")
                per_file[f"{method}_accuracy"] = float(c.mean())
                per_file[f"{method}_ties"] = int((c == .5).sum())
            recording_rows.append(per_file)
            for i in range(14):
                row = dict(meta, start_s=60 + 60 * i, first_count=int(windows[i, 0]).bit_count(),
                           last_count=int(windows[i, -1]).bit_count())
                for m in METHODS:
                    value = float(fixed[m][i])
                    row[m] = 0 if abs(value) <= TOL else format(value, ".14g")
                window_rows.append(row)

            if study == EVALUATE:
                for draw in range(DRAWS):
                    rng = np.random.default_rng(np.random.SeedSequence([20261205, idx, draw]))
                    shuffled = shuffle_masks(windows, rng)
                    if not np.array_equal(np.bitwise_count(shuffled), np.bitwise_count(windows)):
                        raise ValueError("surrogate changed the count path")
                    results = score(shuffled, model)
                    for m in COUNT_METHODS:
                        if not np.array_equal(results[m], raw[m]):
                            raise ValueError(f"surrogate changed count score {m}")
                    surrogate_rows.append({"recording": rec, "draw": draw, **{
                        m: float(credits(signs[m] * results[m]).mean()) for m in METHODS}})
    summary = {
        "protocol_sha256": PROTOCOL_HASH, "development_recordings": len(dev),
        "development_dates": len({g for _, g, _ in dev}), "development_signs": signs,
        "surrogates_per_external_recording": DRAWS, **summarize(window_rows, surrogate_rows),
    }
    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in zip(PRODUCTS, (window_rows, recording_rows, surrogate_rows)):
        write_rows(output / filename, rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return summary


def plot_accuracy(summary, path):
    """Draw the paired primary comparison from the published score ledger."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    paired = summary["per_recording_accuracy"]
    names = sorted(paired)
    rows = [paired[name] for name in names] + [summary["accuracy"]]
    y = np.arange(len(rows))
    count, joint = ([100 * r[m] for r in rows] for m in ("count2", "joint"))
    fig = Figure(figsize=(7.1, 5.2), layout="constrained")
    ax = fig.subplots()
    ax.axvline(50, linestyle=":", color="0.5")
    ax.axhline(len(names) - .5, linewidth=.9, color=".75")
    ax.hlines(y, np.minimum(count, joint), np.maximum(count, joint), color=".6", linewidth=1.6)
    ax.scatter(count, y, s=68, facecolors="white", edgecolors="#175471", linewidths=1.7,
               label="Adjacent counts", zorder=3)
    ax.scatter(joint, y, s=24, marker="D", color="#a03d25", label="Counts + overlap", zorder=4)
    ax.set_yticks(y, [name.split("_")[1] for name in names] + ["Mean"])
    ax.invert_yaxis()
    ax.set_xlim(23, 80)
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xlabel("Correct direction, with half credit for ties")
    ax.set_ylabel("Held-out recording")
    ax.grid(axis="x", alpha=.15)
    ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle("Reading the direction of a minute of retinal activity", fontsize=15)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2, frameon=False)
    fig.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="directory containing the pinned public HDF5 files")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--verify", type=Path)
    parser.add_argument("--plot", type=Path, help="draw the paired recording comparison to a PNG")
    args = parser.parse_args()
    if args.output:
        if not args.cache:
            parser.error("--output requires --cache")
        result = run(args.cache, args.output)
        print(json.dumps({k: result[k] for k in ("accuracy", "joint_minus_count2_pp", "positive_gain_recordings")}, indent=2))
    else:
        folder = args.verify
        expected = json.loads((folder / "summary.json").read_text())
        result = expected
        rebuilt = summarize(read_rows(folder / "windows.csv"), read_rows(folder / "surrogates.csv"))
        if any(value != expected[key] for key, value in rebuilt.items()):
            raise ValueError("saved decision ledgers disagree with the reported summary")
        if args.cache:
            with TemporaryDirectory() as temporary:
                fresh = Path(temporary)
                run(args.cache, fresh)
                for name in PRODUCTS:
                    if (fresh / name).read_bytes() != (folder / name).read_bytes():
                        raise ValueError(f"raw replay differs in {name}")
            print("Raw-data replay matches all four numerical evidence files.")
        else:
            print("Decision-ledger replay matches the external accuracy and conditional controls.")
    if args.plot:
        plot_accuracy(result, args.plot)


if __name__ == "__main__":
    main()
