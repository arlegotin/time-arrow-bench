"""Render the descriptive physical study from its frozen decisions."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.run_colloid_transfer import HELDOUT, SCHEDULES


def read(path):
    return json.loads(path.read_bytes())


def percent(p):
    return f"{100 * p:.1f}%"


def pp(p):
    return f"{100 * p:+.1f}"


def reference_results(root):
    folder = root / "reference/evaluate"
    if not folder.is_dir():
        return []
    status = read(folder / "date_status.json")
    acc = read(folder / "accuracy.json")
    contrasts = read(folder / "comparisons.json")["heldout_date_contrasts"]
    lines = ["", "## Orienting a target track with a separate reference particle", "",
             "After the development files showed opposite camera currents, a second protocol was frozen in local commit "
             "`8776803` before evaluating the other dates. For each recording, a hash of eligible particle IDs "
             "selected one reference before scores were read. Two chronological unwrapped endpoint positions of that "
             "particle set a direction. The reference was excluded from every accuracy calculation. All methods use "
             "the same reference and the same remaining tracks, with the same rule on passive recordings. The extra "
             "cost is two unwrapped positions per recording in addition to the 32 phase readings per target.",
             "", "| Date | Eligible / scored, both conditions | Extra reference reads | Driven sparse sine | Driven burst sine | Gain, pp | Driven regular sine | Driven regular principal | Driven unwrapped | Passive burst sine |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for date in HELDOUT:
        if not contrasts.get(date):
            lines.append(f"| {date} | Incomplete | — | — | — | — | — | — | — | — |")
            continue
        a = acc[date]["driven"]["nominal"]
        c, n = contrasts[date], status[date]
        lines.append(f"| {date} | {n['eligible']}/{n['scored']} | {n['reference_position_reads']} | "
                     f"{percent(a['sparse.sine'])} | {percent(a['burst.sine'])} | {pp(c['burst_minus_sparse_sine'])} | "
                     f"{percent(a['regular.sine'])} | {percent(a['regular.principal'])} | "
                     f"{percent(a['unwrapped.velocity'])} | {percent(c['passive_burst_sine'])} |")
    lines += ["", "The target is the orientation of a separately presented particle track, given a reference particle "
              "whose chronological orientation is known. Reversing the entire movie flips both signs together. "
              "Shared motion can correlate two passive particles, so this endpoint alone cannot establish microscopic "
              "irreversibility or a 5% false-positive rate. The reference measures a camera-frame current and supplies "
              "no independent actuator label. [Supplemental protocol](../../protocols/colloid_reference_v1.json) · "
              "[Reference IDs and costs](reference/evaluate/reference_tracks.csv) · [All date-level comparisons](reference/evaluate/accuracy.json)."]
    return lines


def render(root):
    dev, evaluation = root / "develop", root / "evaluate"
    freeze, triage = read(dev / "freeze.json"), read(evaluation / "triage.json")
    accuracy = read(evaluation / "accuracy.json")
    recordings = read(evaluation / "recordings.json")
    selected = freeze["selected_sparse_comparator"]
    lines = ["# Reading the direction of measured colloid motion", ""]
    if triage["complete"]:
        gain = median(triage["gain_by_date"].values())
        versus = median(triage["gain_vs_selected_by_date"].values())
        lines += [f"The median held-out change in phase-only orientation accuracy was **{pp(gain)} percentage points** "
                  "when a budget of 32 position readings per trajectory was allocated to bursts instead of sparse pairs. "
                  f"The corresponding median change against the development-selected sparse comparator "
                  f"(`{selected}`) was **{pp(versus)} points**. "
                  f"The prespecified numerical screen **{'passed' if triage['passes_numerical_screen'] else 'failed'}**.", ""]
    else:
        lines += ["At least one held-out condition lacks eligible tracks. The planned three-date comparison is incomplete.", ""]
    lines += ["The optical field has a 4.135 µm period. The primary score uses position modulo one period "
              "and the mean sine of 3 s phase increments. Sparse pairs give 16 increments. Four bursts give 28. "
              "Every schedule spans 558 s. Increasing phase was scored in the direction determined from the development-date "
              f"unwrapped current (axis sign {freeze['direction']:+d}). A tie earns half credit. "
              "Each displayed percentage is the fraction correctly oriented within a recording, averaged equally over segments "
              "of each parent recording and then over parents on the same date. The driven files share preparation 2411. "
              "These are conditional accuracies on archived tracks, with exactly three held-out measurement dates. Dates in the tables use DDMM.",
              "", "![Phase-only orientation accuracy by date](orientation.png)", "",
              "## Held-out accuracy", "",
              "| Date | Condition | Eligible / parsed / workbook tracks | Sparse sine | Burst sine | Regular sine | Sparse principal | Burst principal | Regular principal | Sparse sector | Burst sector | Regular sector | Unwrapped endpoint |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for date in HELDOUT:
        for condition in ("driven", "passive"):
            files = [r for r in recordings if (r["date"], r["condition"]) == (date, condition)]
            n = sum(r["n_eligible"] for r in files)
            total = sum(r["n_tracks"] for r in files)
            listed = sum(r["diagnostics"]["expected_tracks"] for r in files)
            a = accuracy.get(date, {}).get(condition, {}).get("nominal", {})
            keys = [f"{sch}.{score}" for score in ("sine","principal","sector") for sch in SCHEDULES] + ["unwrapped.velocity"]
            vals = " | ".join(percent(a[key]) if key in a else "—" for key in keys)
            lines.append(f"| {date} | {condition} | {n}/{total}/{listed} | {vals} |")
    if triage["complete"]:
        methods = [f"{s}.{m}" for s in SCHEDULES for m in ("sine", "principal","sector")]
        avgs = {key: mean(accuracy[d]["driven"]["nominal"][key] for d in HELDOUT) for key in methods}
        winners = [m for m in methods if avgs[m] == max(avgs.values())]
        lines += ["", f"Across the three dates, the highest descriptive equal-date mean for a phase-only "
                  f"rule was {percent(max(avgs.values()))} ({', '.join(winners)}). "
                  "This ranking uses the held-out results. The prespecified comparison above uses only the sparse rule selected on 2811. "
                  "Unwrapped endpoint displacement uses the full position coordinate and has the same value under all schedules.", "",
                  "## Passive controls and acquisition sensitivity", "",
                  "| Date | Sparse sine | Burst sine | Regular sine | Eligible / parsed |",
                  "|---|---:|---:|---:|---:|"]
        for date in sorted(accuracy):
            if "passive" in accuracy[date]:
                a = accuracy[date]["passive"]["nominal"]
                rows = [r for r in recordings if r["condition"]=="passive" and r["date"]==date]
                lines.append(f"| {date} | {percent(a['sparse.sine'])} | {percent(a['burst.sine'])} | {percent(a['regular.sine'])} | "
                             f"{sum(r['n_eligible'] for r in rows)}/{sum(r['n_tracks'] for r in rows)} |")
        lines += ["", "Median held-out driven burst-minus-sparse change using each calibration setting.", "",
                  "| Setting | Signed sine, pp | Sector current, pp |", "|---|---:|---:|"]
        for variant in ("nominal","half_sector","short_period","long_period"):
            vals = [accuracy[d]["driven"][variant] for d in HELDOUT]
            value = median(a["burst.sine"]-a["sparse.sine"] for a in vals)
            sector = median(a["burst.sector"] - a["sparse.sector"] for a in vals)
            lines.append(f"| {variant} | {pp(value)} | {pp(sector)} |")
        lines += ["", "The half-sector offset changes only the sector comparator. The other sensitivities use 99% or 101% "
                  "of the nominal optical period. Complete method-by-date sensitivities are in [accuracy.json](evaluate/accuracy.json)."]
    if triage["complete"]:
        lines += ["", "| Date | Burst minus sparse sine, pp | Burst minus selected sparse, pp | Driven parents / segments |",
                  "|---|---:|---:|---:|"]
        for date in HELDOUT:
            k = [r for r in recordings if r["condition"]=="driven" and r["date"]==date]
            lines.append(f"| {date} | {pp(triage['gain_by_date'][date])} | {pp(triage['gain_vs_selected_by_date'][date])} | "
                         f"{len(set(r['parent_recording'] for r in k))}/{len(k)} |")
    lines.extend(reference_results(root))
    drift = freeze["development_velocity_um_s"]
    lines += ["", "## Development and recording checks", "",
              f"On 2811 the mean unwrapped endpoint velocities were {drift['driven']:.5f} µm/s under drive and "
              f"{drift['passive']:.5f} µm/s under passive conditions. The source paper reports on the order of 12 spatial periods "
              "of transport per half hour under drive. The archive reports a stage velocity of 0.053 µm/s. "
              "The velocities above describe particles over the centered window. The separate full-recording estimates "
              "in the three driven development files were about −0.029, −0.029 and +0.029 µm/s (463a, 464a and 464b). "
              "The native sign pooled across files therefore understates transport magnitude. The public metadata label each "
              "file as driven and supply no signed actuator direction. The primary test uses a single camera-axis sign. "
              "A time-forward track moving in the opposite camera direction can score as reversed. The trained sign is "
              "an assumption of that measurement rule.",
              "", "The extraction requires all 84 frame positions in the union of the three schedules, with no interpolation. "
              "Each individual scoring rule gets 32. For two equally central starts the last choice is deterministic from the "
              "recording name and a frozen hash, independent of coordinates. The physical results have no randomization p-value. "
              "The source positions "
              "come from full-rate tracking. A camera taking only the retained readings could give different localization or identity errors. "
              "The archive contains complete frame sequences for all 1,224 passive tracks and all 1,168 driven tracks. "
              "Edge exclusions and recorded dropout were zero in both groups. The archive cannot quantify detections "
              "or tracks discarded by the original tracking pipeline. The eligibility ledger includes all supplied particle IDs. "
              "The source MD5 and SHA-256, frame range, three temporal "
              "occupancy histograms, transport and dropout by thirds, and edge statistics are stored per recording.",
              ""]
    flags = triage["flagged_matched_recordings"]
    if flags:
        lines += [f"- {rec}: {', '.join(notes)}" for rec,notes in flags.items()]
        lines += ["", "Directional scores on flagged recordings describe orientation of those archived paths. "
                  "A stationary-current interpretation requires resolving the flagged variation."]
    else:
        lines += ["Every matched recording passed the gross trend and eligibility screens. These finite checks permit residual drift."]
    lines += ["", "## Evidence and replay", "",
              "The two stages retain per-track scores, eligibility decisions, recording and date summaries, and hashes. "
              "Each source file was checked against the public archive. Replay reads the original coordinates and rebuilds both stages. "
              "Use Python 3.12 with the repository's locked dependencies and run the commands from the study root.", "",
              "```sh",
              "PYTHONPATH=src .venv/bin/python -m scripts.fetch_colloids",
              "cache_dir=$(.venv/bin/python -c 'from scripts.fetch_colloids import default_cache; print(default_cache())')",
              'PYTHONPATH=src .venv/bin/python -m scripts.run_colloid_transfer --verify results/colloid_transfer --cache "$cache_dir"',
              "PYTHONPATH=src .venv/bin/python -m scripts.colloid_reference --verify results/colloid_transfer",
              "PYTHONPATH=src .venv/bin/python -m scripts.report_colloid_transfer results/colloid_transfer",
              "```", "",
              "Source data by Dieball, Mohebi-Satalsari, Zuccolotto-Bernez, Egelhaaf, Escobedo Sanchez and Godec, CC BY 4.0. "
              "[Data and file checksums](https://doi.org/10.5281/zenodo.13908799) · [Experimental methods](https://doi.org/10.1039/D4SM01189A) · "
              "[Development freeze](develop/freeze.json) · [Held-out decisions](evaluate/triage.json) · [Eligibility](evaluate/eligibility.csv) · "
              "[Per-recording diagnostics](evaluate/recordings.json) · [Per-recording accuracy](evaluate/recording_accuracy.csv)"]
    (root / "REPORT.md").write_text("\n".join(lines)+"\n")
    fig, axes = plt.subplots(1,2,figsize=(8.8,3.8),sharey=True,layout="constrained")
    names = {"sparse.sine":"Sparse sine", "burst.sine":"Burst sine", "regular.sine":"Regular sine",
             "unwrapped.velocity":"Unwrapped endpoint"}
    for ax,condition in zip(axes,("passive","driven"),strict=True):
        ax.axhline(.5,linestyle=":",color=".45",linewidth=1)
        for key,(marker,color) in zip(names, (("o","#365787"),("s","#b74721"),("^","#587c42"),("x","#272727")),strict=True):
            vals=[accuracy.get(d,{}).get(condition,{}).get("nominal",{}).get(key,float("nan")) for d in HELDOUT]
            ax.plot(range(3),vals,marker=marker,color=color,linewidth=1.5,label=names[key])
        ax.set(xticks=range(3),xticklabels=("29 Nov","30 Nov","1 Dec"),ylim=(-.02,1.04),title=condition.capitalize())
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Fraction correctly oriented")
    axes[1].legend(fontsize=8,loc="lower right")
    fig.savefig(root / "orientation.png",dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    render(parser.parse_args().out)
