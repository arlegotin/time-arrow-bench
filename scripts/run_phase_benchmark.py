"""Generate or replay the 32-read stationary circular-diffusion confirmation study."""

import argparse
import csv
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
from scipy.stats import beta
from threadpoolctl import threadpool_limits

from scripts.run_dense_recording import paired_gain
from time_arrow_challenge import acquisition as ac
from time_arrow_challenge import circular
from time_arrow_challenge.report import wilson


@dataclass(frozen=True)
class Protocol:
    settings: dict
    sha256: str


def read_protocol(path):
    raw = Path(path).read_bytes()
    settings = json.loads(raw)
    if settings["version"] != "phase_budget_v1" or settings["synthetic"]["paths_per_group"] != 8:
        raise ValueError("unsupported phase protocol")
    for name in settings["schedules"]:
        frames, pairs = ac.phase_schedule(name)
        lag = settings["regular_lag_frames" if name == "regular" else "lag_frames"]
        if not (len(frames) == len(set(frames)) == settings["reads"]
                and frames[0] == 0 and frames[-1] == settings["horizon_frames"]
                and np.array_equal(frames, frames[-1]-frames[::-1])
                and len(pairs) == settings["pairs"][name]
                and np.all(frames[pairs[:, 1]]-frames[pairs[:, 0]] == lag)):
            raise ValueError("schedule disagrees with phase protocol")
    return Protocol(settings, hashlib.sha256(raw).hexdigest())


ORIENTATION = ("signed_sine", "principal_current", "sector_current", "reference_lr", "oracle_lr")
FILES = ("decisions.npz", "detection.csv", "orientation.csv", "paired.csv", "summary.json", "gate.json", "REPORT.md", "runtime.json")


def reference_checks(protocol):
    """Check the actual gaps against an independent Fourier density on a frozen angular grid."""
    settings = protocol.settings
    c = settings["synthetic"]
    h = settings["lag_frames"]/settings["fps"]
    diffusion = c["dh"]/h
    angles = np.linspace(-np.pi, np.pi, 257)
    modes = np.arange(1, 150)
    max_kernel_error = 0.
    max_lr_error = 0.
    atan_grid = .3*np.arange(settings["reads"])
    for name in settings["schedules"]:
        times = ac.phase_schedule(name)[0]/settings["fps"]
        for omega_h in c["omega_h"]:
            reference_lr = 0.
            for gap in np.unique(np.diff(times)):
                weights = np.exp(-diffusion*gap*modes**2)
                def density(x):
                    return (1 + 2*(np.cos(x[..., None]*modes) @ weights))/(2*np.pi)
                oracle = np.exp(circular.wrapped_log_density(angles, diffusion*gap))
                max_kernel_error = max(max_kernel_error, np.abs(density(angles)-oracle).max())
                delta = np.diff(atan_grid)[np.diff(times) == gap]
                drift = omega_h*gap/h
                reference_lr += np.log(density(delta-drift)/density(delta+drift)).sum()
            production_lr = circular.direction_log_lr(atan_grid, times, omega_h/h, diffusion)
            max_lr_error = max(max_lr_error, abs(reference_lr-production_lr))
    return {"passed": bool(max(max_kernel_error, max_lr_error) <= 1e-10),
            "absolute_tolerance": 1e-10, "angular_grid_points": len(angles),
            "max_density_absolute_error": float(max_kernel_error), "max_path_lr_absolute_error": float(max_lr_error)}


def simulate(protocol, groups):
    cfg = protocol.settings
    c = cfg["synthetic"]
    schedules = [ac.phase_schedule(name) for name in cfg["schedules"]]
    frames = np.unique(np.concatenate([f for f, _ in schedules]))
    times = frames/cfg["fps"]
    h = cfg["lag_frames"]/cfg["fps"]
    diffusion, ref = c["dh"]/h, c["reference_omega_h"]/h
    paths = c["paths_per_group"]
    # Preserve the axis labels and the exact binary outcomes per group/path.
    shape = (len(c["conditions"]), len(c["observation_cases"]), len(schedules))
    pvalues = np.empty((*shape, len(c["detection_methods"]), groups), dtype=np.float64)
    orientation = np.full((*shape, len(ORIENTATION), groups, paths), -2, dtype=np.int8)
    for i, omega_h in enumerate(c["omega_h"]):
        def generator(stream):
            return np.random.default_rng(np.random.SeedSequence(c["confirmation_seed"], spawn_key=(i, stream)))
        omega = omega_h/h
        clean = circular.simulate_phase(times, omega, diffusion, generator(0), size=(groups, paths))
        noisy = clean + generator(1).normal(scale=c["localization_sd_rad"], size=clean.shape)
        coarse = circular.phase_sectors(clean, c["coarse_bins"])*(2*np.pi/c["coarse_bins"])
        for j, case in enumerate(c["observation_cases"]):
            observed = {"clean": clean, "four_bin": coarse, "localization": noisy,
                        "offset": clean+c["common_offset_rad"]}[case]
            for k, (schedule, pairs) in enumerate(schedules):
                phases = observed[..., np.searchsorted(frames, schedule)]
                for start in range(0, groups, 40):
                    block = slice(start, min(start+40, groups))
                    phi = phases[block]
                    score = {"signed_sine": ac.signed_sine(phi, pairs),
                             "principal_current": ac.principal_current(phi),
                             "sector_current": ac.sector_current(phi, cfg["sector_origin_radians"]),
                             "reference_lr": circular.direction_log_lr(phi, schedule/cfg["fps"], ref, diffusion)}
                    for m, method in enumerate(c["detection_methods"]):
                        if method == "bowker":
                            value = ac.bowker_flip_pvalue(ac.transition_tables(phi, pairs))
                        else:
                            value = ac.additive_flip_pvalue(score[method])
                        pvalues[i, j, k, m, block] = value
                    if case in ("clean", "offset"):
                        score["oracle_lr"] = circular.direction_log_lr(phi, schedule/cfg["fps"], omega, diffusion)
                    for m, method in enumerate(ORIENTATION):
                        if method in score:
                            orientation[i, j, k, m, block] = np.sign(score[method])
    return {"pvalues": pvalues, "rejected": pvalues <= c["alpha"], "orientation_sign": orientation}


def _csv(rows):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def _json(obj):
    return json.dumps(obj, indent=2, allow_nan=False, sort_keys=True) + "\n"


def _report(config, detection, paired, orientation, summary):
    gate = summary["gate"]
    rows = ["# Fixed-budget circular diffusion", "",
            f"Protocol SHA-256 `{gate['protocol_sha256']}`. The confirmation uses {gate['groups_per_condition']:,} independent groups of eight stationary paths per condition and shares each path across schedules. The clean signed-sine null gate **{'passed' if gate['passed'] else 'did not pass'}**.", "",
            "## Simulated rejection probability", "",
            "Percent of groups rejecting at 5% on clean phase. The regular schedule uses an 18 s lag. The last column gives the paired burst minus sparse difference in percentage points with a conservative 95% interval.", "",
            "| Drift × 3 s | Statistic | Sparse (%) | Burst (%) | Regular (%) | Paired difference (pp) |",
            "|---|---|---:|---:|---:|---:|"]
    c = config["synthetic"]
    for condition, drift in zip(c["conditions"], ["0", "0.10", "π"], strict=True):
        for method in c["detection_methods"]:
            subset = [r for r in detection if (r['case'], r['condition'], r['method']) == ('clean', condition, method)]
            pair = next(r for r in paired if (r['case'], r['condition'], r['method']) == ('clean', condition, method))
            rates = " | ".join(f"{r['rate']*100:.1f}" for r in subset)
            rows.append(f"| {drift} | {method} | {rates} | {pair['difference']*100:+.1f} [{100*pair['lower_95']:.1f}, {100*pair['upper_95']:.1f}] |")
    rows += ["", "## Calibration and orientation", "",
              "One-sided 95% Clopper–Pearson upper limits for the clean signed-sine passive rejection probability were "
             + ", ".join(f"{key} {v['rejections']}/{gate['groups_per_condition']} (upper {100*v['upper_95']:.2f}%)" for key,v in gate['schedules'].items())+".",
             "", "Every group-level test enumerates all 256 whole-path reversals and counts ties in the two-sided tail. For Bowker each reversed path transposes its eight-sector transition table. Sparse and burst use their declared short pairs. Regular uses every successive pair. Under stationary reversible paths on the mirror-symmetric grids, the independent path orientations make the conditional randomization rank super-uniform, including ties. Monte Carlo intervals condition on this generative setting. Wilson intervals use the independent groups. Paired intervals subtract simultaneous 97.5% two-sided exact binomial bounds for the two discordance probabilities (Bonferroni).",
             "", "The likelihood detection statistic uses the fixed reference drift magnitude 0.10/3 rad/s throughout. The true-magnitude likelihood is an orientation oracle for clean and commonly shifted phases. The reference score on four-bin or noisy data uses the clean kernel as a plug-in statistic. Bowker is time-even and has only detection results.",
             "", "Forward-orientation credit is (1 + sign)/2 on each simulated path. A zero score earns half credit. This is a separate estimand from group rejection probability. At half-turn drift the clean known-magnitude likelihood gives "
             + ", ".join(f"{r['schedule']} {100*r['mean_credit']:.2f}%" for r in orientation if (r['case'], r['condition'], r['method']) == ('clean', 'half_turn', 'oracle_lr'))+".",
             "", "## Exact controls and variance", "",
             "A uniform angle with independent wrapped increments of mean ωh and unwrapped variance 2Dh is stationary. Reversing any finite stationary record negates drift on the reflected time grid. Reflecting all angles in zero also exchanges the two drift laws and preserves every cosine reading. Thus the entire cosine-only law, and every statistic of it, is blind to drift orientation. For both quadratures the observed phasor gives E sin(Δθ) = exp(−Dh) sin(ωh). At ωh ∈ πℤ the wrapped increment kernel is even and a regular sequence of such independent increments has a reversible path law. Away from the alias the nonzero sine moment separates the laws. These full-path statements use the stationary uniform start.",
             "", "At half-turn drift and the 3 s lag the fixed-lag population sine is zero on both schedules. The regular 18 s grid is exactly blind at every gap. The sparse 34 s and burst 158 s gaps retain first-harmonic attenuation factors exp(−34/15) = 0.10366 and exp(−158/15) = 0.00002663, respectively. Their all-gap oracle uses that residual information.",
             "", "For a clean short increment, Var(sin Δθ) = [1 − exp(−4Dh) cos(2ωh)]/2 − exp(−2Dh) sin²(ωh). Short increments have disjoint interiors, hence burst variance / sparse variance = 16/28. Independent localization errors have variance σ² per reading. Adjacent burst differences share an endpoint with covariance −σ² in their phase errors, so the exact clean ratio no longer applies. Four-bin sensitivity replaces each phase by its sector’s left endpoint. Independent 0.05-radian localization noise is shared across schedules at common timestamps and the common shift sensitivity adds 0.37 radians.",
             "", "The orientation log likelihood is Σ[log k(Δθ−ωh;Dh)−log k(Δθ+ωh;Dh)] over all actual gaps. Here k(x;a) is the periodic sum of exp[−(x+2πj)²/(4a)]/√(4πa). The computation uses log image sums for a < 1 and Fourier harmonics above it. The independent Fourier checks use 257 phase values at every distinct gap and compare path scores to absolute tolerance 10⁻¹⁰. Machine-scale cancellation in a signed sum is treated as zero within eight epsilons times the sum of absolute contributions. Flip comparisons count numerical ties within 64 epsilons of the maximum orbit statistic.",
             "", "Full condition, sensitivity and method results are in [detection.csv](detection.csv), [paired.csv](paired.csv) and [orientation.csv](orientation.csv). Per-group p-values, rejection bits, and per-path orientation signs are in [decisions.npz](decisions.npz). The axis order, sentinel and numerical checks appear in [summary.json](summary.json). Runtime and peak process RSS for this machine appear in [runtime.json](runtime.json).",
             "", "Replay from the repository root with `PYTHONPATH=src .venv/bin/python -m scripts.run_phase_benchmark --protocol protocols/phase_budget_v1.json --verify results/phase_benchmark`.", ""]
    return "\n".join(rows)


def summarize(protocol, arrays):
    cfg = protocol.settings
    c = cfg["synthetic"]
    groups = arrays["rejected"].shape[-1]
    detection, paired, orientation = [], [], []
    reference = reference_checks(protocol)
    gate = {"protocol_sha256": protocol.sha256, "groups_per_condition": groups, "schedules": {}}
    for i, condition in enumerate(c["conditions"]):
        for j, case in enumerate(c["observation_cases"]):
            for m, method in enumerate(c["detection_methods"]):
                decisions = arrays["rejected"][i,j,:,m]
                for k, schedule in enumerate(cfg["schedules"]):
                    n = int(decisions[k].sum())
                    low, high = wilson(n, groups)
                    detection.append(dict(condition=condition, case=case, method=method, schedule=schedule,
                                          groups=groups, rejected=n, rate=n/groups, lower_95=low, upper_95=high))
                    if (condition, case, method) == ("passive", "clean", cfg["primary_method"]):
                        upper = float(beta.ppf(.95, n+1, groups-n)) if n < groups else 1.
                        gate["schedules"][schedule] = {"rejections": n, "upper_95": upper,
                                                       "passed": upper <= c["upper_false_positive_limit"]}
                difference = paired_gain(decisions[:2].T)
                low, high = difference["interval_95"]
                paired.append(dict(condition=condition, case=case, method=method, groups=groups,
                                   burst_only=difference["dense_only"], sparse_only=difference["sparse_only"],
                                   difference=difference["gain"], lower_95=low, upper_95=high))
            for k, schedule in enumerate(cfg["schedules"]):
                for m, method in enumerate(ORIENTATION):
                    sign = arrays["orientation_sign"][i,j,k,m]
                    if (sign == -2).all():
                        continue
                    orientation.append(dict(condition=condition, case=case, method=method, schedule=schedule,
                                            paths=sign.size, positive=int((sign > 0).sum()), ties=int((sign == 0).sum()),
                                            mean_credit=float((1+sign.mean())/2)))
    gate["passed"] = reference["passed"] and groups == c["groups"] and all(v["passed"] for v in gate["schedules"].values())
    summary = {"gate": gate, "reference_checks": reference,
               "array_axes": ["condition", "case", "schedule", "method", "group"],
               "orientation_extra_axis": "path within group", "orientation_missing": -2,
               "conditions": c["conditions"], "cases": c["observation_cases"], "schedules": cfg["schedules"],
               "detection_methods": c["detection_methods"], "orientation_methods": ORIENTATION,
               "estimands": ["simulated group rejection probability", "simulated path forward orientation credit"]}
    return {"detection.csv": _csv(detection), "paired.csv": _csv(paired), "orientation.csv": _csv(orientation),
            "summary.json": _json(summary), "gate.json": _json(gate),
            "REPORT.md": _report(cfg, detection, paired, orientation, summary)}


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(protocol, out, *, groups=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with threadpool_limits(limits=1):
        arrays = simulate(protocol, protocol.settings["synthetic"]["groups"] if groups is None else groups)
        texts = summarize(protocol, arrays)
    np.savez_compressed(out/"decisions.npz", **arrays)
    for name, contents in texts.items():
        (out/name).write_text(contents)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (out/"runtime.json").write_text(_json({"elapsed_seconds": time.monotonic()-start,
        "peak_process_rss_bytes": peak if sys.platform=="darwin" else peak*1024,
        "platform": sys.platform}))
    (out/"checksums.json").write_text(_json({name: _sha(out/name) for name in FILES}))
    return json.loads(texts["gate.json"])


def verify(out, protocol):
    out = Path(out)
    recorded = json.loads((out/"checksums.json").read_bytes())
    if recorded != {name: _sha(out/name) for name in FILES}:
        raise ValueError("evidence checksum mismatch")
    gate = json.loads((out/"gate.json").read_bytes())
    if gate["protocol_sha256"] != protocol.sha256:
        raise ValueError("protocol checksum mismatch")
    with threadpool_limits(limits=1):
        arrays = simulate(protocol, gate["groups_per_condition"])
        with np.load(out/"decisions.npz", allow_pickle=False) as archive:
            if set(archive) != set(arrays) or any(not np.array_equal(arrays[k], archive[k]) for k in arrays):
                raise ValueError("replayed decisions or path orientations differ")
        for name, expected in summarize(protocol, arrays).items():
            if expected != (out/name).read_text():
                raise ValueError(f"replayed {name} differs")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", default="protocols/phase_budget_v1.json", type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--output", type=Path)
    modes.add_argument("--verify", type=Path)
    args = parser.parse_args()
    protocol = read_protocol(args.protocol)
    if args.verify:
        verify(args.verify, protocol)
        print("Verified archive hashes and regenerated all group decisions, orientations, tables and gate.")
    else:
        print(_json(run(protocol, args.output)), end="")


if __name__ == "__main__":
    main()
