"""Run or audit the independent binary-word detectability study."""

import argparse
import json
from itertools import product
from math import ceil, exp, expm1, log, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
from scipy.linalg import expm
from scipy.special import rel_entr
from scipy.stats import binom

from time_arrow_challenge.exact import full_generator, stationary_rational
from time_arrow_challenge.models import Graph
from time_arrow_challenge.report import wilson
from time_arrow_challenge.tests_of_reversal import at_least_as_extreme


SEED = 726442026
REPLICATES = 1000
DRAWS = 999
ALPHA = .05
LAG = .15
METHODS = ("bowker_2", "bowker_3", "bowker_4", "word_tv_4", "fixed_sign_4")
EPISODES = {"c7": 2048, "six_phase": 128}
ORIENTATIONS = ("forward", "symmetric")
SIGN_PAIRS = {"c7": (0b0101, 0b1010), "six_phase": (0b1101, 0b1011)}
EVIDENCE = "counts_scores_decisions.npz"
SUMMARY = "summary.json"
C7 = Graph(7, tuple((v, (v + 1) % 7) for v in range(7)))


def c7_models():
    """Return the recurrent CTMC and its dihedral quotient in order A, B, C, D."""
    rates = (1,) * C7.n
    all_states, full_q = full_generator(C7, rates)
    states = all_states[1:]
    full_q = full_q[1:, 1:]
    full_pi = np.array(stationary_rational(C7, rates)[1:], dtype=float)
    full_bits = np.array([s.bit_count() == 2 for s in states], dtype=int)

    reduced_q = np.array([[-4, 2, 2, 0], [1, -5, 2, 2], [0, 2, -3, 1], [0, 0, 2, -2]])
    reduced_pi = np.array([2, 8, 18, 17]) / 45
    reduced_bits = np.array([0, 1, 1, 0])
    membership = np.zeros((len(states), 4), dtype=int)
    for orbit, sites in enumerate(((0,), (0, 2), (0, 3), (0, 2, 4))):
        images = {sum(1 << ((shift + sign * v) % 7) for v in sites)
                  for shift in range(7) for sign in (-1, 1)}
        membership[:, orbit] = [state in images for state in states]
    if (len(states) != 28 or not np.all(membership.sum(axis=0) == 7)
            or not np.all(membership.sum(axis=1) == 1)
            or not np.array_equal(full_q @ membership, membership @ reduced_q)
            or not np.array_equal(membership @ reduced_bits, full_bits)):
        raise ArithmeticError("the four orbit classes do not lump the full C7 generator and readout")
    np.testing.assert_allclose(full_pi @ full_q, 0, atol=1e-14, rtol=0)
    np.testing.assert_allclose(full_pi @ membership, reduced_pi, atol=1e-14, rtol=0)
    return states, (full_q, full_pi, full_bits), (reduced_q, reduced_pi, reduced_bits), membership


def word_law(pi, readout, transitions):
    """Probabilities of binary words in lexical order for successive transition matrices."""
    masses = pi[None, :] * (readout[None, :] == np.arange(2)[:, None])
    for transition in transitions:
        propagated = masses @ transition
        masses = (propagated[:, None, :] * (readout == np.arange(2)[:, None])).reshape(-1, len(pi))
    law = masses.sum(axis=1)
    if np.any(law < 0) or not np.isclose(law.sum(), 1, atol=1e-14, rtol=0):
        raise ArithmeticError("invalid word law")
    return law


def c7_word_law(model, gaps):
    q, pi, bits = model
    return word_law(pi, bits, (expm(q * gap) for gap in gaps))


def c7_alternating_contrast(t):
    return -(4 / 45) * exp(-11 * t) * (-expm1(-t)) * (-expm1(-2 * t)) * (-expm1(-3 * t))


def c7_three_frame_contrast(a, b):
    """The probability of 111 with gaps a,b minus its probability with gaps b,a."""
    x, y = exp(-a), exp(-b)
    return -(4 / 45) * (x * y)**3 * (y - x) * (-expm1(-a)) * (-expm1(-b)) * (x + y + x * y)


def positive_control():
    transition = np.zeros((6, 6))
    phases = np.arange(6)
    transition[phases, (phases + 1) % 6] = .9
    transition[phases, (phases - 1) % 6] = .1
    pi = np.full(6, 1 / 6)
    bits = np.array([0, 0, 1, 0, 1, 1])
    return transition, pi, bits, word_law(pi, bits, [transition] * 3)


def reverse_indices(length):
    return np.array([int(f"{word:0{length}b}"[::-1], 2) for word in range(2**length)])


REVERSALS = {length: reverse_indices(length) for length in (2, 3, 4)}


def sign_power_bounds(n, first, second, *, tail_tolerance=1e-13):
    """Sum the two-sided sign power over the informative episode count.

    The omitted outer-binomial mass bounds the truncation error. Probabilities
    inside the sum and the omitted mass are evaluated in floating point.
    """
    q = first + second
    if not q:
        return 0., 0.
    outer = binom(n, q)
    low = int(outer.ppf(tail_tolerance / 4))
    high = int(outer.isf(tail_tolerance / 4))
    mass = float(outer.cdf(low - 1) + outer.sf(high))
    if mass > tail_tolerance:
        raise ArithmeticError("outer binomial truncation exceeds tolerance")
    k = np.arange(low, high + 1)
    cutoff = binom.ppf(ALPHA / 2, k, .5).astype(int)
    cutoff -= binom.cdf(cutoff, k, .5) > ALPHA / 2
    r = first / q
    conditional_power = binom.cdf(cutoff, k, r) + binom.sf(k - cutoff - 1, k, r)
    lower = float(outer.pmf(k) @ conditional_power)
    return lower, min(1., lower + mass)


def analytic_cases():
    states, full, reduced, membership = c7_models()
    schedules = {
        "equally_spaced_four": [LAG] * 3,
        "early_middle_three": [LAG, 2 * LAG],
        "late_middle_three": [2 * LAG, LAG],
        "centered_middle_three": [1.5 * LAG] * 2,
    }
    laws = {}
    for name, gaps in schedules.items():
        law = c7_word_law(full, gaps)
        np.testing.assert_allclose(law, c7_word_law(reduced, gaps), atol=1e-14, rtol=0)
        laws[name] = law
    p = laws["equally_spaced_four"]
    alternating = p[0b0101] - p[0b1010]
    early = laws["early_middle_three"][0b111]
    late = laws["late_middle_three"][0b111]
    np.testing.assert_allclose(alternating, c7_alternating_contrast(LAG), atol=1e-14, rtol=0)
    np.testing.assert_allclose(early - late, c7_three_frame_contrast(LAG, 2 * LAG), atol=1e-14, rtol=0)
    np.testing.assert_allclose(late - early, alternating, atol=1e-14, rtol=0)
    centered = laws["centered_middle_three"]
    np.testing.assert_allclose(centered, centered[REVERSALS[3]], atol=1e-14, rtol=0)

    transition, pi, bits, control = positive_control()
    np.testing.assert_allclose(pi @ transition, pi, atol=1e-14, rtol=0)
    cases = {"c7": {"state_masks": list(states), "generator": full[0].tolist(),
                    "stationary": full[1].tolist(), "readout": full[2].tolist(),
                    "orbit_membership": membership.tolist(), "orbit_generator": reduced[0].tolist(),
                    "orbit_stationary": reduced[1].tolist(), "orbit_readout": reduced[2].tolist(),
                    "schedule_gaps": schedules, "word_laws": {key: law.tolist() for key, law in laws.items()},
                    "alternating_contrast": float(alternating), "early_minus_late_111": float(early - late)},
             "six_phase": {"transition": transition.tolist(), "stationary": pi.tolist(), "readout": bits.tolist()}}
    for name, law in (("c7", p), ("six_phase", control)):
        symmetric = (law + law[REVERSALS[4]]) / 2
        kl = float(rel_entr(law, symmetric).sum())
        target = .8 * log(.8 / ALPHA) + .2 * log(.2 / (1 - ALPHA))
        n = EPISODES[name]
        first, second = law[list(SIGN_PAIRS[name])]
        budgets = (n, 1_000_000, 2_000_000, 5_000_000) if name == "c7" else (n,)
        for length in (2, 3):
            prefix = law.reshape(2**length, -1).sum(axis=1)
            np.testing.assert_allclose(prefix, prefix[REVERSALS[length]], atol=1e-14, rtol=0)
        cases[name].update({
            "episodes_per_dataset": n,
            "word_law": law.tolist(),
            "symmetric_law": symmetric.tolist(),
            "sign_pair": [f"{index:04b}" for index in SIGN_PAIRS[name]],
            "sign_pair_probability": float(first + second),
            "conditional_probability_of_first_word": float(first / (first + second)),
            "kl_per_word_nats": kl,
            "pinsker_power_cap": min(1., ALPHA + sqrt(n * kl / 2)),
            "necessary_episodes_for_power_80": ceil(target / kl),
            "sign_power_interval": {str(budget): list(sign_power_bounds(budget, first, second)) for budget in budgets},
            "sign_null_size_interval": list(sign_power_bounds(n, (first + second) / 2, (first + second) / 2)),
        })
    return cases


def score_dataset(counts, fixed_pair, draws, seeds):
    scores = np.empty(len(METHODS))
    pvalues = np.empty_like(scores)
    for length, seed in zip((2, 3, 4), seeds, strict=True):
        prefix = counts.reshape(2**length, -1).sum(axis=1)
        reverse = REVERSALS[length]
        left = np.flatnonzero(np.arange(2**length) < reverse)
        right = reverse[left]
        totals = prefix[left] + prefix[right]
        present = totals > 0
        totals = totals[present]
        delta = (prefix[left] - prefix[right])[present]
        splits = np.random.default_rng(seed).binomial(totals, .5, size=(draws, len(totals)))
        simulated = 2 * splits - totals
        # Bowker and TV use the same whole-word reversal draws at length four.
        observed_bowker = (delta**2 / totals).sum()
        simulated_bowker = (simulated**2 / totals).sum(axis=1)
        scores[length - 2] = observed_bowker
        pvalues[length - 2] = (1 + at_least_as_extreme(simulated_bowker, observed_bowker).sum()) / (draws + 1)
        if length == 4:
            observed_tv_numerator = np.abs(delta).sum()
            simulated_tv_numerator = np.abs(simulated).sum(axis=1)
            scores[3] = observed_tv_numerator / prefix.sum()
            pvalues[3] = (1 + (simulated_tv_numerator >= observed_tv_numerator).sum()) / (draws + 1)
    first, second = (int(counts[i]) for i in fixed_pair)
    scores[4] = abs(first - second)
    pvalues[4] = np.clip(2 * binom.cdf(min(first, second), first + second, .5), np.nextafter(0., 1.), 1.)
    return scores, pvalues


def _count_tables(cases, replicates, seed):
    counts = {}
    for i, (name, case) in enumerate(cases.items()):
        for j, (orientation, law) in enumerate(zip(ORIENTATIONS, ("word_law", "symmetric_law"), strict=True)):
            stream = np.random.SeedSequence(seed, spawn_key=(i, j, 0))
            counts[f"{name}_{orientation}_counts"] = np.random.default_rng(stream).multinomial(
                EPISODES[name], case[law], size=replicates)
    return counts


def analyze(counts, cases, *, replicates, seed, draws):
    evidence = {}
    summary = {
        "master_seed": seed,
        "bit_generator": "PCG64",
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "model_order": list(EPISODES),
        "law_order": list(ORIENTATIONS),
        "observation_spawn_key": ["model_index", "law_index", 0],
        "calibration_spawn_key": ["model_index", "law_index", 1, "dataset_index", "prefix_length"],
        "conditional_draws": draws,
        "cutoff": ALPHA,
        "methods": list(METHODS),
        "four_word_order": ["".join(bits) for bits in product("01", repeat=4)],
        "models": cases,
        "rates": {},
    }
    expected = {f"{name}_{law}_counts" for name in EPISODES for law in ORIENTATIONS}
    if counts.keys() != expected:
        raise ValueError("unexpected saved count tables")
    for i, name in enumerate(EPISODES):
        summary["rates"][name] = rates = {}
        for j, orientation in enumerate(ORIENTATIONS):
            key = f"{name}_{orientation}"
            tables = counts[f"{key}_counts"]
            if (tables.shape != (replicates, 16) or tables.dtype.kind not in "iu" or (tables < 0).any()
                    or not (tables.sum(axis=1) == EPISODES[name]).all()):
                raise ValueError(f"incorrect shape, dtype, or episode totals for {key}")
            scores, pvalues = np.empty((2, replicates, len(METHODS)))
            for k, table in enumerate(tables):
                seeds = [np.random.SeedSequence(seed, spawn_key=(i, j, 1, k, length)) for length in (2, 3, 4)]
                scores[k], pvalues[k] = score_dataset(table.astype(np.int64), SIGN_PAIRS[name], draws, seeds)
            rejections = pvalues <= ALPHA
            evidence[f"{key}_scores"] = scores
            evidence[f"{key}_pvalues"] = pvalues
            evidence[f"{key}_rejections"] = rejections
            rates[orientation] = {
                method: {"rejections": int(k), "replicates": replicates,
                         "rate": int(k) / replicates, "interval_95": list(wilson(int(k), replicates))}
                for method, k in zip(METHODS, rejections.sum(axis=0), strict=True)
            }
    control = summary["rates"]["six_phase"]
    summary["positive_control_confirmed"] = (control["forward"]["fixed_sign_4"]["interval_95"][0] >= .8
                                             and control["symmetric"]["fixed_sign_4"]["rate"] <= .08)
    return summary, evidence


def generate(directory, *, replicates=REPLICATES, seed=SEED, draws=DRAWS):
    directory = directory.absolute()
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(f"output already exists: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="word-frontier-", dir=directory.parent) as temp:
        stage = Path(temp) / "completed"
        stage.mkdir()
        cases = analytic_cases()
        counts = _count_tables(cases, replicates, seed)
        summary, evidence = analyze(counts, cases, replicates=replicates, seed=seed, draws=draws)
        np.savez_compressed(stage / EVIDENCE, **counts, **evidence)
        (stage / SUMMARY).write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        stage.rename(directory)
    print(f"Evidence written to {directory}")


def verify(directory, *, replicates=REPLICATES, seed=SEED, draws=DRAWS):
    with np.load(directory / EVIDENCE, allow_pickle=False) as archive:
        if len(archive.files) != len(set(archive.files)):
            raise ValueError("duplicate keys in saved evidence")
        saved = {key: archive[key] for key in archive.files}
    counts = {key: value for key, value in saved.items() if key.endswith("_counts")}
    cases = analytic_cases()
    regenerated = _count_tables(cases, replicates, seed)
    if (counts.keys() != regenerated.keys()
            or any(counts[key].dtype != value.dtype or not np.array_equal(counts[key], value)
                   for key, value in regenerated.items())):
        raise ValueError("saved count tables do not reproduce from the observation seed")
    summary, evidence = analyze(counts, cases, replicates=replicates, seed=seed, draws=draws)
    if saved.keys() != counts.keys() | evidence.keys():
        raise ValueError("unexpected saved scores, p-values, or decisions")
    if any(saved[key].dtype != value.dtype or not np.array_equal(saved[key], value) for key, value in evidence.items()):
        raise ValueError("saved scores, p-values, or decisions do not reproduce")
    saved_summary = json.loads((directory / SUMMARY).read_text())
    if json.dumps(saved_summary, sort_keys=True) != json.dumps(summary, sort_keys=True, allow_nan=False):
        raise ValueError("saved summary does not reproduce")
    print(f"Verified {len(counts) * replicates:,} independent datasets and their scores, decisions, and summary")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="write evidence to a new directory")
    mode.add_argument("--verify", type=Path, help="replay an existing study directory")
    args = parser.parse_args()
    if args.output is not None:
        try:
            generate(args.output)
        except FileExistsError as error:
            parser.error(str(error))
    else:
        verify(args.verify)


if __name__ == "__main__":
    main()
