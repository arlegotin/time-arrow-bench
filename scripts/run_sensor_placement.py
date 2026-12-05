"""Exact sensor reversibility and conditional Bowker power for independent pairs."""

import argparse
import csv
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations
import json
from math import lcm, log
from numbers import Integral, Rational, Real
from pathlib import Path
import tempfile

import numpy as np
from scipy.stats import norm

from time_arrow_challenge.exact import exact_joint, joint_kl, pair_projection, project_table
from time_arrow_challenge.models import Graph, benchmark_graphs, neighborhood_rates, validate_rates


LAGS = (.02, log(4 / 3), 2.)
EPISODES = (128, 512)
REPETITIONS = 1000
DRAWS = 999
ROOT = (20261205, 2)


def _sites(graph, sites):
    sites = tuple(sites)
    if any(isinstance(v, bool) or not isinstance(v, Integral) or not 0 <= v < graph.n for v in sites):
        raise ValueError("sensor sites must be vertex labels of the graph")
    return tuple(sorted(set(sites)))


def _exact_rate(rate):
    if isinstance(rate, bool) or not isinstance(rate, Real):
        raise ValueError("expected a real, finite, positive clock rate")
    if isinstance(rate, Integral):
        return int(rate)
    if isinstance(rate, Rational):
        return Fraction(int(rate.numerator), int(rate.denominator))
    try:
        numerator, denominator = rate.as_integer_ratio()
    except (AttributeError, OverflowError, ValueError) as error:
        raise ValueError("expected a finite rate with an exact integer ratio") from error
    return Fraction(numerator, denominator)


def sensor_witness(graph, rates, sites):
    """Return the lexicographically first witness, giving distance two priority."""
    sites = _sites(graph, sites)
    # Represent each supplied rate exactly before summing its neighborhood.
    rates = tuple(_exact_rate(r) for r in rates)
    scale = max(map(abs, rates), default=0)
    if scale >= 2**1023:
        # The existing finite-rate validator uses a binary64 conversion.
        # Common rational scaling preserves every comparison, even here.
        rates = tuple(Fraction(r) / scale for r in rates)
    totals = neighborhood_rates(graph, rates)
    unequal = None
    for i, j in combinations(sites, 2):
        if j in graph.neighbors[i]:
            if totals[i] != totals[j] and unequal is None:
                unequal = (i, j)
        elif set(graph.neighbors[i]).intersection(graph.neighbors[j]):
            return "distance_two", (i, j)
    return ("unequal_total_edge", unequal) if unequal else ("reversible", ())


@lru_cache(maxsize=24)
def _stationary_orders(rates):
    # Independent exponential backward ages. Enumerate newest first by competing
    # risks, then apply those last clock events to the empty state oldest first.
    weights = []
    for order in permutations(range(len(rates))):
        remaining, weight = sum(rates), Fraction(1)
        for v in order:
            weight *= rates[v] / remaining
            remaining -= rates[v]
        weights.append((order[::-1], weight))
    denominator = lcm(*(w.denominator for _, w in weights))
    return [(order, int(w * denominator)) for order, w in weights], denominator


def _stationary_masses(graph, rates):
    if graph.n > 5:
        raise ValueError("the clock-order audit enumerates at most five vertices")
    rates = tuple(Fraction(r) for r in validate_rates(graph, rates))
    orders, denominator = _stationary_orders(rates)
    clear = [~sum(1 << j for j in neighbors) for neighbors in graph.neighbors]
    masses = Counter()
    for order, weight in orders:
        state = 0
        for v in order:
            state = (state & clear[v]) | (1 << v)
        masses[state] += weight
    if sum(masses.values()) != denominator:
        raise ArithmeticError("clock orders lost stationary mass")
    return masses, denominator


def _projected_dynamics(graph, rates, observed, full_mass):
    masses = Counter()
    for state, weight in full_mass.items():
        masses[state & observed] += weight
    flux = Counter()
    for v, neighbors in enumerate(graph.neighbors):
        # A firing first erases *retained* neighbors, then sets its own bit
        # only if the clock belongs to the sensor set.
        add = (1 << v) & observed
        clear = ~sum((1 << j) & observed for j in neighbors)
        for state, mass in masses.items():
            dest = (state & clear) | add
            if dest != state:
                if dest not in masses:
                    raise ArithmeticError("projected support is not closed")
                flux[state, dest] += mass * rates[v]
    residual = Counter()
    for (x, y), flow in flux.items():
        residual[x] -= flow
        residual[y] += flow
    if any(residual.values()):
        raise ArithmeticError("clock-order masses are not stationary for projected dynamics")
    return masses, flux


def projected_fluxes(graph, rates, sites):
    """Stationary law and off-diagonal generator fluxes on original bit labels."""
    sites = _sites(graph, sites)
    rates = tuple(Fraction(r) for r in validate_rates(graph, rates))
    full, denominator = _stationary_masses(graph, rates)
    masses, flux = _projected_dynamics(graph, rates, sum(1 << v for v in sites), full)
    return ({s: Fraction(w, denominator) for s, w in masses.items()},
            {edge: w / denominator for edge, w in flux.items()})


def exhaustive(max_n=5):
    rows, disagreements = [], []
    for n in range(1, max_n + 1):
        possible = tuple(combinations(range(n), 2))
        for label, rates in (("unit", (1,) * n), ("index_plus_one", tuple(range(1, n + 1)))):
            counts = dict.fromkeys(("reversible", "distance_two", "unequal_total_edge"), 0)
            for edge_mask in range(1 << len(possible)):
                graph = Graph(n, tuple(e for k, e in enumerate(possible) if edge_mask & (1 << k)))
                full, _ = _stationary_masses(graph, rates)
                for observed in range(1, 1 << n):
                    sites = tuple(v for v in range(n) if observed & (1 << v))
                    kind, _ = sensor_witness(graph, rates, sites)
                    _, flux = _projected_dynamics(graph, rates, observed, full)
                    imbalanced = next(((x, y) for (x, y), f in flux.items() if f != flux[y, x]), None)
                    counts[kind] += 1
                    if (kind == "reversible") != (imbalanced is None):
                        disagreements.append(dict(n=n, edges=graph.edges, rates=rates, sites=sites,
                                                  witness=kind, unbalanced_edge=imbalanced))
            rows.append(dict(n=n, rates=label, graphs=1 << len(possible), cases=sum(counts.values()), **counts))
    return dict(by_order_and_rates=rows, disagreements=disagreements)


def sensor_tables(graph, rates, lag):
    """Joint probability, forward/reverse TV, and KL to the pair-symmetrized null."""
    states, _, _, joint = exact_joint(graph, rates, lag)
    result = {}
    for u, v in combinations(range(graph.n), 2):
        table = project_table(states, joint, ((0, u), (0, v), (1, u), (1, v))).reshape(4, 4)
        _, _, distance = pair_projection(states, joint, u, v)
        kl = joint_kl(table, (table + table.T) / 2)
        if sensor_witness(graph, rates, (u, v))[0] == "reversible":
            if distance > 1e-12 or kl > 1e-12:
                raise ArithmeticError("a reversible sensor has asymmetric lagged mass")
            distance, kl = 0., 0.
        result[u, v] = table, distance, kl
    return result


def conditional_bowker(tables, rng, draws=DRAWS):
    """Count inclusive conditional extremes for each independent 4 by 4 pair table."""
    tables = np.asarray(tables)
    if (tables.ndim != 3 or tables.shape[1:] != (4, 4) or tables.dtype.kind not in "iu"
            or np.any(tables < 0) or not isinstance(draws, Integral) or draws < 1):
        raise ValueError("need integer four-state count tables and positive conditional draw count")
    rows, cols = np.triu_indices(4, 1)
    fwd = tables[:, rows, cols].astype(np.int64)
    rev = tables[:, cols, rows].astype(np.int64)
    totals = fwd + rev
    if np.any(totals.sum(axis=1) > 512):
        raise ValueError("integer comparison is validated up to 512 off-diagonal episodes")
    # Multiply all Bowker terms by a common denominator for this replicate.
    # The denominator is bounded by (512/6)^6 and the score by 512 times that.
    divisors = np.maximum(1, totals)
    weights = np.lcm.reduce(divisors, axis=1)[:, None] // divisors
    observed = ((fwd - rev)**2 * weights).sum(axis=1)
    extreme = np.empty(len(tables), dtype=int)
    for start in range(0, len(tables), 32):
        chunk = slice(start, start + 32)
        null = np.zeros((len(totals[chunk]), draws), dtype=np.int64)
        for k in range(totals.shape[1]):
            sizes = totals[chunk, k, None]
            if sizes.any():
                oriented = 2 * rng.binomial(sizes, .5, null.shape) - sizes
                null += oriented**2 * weights[chunk, k, None]
        extreme[chunk] = (null >= observed[chunk, None]).sum(axis=1)
    return extreme


def _wilson(k, n):
    z = norm.ppf(.975)
    p = k / n
    center = (p + z*z / (2*n)) / (1 + z*z/n)
    delta = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return max(0., center-delta), min(1., center+delta)


def _operating_point(table, coordinates, n, arrays):
    stats = {}
    for index, (law, p) in enumerate((("packing", table), ("sym", (table + table.T) / 2))):
        cell = (*ROOT, *coordinates, n, index)
        counts_rng = np.random.default_rng([*cell, 0])
        null_rng = np.random.default_rng([*cell, 1])
        counts = counts_rng.multinomial(n, p.ravel(), size=REPETITIONS).reshape(-1, 4, 4)
        extremes = conditional_bowker(counts, null_rng)
        # Exact inclusive p=(1+extremes)/1000 <= .05.
        rejected = int(np.count_nonzero(20 * (1 + extremes) <= (DRAWS + 1)))
        lo, hi = _wilson(rejected, REPETITIONS)
        stats.update({f"{law}_rejected": rejected, f"{law}_rate": rejected / REPETITIONS,
                      f"{law}_wilson95_low": lo, f"{law}_wilson95_high": hi})
        key = "_".join(map(str, (*coordinates, n, index)))
        arrays["counts_" + key] = counts.astype(np.uint16)
        arrays["extremes_" + key] = extremes.astype(np.uint16)
    return stats


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def run(directory):
    directory = Path(directory)
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise FileExistsError(f"existing output at {directory}; choose --verify to replay it")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        staging = Path(tmp) / "study"
        staging.mkdir()
        audit = exhaustive()
        _write_json(staging / "exhaustive.json", audit)
        if not audit["disagreements"]:
            _write_power_study(staging)
        staging.replace(directory)
    if audit["disagreements"]:
        raise ArithmeticError("counterexample saved to exhaustive.json; stopped before power study")


def _write_power_study(directory):
    rows, arrays = [], {}
    graphs = benchmark_graphs()
    references = {("c4_unit", 0, 1): 0., ("c4_unit", 0, 2): .10546875,
                  ("p3_unit", 0, 1): .0703125}
    for graph_id, (name, (graph, rates)) in enumerate(graphs.items()):
        for lag_id, lag in enumerate(LAGS):
            tables = sensor_tables(graph, rates, lag)
            for (u, v), (table, tv, kl) in tables.items():
                reference = references.get((name, u, v))
                if lag_id == 1 and reference is not None and abs(tv - reference) > 1e-12:
                    raise ArithmeticError("reference TV changed")
                # Competition ranking within graph and lag, retaining symmetry
                # ties at 14 decimal places in nats.
                rank = 1 + sum(round(other[2], 14) > round(kl, 14) for other in tables.values())
                kind = sensor_witness(graph, rates, (u, v))[0]
                for n in EPISODES:
                    stats = _operating_point(table, (graph_id, lag_id, u, v), n, arrays)
                    rows.append(dict(graph=name, u=u, v=v, witness=kind, lag=lag,
                                     episodes=n, repetitions=REPETITIONS, draws=DRAWS,
                                     tv_forward_reverse=tv, kl_nats_per_episode=kl,
                                     kl_rank=rank, **stats))
    for row in rows:
        cohort = [r for r in rows if (r["graph"], r["lag"], r["episodes"]) ==
                  (row["graph"], row["lag"], row["episodes"])]
        row["packing_rejection_rate_rank"] = 1 + sum(r["packing_rejected"] > row["packing_rejected"]
                                                     for r in cohort)
    with (directory / "pairs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(directory / "replicates.npz", **arrays)
    _write_json(directory / "protocol.json", dict(
        graphs=list(graphs), lags=LAGS, episodes=EPISODES, repetitions=REPETITIONS, conditional_draws=DRAWS,
        alpha=.05, seed_root=ROOT,
        seed_components=["root0", "root1", "graph_index", "lag_index", "u", "v", "episodes",
                         "law: 0=packing, 1=sym", "purpose: 0=counts, 1=conditional_draws"],
        arrays="counts_<graph_index>_<lag_index>_<u>_<v>_<episodes>_<law>; extremes_ uses identical suffix",
        snapshot_order=["00", "01", "10", "11"],
        estimands=["population forward/reverse TV", "population KL to pair-symmetrized null (nats/episode)",
                   "rejection probability for independent packing pairs and independent symmetrized null pairs"],
        interval="pointwise Wilson 95%, independent datasets within each operating point",
    ))


def verify(directory):
    directory = Path(directory)
    with tempfile.TemporaryDirectory() as tmp:
        other = Path(tmp)
        run(other)
        for name in ("exhaustive.json", "protocol.json", "pairs.csv"):
            if (directory / name).read_bytes() != (other / name).read_bytes():
                raise ValueError(f"{name} differs from replay")
        with np.load(directory / "replicates.npz") as original, np.load(other / "replicates.npz") as replay:
            if original.files != replay.files or any(
                not np.array_equal(original[k], replay[k]) for k in original.files
            ):
                raise ValueError("saved replicate tables or conditional p-values differ from replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--output", type=Path)
    target.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        verify(args.verify)
        print("Verified graph checks, rankings, all replicate tables and conditional tails.")
    else:
        run(args.output)
        print(f"Wrote graph checks, rankings and replicate evidence to {args.output}")


if __name__ == "__main__":
    main()
