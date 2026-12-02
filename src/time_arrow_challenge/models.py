"""Graphs and local dynamic space-packing updates."""

from dataclasses import dataclass, field
from math import isfinite
from numbers import Integral, Real


@dataclass(frozen=True)
class Graph:
    """A simple undirected graph on vertices 0 through n-1."""

    n: int
    edges: tuple[tuple[int, int], ...]
    neighbors: tuple[tuple[int, ...], ...] = field(init=False)

    def __post_init__(self):
        if isinstance(self.n, bool) or not isinstance(self.n, Integral) or self.n < 1:
            raise ValueError("a graph must have a positive integer vertex count")
        adjacency = [set() for _ in range(self.n)]
        for left, right in self.edges:
            if any(
                isinstance(v, bool) or not isinstance(v, Integral) or not 0 <= v < self.n
                for v in (left, right)
            ):
                raise ValueError("edge endpoint outside graph")
            if left == right or right in adjacency[left]:
                raise ValueError("self-loops and repeated undirected edges are invalid")
            adjacency[left].add(int(right))
            adjacency[right].add(int(left))
        neighbors = tuple(tuple(sorted(row)) for row in adjacency)
        edges = tuple((v, u) for v, row in enumerate(neighbors) for u in row if v < u)
        object.__setattr__(self, "neighbors", neighbors)
        object.__setattr__(self, "edges", edges)


def validate_rates(graph: Graph, rates) -> tuple[Real, ...]:
    rates = tuple(rates)
    if len(rates) != graph.n or any(
        isinstance(rate, bool) or not isinstance(rate, Real) or not isfinite(rate) or rate <= 0
        for rate in rates
    ):
        raise ValueError("expected one finite, positive rate per vertex")
    return rates


def update_mask(state: int, vertex: int, neighbors: tuple[int, ...]) -> int:
    """Set vertex and clear its neighbors, using bit 0 for vertex 0."""
    neighbor_mask = sum(1 << neighbor for neighbor in neighbors)
    return (state & ~neighbor_mask) | (1 << vertex)


C4 = Graph(4, ((0, 1), (1, 2), (2, 3), (3, 0)))
C5 = Graph(5, tuple((v, (v + 1) % 5) for v in range(5)))
K23 = Graph(5, tuple((u, v) for u in (0, 1) for v in (2, 3, 4)))
P3 = Graph(3, ((0, 1), (1, 2)))


def benchmark_graphs() -> dict:
    return {
        "c4_unit": (C4, (1, 1, 1, 1)),
        "c5_unit": (C5, (1, 1, 1, 1, 1)),
        "k23_balanced": (K23, (2, 2, 1, 1, 1)),
        "p3_unit": (P3, (1, 1, 1)),
        "c4_unbalanced": (C4, (1, 2, 1, 2)),
    }


def neighborhood_rates(graph: Graph, rates) -> tuple:
    """Return each vertex's closed-neighborhood rate."""
    rates = validate_rates(graph, rates)
    return tuple(
        rates[v] + sum(rates[w] for w in neighbors)
        for v, neighbors in enumerate(graph.neighbors)
    )
