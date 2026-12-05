# Which labeled sites reveal time reversal?

For stationary dynamic space packing, two labeled sites suffice whenever a chosen sensor set can reveal time direction. The choice of sites matters even when the number of readings, their lag and the underlying graph are fixed.

## Proposition

Let each vertex $i$ of a finite simple undirected graph carry an independent Poisson clock of rate $\lambda_i>0$. A firing sets its own bit to one and its neighbors' bits to zero. Start in stationarity. Observe the full vector of labeled bits on a fixed set $S$, with the usual time reversal of a position-like bit. Write $a_i=\sum_{k\in N[i]}\lambda_k$ for the total rate in the closed neighborhood of $i$.

The observed path is irreversible if and only if $S$ contains at least one of the following pairs.

1. Two sites at distance exactly two in the **full graph**.
2. Adjacent sites $i,j$ with $a_i\ne a_j$.

In either case, the two selected bits read together at times $0,t$ distinguish the population law from its reverse at **every finite $t>0$**.

### Proof that either pair gives a witness

Write $X_i$ for site occupation and $L$ for the continuous-time generator. A vertex is on exactly when it has the newest firing in its closed neighborhood. Thus $p_i=E[X_i]=\lambda_i/a_i$ and $LX_i=\lambda_i-a_iX_i$. Conditional expectation at lag $t$ gives the identity

$$
\operatorname{Cov}(X_i(0),X_j(t))
=e^{-a_jt}\operatorname{Cov}(X_i(0),X_j(0)).
$$

Adjacent sites cannot both be on. Their equal-time covariance is $-p_i p_j$, which is nonzero. Unequal totals therefore give unequal covariances when time is reversed.

For a distance-two pair put $u=\lambda_i$, $v=\lambda_j$, $c=\sum_{k\in N[i]\cap N[j]}\lambda_k>0$, $b=a_i+a_j-c$, and $g=X_i X_j$. A firing at $i$ sets $g$ to $X_j$, a firing at $j$ sets it to $X_i$, and any other firing in the union of their neighborhoods clears $g$. Consequently

$$
Lg=uX_j+vX_i-bg,\qquad
E[g]=\frac{u p_j+v p_i}{b},\qquad
\operatorname{Cov}(X_i,X_j)=\frac{uvc}{a_i a_j b}>0.
$$

Unequal $a_i,a_j$ give a two-time covariance witness as before. If $a_i=a_j=a$, set $f=X_i$ and compare the expectation of the same three bits in the two directions,

$$
H(t)=E[g(0)f(t)]-E[f(0)g(t)].
$$

Here $b>a$, since $N[j]\setminus N[i]$ contains $j$ itself. The generator identities above imply that $E[f(t)\mid X(0)]$ is a linear combination of $1,e^{-at}$ and that $E[g(t)\mid X(0)]$ involves only $1,e^{-at},e^{-bt}$. The latter follows by integrating the scalar equation for $g$ forced by the two single-site means. At infinite lag the conditional means approach their stationary means, so the constant in $H$ cancels. Also $H(0)=0$, and stationarity gives

$$
H'(0)=E[gLf-fLg]=(b-a)E[g]-v p_i=-\frac{uvc}{ab}.
$$

It follows that $H(t)=-uvc(e^{-at}-e^{-bt})/[ab(b-a)]<0$ for every finite $t>0$. All these witnesses use coordinates available to the sensor. A time-reversible vector path would make each witness vanish.

### Proof of reversibility when both witnesses are absent

Every component of the graph induced on $S$ is a clique. Otherwise a shortest path between two nonadjacent vertices in one component has consecutive edges whose outer endpoints are nonadjacent in the full graph and at distance two. The unions of closed neighborhoods of different observed cliques are disjoint. A vertex in two of these unions would join sites from different cliques by an edge or a two-edge path. The whole stationary path of each clique is determined by the two-sided histories of its neighborhood clocks, which proves independence across cliques.

For one retained clique $C$, put $A=\sum_{j\in C}\lambda_j$. Its state is empty or a single winner. A firing at $j\in C$ installs $j$ from any state. When $i$ is installed, an outside clock erases it at total rate $a_i-A$. Equal totals on every edge of $C$ make this a common rate $e$ throughout the clique. Outside clocks may act on different subsets of $C$, but the currently installed winner completely determines the effect of every such firing. The clique vector is therefore a Markov chain. Between distinct states its jump rates are $q(x,j)=\lambda_j$ for $j\in C$, and $q(i,\varnothing)=e$ for $i\in C$. Stationary masses are

$$
\pi(j)=\frac{\lambda_j}{A+e},\qquad
\pi(\varnothing)=\frac{e}{A+e}.
$$

Each cross flux $\pi(x)q(x,y)$ equals $\pi(y)q(y,x)$. If $e=0$ the stationary support consists of exactly the single winners, including the permanent-on state of an isolated vertex. If $e>0$ the empty state also has positive mass. The independent product of these stationary reversible chains is reversible, as is the empty sensor. This proves the claimed equivalence.

## Independent finite-generator check

For each labeled graph on one through five vertices, the audit uses unit rates and $\lambda_i=i+1$, with zero-based labels, and tests every nonempty sensor set. Stationary backward ages of the clocks are independent exponentials. The audit enumerates all orders of these ages and assigns each the exact successive exponential-race probabilities. Applying each order from oldest firing to newest and projecting gives the stationary support and its rational masses. Separately, each vertex's clock is applied **directly to the retained bits** of each supported state. The audit checks closure, stationary flux conservation and equality of opposite fluxes exactly. These calculations use integer numerators under one common stationary denominator. They bypass the lagged matrix exponential and the sensor criterion. The empty set, unequal rational rates, disconnected graphs and a hidden common eraser have separate regression fixtures. [Implementation](../scripts/run_sensor_placement.py) · [Tests](../tests/test_sensor_placement.py)

Across **1,099 graphs, 2,198 rate assignments and 65,534 graph/rate/sensor cases, the criterion and projected detailed balance disagreed zero times**. The first figure counts labeled graphs, including disconnected ones. [Counts by order and rate assignment](../results/sensor_placement/exhaustive.json)

## Two sensors and finite measurement budgets

An episode contains independent stationary initialization and two reads of both selected bits separated by a fixed lag. For each sensor set the reference generator gives the projected two-snapshot probability table $F$. The table below reports its distance $\tfrac12\sum|F-F^\top|$ and its natural-log divergence to $S=(F+F^\top)/2$. The alternative draws independent episodes from $F$. The null draws independent episodes from $S$, preserving every unordered transition frequency in population. Monte Carlo rejections below estimate the probability of detection under these two specified sampling laws.

The test conditions on the observed count $n_{xy}$ of every unordered transition between distinct observed states. Under a symmetric episode law, the number oriented from $x$ to $y$ is independently $\mathrm{Binomial}(n_{xy},1/2)$ for each such pair. The Bowker statistic sums the squared directional imbalance divided by $n_{xy}$ over positive totals. Draw 999 new sets of orientations per dataset. The p-value is one plus the number with statistic at least as large as observed, divided by 1,000. Integer common denominators preserve exact ties. The nominal size is 5%. Sparse conditional distributions can be conservative. Each operating point has 1,000 independently generated datasets per law. The CSV gives pointwise 95% Wilson intervals for those rejection probabilities.

At the reference lag $\log(4/3)$, the opposite and adjacent choices on the unit square have forward/reverse TV 0.10546875 and zero. Adjacent sites on the unit three-vertex path have TV 0.0703125. Rejection counts in each column use 1,000 datasets. Each cell gives the packing count followed by its independently measured null count.

| Graph | Sites | TV | KL (nats/episode) | 128 episodes, packing / null | 512 episodes, packing / null |
|---|---|---:|---:|---:|---:|
| Unit four-cycle | 0, 1 | 0 | 0 | 63 / 52 | 49 / 57 |
| Unit four-cycle | 0, 2 | 0.105469 | 0.020655 | 335 / 50 | 949 / 46 |
| Unit three-vertex path | 0, 1 | 0.070313 | 0.010579 | 238 / 37 | 774 / 42 |
| Unit five-cycle | 0, 2 | 0.036914 | 0.002625 | 74 / 53 | 178 / 42 |
| Balanced $K_{2,3}$ | 0, 1 | 0.106787 | 0.012595 | 208 / 54 | 775 / 51 |
| Balanced $K_{2,3}$ | 0, 2 | 0 | 0 | 43 / 74 | 49 / 50 |
| Unbalanced four-cycle | 0, 2 | 0.047461 | 0.006655 | 108 / 44 | 468 / 43 |

The full table contains **35 labeled two-site choices, 105 population tables and 210 budget comparisons** across five graphs. It includes all ties and zeros, both laws and rejection-rate ranks. At lag 2 even the largest measured packing rejection count was only 64/1,000. It occurred on a reversible sensor whose true power equals its true size. Maximizing a noisy measured rank can select a blind pair. Across all operating points the independent null counts ranged from 1 to 74/1,000. The individual Wilson intervals have pointwise coverage and the extrema were selected from 210 comparisons. [Population distances, simulated rates and intervals by pair](../results/sensor_placement/pairs.csv)

## Origin and scope

The weighted graph walk of Athanasiadis and Diaconis selects a vertex and orients each incident edge toward it. Its sink set updates by installing the selected vertex and removing its neighbors. This yields the packing dynamics after Poissonizing the discrete selections with weights proportional to the vertex rates. At stationarity isolated vertices are always lit. The paper derives a weighted permutation law for edge orientations. Dandekar and Krapivsky give stationary local-maxima and permutation formulas for graph packing. The supplied research note develops two-time cubic asymmetries. The proposition here characterizes the path observed by a fixed labeled subset in that model. Historical priority remains unresolved. [Athanasiadis & Diaconis, §§4 and 5.A](https://arxiv.org/pdf/0912.1686#page=20) · [Dandekar & Krapivsky, Appendix D](https://arxiv.org/pdf/2306.14358#page=19) · [Research note attribution](../THIRD_PARTY_NOTICES.md)

## Replay

From the repository root in the pinned environment, regenerate into a fresh output directory or verify the included results. The verifier regenerates the entire graph and power study, checks both CSV and JSON files, and compares every element of the saved count tables and conditional tails.

```sh
PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_exact.py tests/test_sensor_placement.py
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.run_sensor_placement --output NEW_SENSOR_RESULTS
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.run_sensor_placement --verify results/sensor_placement
```

The archive holds one four-by-four sufficient count table and one inclusive conditional extreme count per replicate. Its keys identify graph, lag, labeled sites, episode budget and law. Each count table uses rows for the first snapshot and columns for the second snapshot in bit order 00, 01, 10, 11. The protocol records the exact seed namespaces for both episode counts and conditional tests. [Protocol and array naming](../results/sensor_placement/protocol.json) · [Compressed replicate evidence](../results/sensor_placement/replicates.npz)
