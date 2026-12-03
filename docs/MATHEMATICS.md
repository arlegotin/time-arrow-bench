# The four-site calculation

Time Arrow Bench uses a stationary process whose true direction is known. This note derives the claims for the unit-rate square, including the two different ways an observation can lose the arrow of time. The neighbor-erasure model comes from Dandekar and Krapivsky’s dynamic space packing. The overlap statistic was motivated by a supplied unpublished note. [Prior work and attribution](../THIRD_PARTY_NOTICES.md)

## The six-state process and its reversible control

Number the sites $0,1,2,3$ around the square. Independent rate-one Poisson clocks turn their own site on and both neighbors off. In stationarity the possible lit sets, in order, are `{0}`, `{1}`, `{2}`, `{3}`, `{0,2}`, and `{1,3}`. A transition that leaves the state the same contributes no off-diagonal rate. The row generator is

$$
Q=\begin{pmatrix}
-3&1&0&1&1&0\\
1&-3&1&0&0&1\\
0&1&-3&1&1&0\\
1&0&1&-3&0&1\\
0&1&0&1&-2&0\\
1&0&1&0&0&-2
\end{pmatrix}.
$$

Its column sums are zero and the six states communicate. The stationary law is uniform, $\pi=(1/6,\ldots,1/6)$. The jump from `{0,2}` to `{1}` has rate 1. Its reverse has rate 0. Since the stationary masses of both states are positive, this violates detailed balance.

The comparison process redraws a uniform state at rate 3, independently of its past at each redraw. Write $\Pi$ for the matrix with every row equal to $\pi$ and $I$ for the identity matrix. Its generator is $Q_0=3(\Pi-I)$ and its lag-$t$ transition matrix is $P_0(t)=e^{-3t}I+(1-e^{-3t})\Pi$. It is reversible and shares the same distribution of individual snapshots.

## Counting gives the same entire record

In the packing process, every singleton jumps to a pair at total rate 1. Every pair jumps to a singleton at total rate 2. In the redraw process a third of redraws give a pair and two thirds give a singleton, giving the same rates. Because the rates between count classes are constant within each class, the count is itself a Markov chain under both processes. In order $1,2$ its generator is

$$
Q_{\mathrm{count}}=\begin{pmatrix}-1&1\\2&-2\end{pmatrix}.
$$

Both counts start with probabilities $(2/3,1/3)$. Therefore the two count records have the same joint law at any collection of times, including the same waiting-time law in continuous time. A test given only this record has the same rejection probability under either process, for any duration. The stationary count chain also satisfies detailed balance, $(2/3)\cdot1=(1/3)\cdot2$.

## Why two individual bits can miss the signal

Let $X_i(t)$ be the indicator that site $i$ is lit. Whatever the other sites do, an off site turns on at rate 1 and an on site turns off at rate 2. Consequently $p=\Pr(X_i=1)=1/3$ and, conditional on the full initial state,

$$
\mathbb E[X_j(t)\mid X(0)]=p+e^{-3t}(X_j(0)-p).
$$

Multiplying by $X_i(0)$ and averaging gives

$$
\mathbb E[X_i(0)X_j(t)]=p^2+e^{-3t}(\mathbb E[X_i(0)X_j(0)]-p^2).
$$

The expression is symmetric in $i,j$ and also holds for the redraw process. A joint law of two bits is determined by their two means and the probability that both equal one. This proves equality of the isolated two-bit laws under time reversal and between the two models. The statement concerns one bit from each snapshot. A joint vector of several bits can carry an asymmetry that each bivariate marginal misses.

## The labeled-pair signal and its exact power

For two lit sets $x,y$, define $W(x,y)=(|x|-|y|)|x\cap y|$. Reversing the snapshots negates $W$. On the square, $W=-1$ when a singleton becomes a pair containing it and $W=+1$ for the reverse. All other transitions have $W=0$.

Group sites by parity. In the order even singleton, odd singleton, even pair, odd pair, the group transition rates are

$$
\widetilde Q=\begin{pmatrix}
-3&2&1&0\\
2&-3&0&1\\
0&2&-2&0\\
2&0&0&-2
\end{pmatrix}.
$$

Swapping the parity groups splits functions into those that stay the same and those that change sign. The induced matrices on singleton and pair values are

$$
M_+=\begin{pmatrix}-1&1\\2&-2\end{pmatrix},
\qquad
M_-=\begin{pmatrix}-5&1\\-2&-2\end{pmatrix}.
$$

The first has eigenvalues $0,-3$ and the second has eigenvalues $-3,-4$. Set $d(t)=e^{-3t}-e^{-4t}$. The off-diagonal entries of the two matrix exponentials, in the order singleton-to-pair and pair-to-singleton, are

$$
e^{tM_+}:\quad \left(\frac{1-e^{-3t}}3,\frac{2(1-e^{-3t})}3\right),
\qquad
e^{tM_-}:\quad (d(t),-2d(t)).
$$

Each same-parity transition probability is the average of its invariant and sign-changing entries. Multiplying the singleton-to-pair probability by $2/3$ and the reverse by $1/3$ gives

$$
\Pr(W=-1)=\frac{1-e^{-3t}}9+\frac{d(t)}3,
\qquad
\Pr(W=+1)=\frac{1-e^{-3t}}9-\frac{d(t)}3.
$$

The redraw model gives $(1-e^{-3t})/9$ for each sign. The chance of a nonzero score is the same in both models. The information is in which sign occurs. In packing, $\mathbb E W=-2d(t)/3$, which is nonzero at every $t>0$. Its magnitude peaks at $t=\log(4/3)$ and there the signed mean is $-9/128$.

For $M$ independent pairs, let $K$ count the nonzero scores and let $J$ count the positive ones. Then $K\sim\mathrm{Binomial}(M,q)$ for $q=2(1-e^{-3t})/9$, and $J\mid K\sim\mathrm{Binomial}(K,r)$ for $r=\Pr(W=+1)/q$. Under a reversible independent-pair law, the conditional signs are fair. The two-sided sign test rejects at $K=k,J=j$ if twice the lower-tail probability at $\min(j,k-j)$ under $\mathrm{Binomial}(k,1/2)$ is at most $\alpha$. At $k=0$ it does not reject. Averaging this rejection rule under the alternative distribution of $K,J$ gives **99.4854% exact power** at $M=512$, $t=\log(4/3)$ and 5% nominal size. At that setting $q=37/288$ and $r=67/296$. The simulation detected 199/200 with overlap, 197/200 with conditional Bowker and 197/200 with the benchmark-calibrated official detailed-balance statistic. [Exact inputs and measured results](../results/REPORT.md)

## A bound on every test at the long lag

Let $F_t=\operatorname{diag}(\pi)e^{tQ}$ be the stationary labeled-pair law and $F^0_t=\operatorname{diag}(\pi)P_0(t)$ the matched redraw law. For $M$ independent pairs, KL divergence adds. If a test has false-positive probability at most $\alpha$ on the redraw model, the definition of total variation and Pinsker’s inequality give

$$
\Pr_{F_t^{\otimes M}}(\text{reject})\le
\min\!\left(1,\alpha+\sqrt{\frac{M}{2}D_{\mathrm{KL}}(F_t\,\Vert\,F_t^0)}\right).
$$

At $t=2$, the two six-by-six tables give roughly $2.06723\times10^{-5}$ nats of KL per pair. With $M=2{,}048$ and $\alpha=0.05$, power is at most **19.55%**. The packing process still has a nonzero arrow at this lag. The limit concerns how much evidence these observations supply at this sample budget. [Generators, probability tables, and bound](../results/tables/analytic.json)

## The four-cycle's full directional score

The overlap sign test uses singleton–pair moves that share a lit site. The other singleton–pair moves have the opposite bias. With $d(t)$ as above, let $u=(1-e^{-3t})/36$ and $v=d(t)/12$. Each unordered singleton–pair edge has probabilities $u+v$ and $u-v$ in the two directions. For a shared site, a move from singleton to pair has probability $u+v$. For a disjoint move the pair-to-singleton direction has this probability. The parity blocks give these entries by summing or differencing the two block exponentials, then multiplying by the stationary mass of the starting state. Among states of the same size, an automorphism exchanges the two endpoints, so those entries are symmetric.

The signed score $Z(x,y)=(|x|-|y|)(2|x\cap y|-1)$ uses all eight unordered singleton–pair edges. Its nonzero probability is $16u$, twice the overlap opportunity rate. Its positive share conditional on a nonzero score remains $r=(u-v)/(2u)$. The exact conditional sign test uses the same binomial mixture as overlap, with twice the nonzero probability. The orientation rule uses the square's known dynamics.

For a fixed gap, $S=(F_t+F_t^\top)/2$ is a reversible independent-pair control. It preserves the probability of every unordered pair. Under $S$, the number $K$ of nonzero signs has the same law as under packing and the number $J$ of positive signs given $K$ is fair. Under packing and its global reversal the sign probabilities are $r$ and $1-r$. Thus the likelihood ratio against the equal mixture of the two directions reduces to a function of $K,J$:

$$
\frac{(2r)^J[2(1-r)]^{K-J}+[2(1-r)]^J(2r)^{K-J}}{2}.
$$

Ranking the possible values by this ratio and randomizing the boundary gives the exact finite-sample power envelope for the stated simple null and symmetric alternative mixture. It assumes the probability tables are known. Mapping a dataset to its binary rejection decision also gives $d_{\rm KL}(\beta\Vert\alpha)\le M D_{\rm KL}(F_t\Vert S)$ for power $\beta>\alpha$ and size at most $\alpha$. The same inequality also applies to the original refresh comparison with its own pair law in place of $S$. The two nulls answer different questions. A reversible model for a densely sampled trajectory needs a separate path law.

## One recording and whole-trajectory calibration

The independent-pair calibration uses exchangeable orientations. Overlapping pairs from one dense recording are dependent and may share a snapshot. The dense study calibrates each statistic on complete simulated recordings from the specified reversible control. At each duration, rank an independent test recording with 1,999 reversible recordings. Resolve ties with independent uniform draws and reject in the top 100 ranks. If the test recording has the control law, all 2,000 ranks are equiprobable over the calibration and test draws. This gives a 5% false-positive rate for that model. The observed false-positive rates and intervals describe the realized thresholds on held-out recordings.

At fixed duration 690.485 and pair lag $\log(4/3)$, 128 sparse pairs and 4,799 overlapping pairs came from the same path. Overlap detected 548/1,000 versus 1,000/1,000 across the two schedules, while the held-out control rejected 47/1,000 versus 37/1,000. At the longer duration of 3,014.515, sparse detection already exceeded 99% for all three full-state tests. This is a result about acquisition at fixed duration under a known control. [Protocol](superpowers/specs/2026-12-02-dense-recording-design.md) · [Measured results](../results/dense_recording/REPORT.md)
