# The arrow in seven lights and one bit

Seven sites on a ring follow unit-rate dynamic space packing. A clock firing at a site turns that site on and both neighbors off. The only reading is the bit $X_s=\mathbf 1\{\text{two sites are on at time }s\}$. This bit has identical forward and reverse laws for up to three equally spaced readings. Four equally spaced readings reveal an arrow at every positive lag. Three readings can also reveal it when the two sampling schedules are mirror images. The power calculations below use independent episodes from the stationary process. [Dandekar and Krapivsky, Dynamic Space Packing](https://doi.org/10.1088/1742-5468/ad0223)

## The full and reduced chains

Once the ring leaves the empty state, its states are the 28 nonempty independent sets. Each of the four dihedral orbits contains seven sets. In the order $A,B,C,D$ they have representatives $\{0\}$, $\{0,2\}$, $\{0,3\}$ and $\{0,2,4\}$. The pair orbits are distinguished by circular distance. Counting updates to other orbits from each representative gives the row generator and stationary distribution

$$
Q=\begin{pmatrix}
-4&2&2&0\\
1&-5&2&2\\
0&2&-3&1\\
0&0&2&-2
\end{pmatrix},\qquad
\pi=\tfrac1{45}(2,8,18,17).
$$

The seven unit-rate clocks have the same rates under rotation and reflection, so the rate into each orbit is constant throughout each starting orbit. Equivalently, if $L$ is the $28\times4$ orbit membership matrix and $Q_{28}$ is the labeled generator, then $Q_{28}L=LQ$. This also gives $e^{sQ_{28}}L=Le^{sQ}$ and the readout is constant within each orbit. The runner constructs $Q_{28}$ from individual clock updates and checks the intertwining identity. It checks the mass of each orbit using the full stationary law derived from local maxima. A separate test enumerates all $7!=5{,}040$ rankings of clock recencies to check that law. [Stationary packing correspondence, Appendix D](https://arxiv.org/abs/2306.14358)

Put $M=\operatorname{diag}(0,1,1,0)$, $M_1=M$, $M_0=I-M$, and $P(a)=e^{aQ}$. For a word $w=w_1\cdots w_m$ at consecutive gaps $a_1,\ldots,a_{m-1}$, the probability is

$$
\pi M_{w_1} P(a_1) M_{w_2}\cdots P(a_{m-1}) M_{w_m}\mathbf{1}.
$$

The same expression with the 28-state generator and its readout independently gives every word probability in the sampled laws.

## Why equal spacing hides the first three words

For any stationary binary sequence on an equally spaced grid, stationarity gives $p(01)=p(10)$ by equating the one-symbol marginals. Equating the two probabilities of the adjacent pair $00$ at the start and end of a triple gives $p(001)=p(100)$. Equating those of $11$ gives $p(011)=p(110)$. Every other triple is a palindrome. This accounts for all words of lengths one through three and is the population form of the binary word result in Arola-Fernández and Lacasa. Their comparison of forward and backward word frequencies supplies the basis for the word-frequency statistic here. [Irreversibility of symbolic time series, Sections II–III](https://doi.org/10.1103/PhysRevE.108.014201)

## Moving the middle reading

For $a,b\ge 0$, define $G(a,b)=\pi M P(a) M P(b)M\mathbf{1}$, the probability of $111$ at $(0,a,a+b)$. The eigenvalues of $Q$ are $0,-3,-5,-6$. For $d\in\{0,3,5,6\}$ its spectral projectors are

$$
E_d=\prod_{e\in\{0,3,5,6\},\ e\ne d}\frac{Q+eI}{e-d},\qquad P(a)=\sum_d e^{-da}E_d.
$$

In $G(a,b)-G(b,a)$ the coefficient of $x^d y^e-x^e y^d$ for $d<e$, with $x=e^{-a}$ and $y=e^{-b}$, is $\pi M(E_dME_e-E_eME_d)M\mathbf{1}$. Substituting $Q$ gives zero when $d=0$ and gives $-4/45,4/45,-4/45$ for $(d,e)=(3,5),(3,6),(5,6)$, respectively. Factoring these three terms gives

$$
G(a,b)-G(b,a)=-\frac4{45}x^3 y^3(y-x)(1-x)(1-y)(x+y+xy).
$$

For $z=e^{-t}$ this makes the difference of the early and late schedules

$$
G(t,2t)-G(2t,t)=\frac4{45} z^{11}(1-z)(1-z^2)(1-z^3)>0\quad(t>0).
$$

Time reversal reflects the timestamps along with the symbols. Both probability calculations use the word $111$, with its middle reading at $t$ or $2t$. Under stationary reversible dynamics, the chance of $111$ agrees across these reflected schedules. At equal gaps the schedule is its own reflection and the binary three-word identity applies. For $t=0.15$ all three designs have three reads over the same duration $3t=0.45$.

| Read times | Probability of `111` |
| --- | ---: |
| $0,0.15,0.45$ | 0.3312143353 |
| $0,0.225,0.45$ | 0.3258087498 |
| $0,0.30,0.45$ | 0.3309910055 |

These are population probabilities. The difference $0.0002233298$ compares the two reflected designs. Its finite-budget power would require specifying acquisition and calibration across those designs.

## Four equally spaced readings

Write $X_j=X_{jt}$ for these four readings. Expanding the alternating word probabilities gives

$$
\begin{aligned}
p(0101)&=\mathbb E[(1-X_0)X_1(1-X_2)X_3],\\
p(1010)&=\mathbb E[X_0(1-X_1)X_2(1-X_3)].
\end{aligned}
$$

The two products with four factors cancel in the difference. Stationarity identifies the two lag-$2t$ pair terms and the two equally spaced triple terms. The two remaining terms are the all-one probabilities on the reflected schedules, with opposite sign to the early-minus-late calculation

$$
\begin{aligned}
p(0101)-p(1010)&=G(2t,t)-G(t,2t)\\
&=-\frac4{45} z^{11}(1-z)(1-z^2)(1-z^3).
\end{aligned}
$$

At $t=0.15$, the pair has probabilities $0.0047365417$ and $0.0049598716$. The pair occurs in only about 0.97% of the episodes and its conditional orientation probabilities are about 48.85% and 51.15%. The full four-word law contains additional evidence. For any stationary binary law on the equal grid, the differences on `0010`/`0100` and `1011`/`1101` equal the alternating difference, while `0011`/`1100` has the opposite difference. For example, equating the prefix and suffix `010` gives $p(0101)-p(1010)=p(0010)-p(0100)$. Equating the probabilities of the stationary triples `001`/`100` and `011`/`110` yields the other identities. Equating the prefix and suffix probabilities of `000` and `111` gives equality in the two remaining nonpalindromic pairs.

## What the budget permits

For the forward four-word law $F$ let $F^R(w)=F(w^R)$ and use $S=(F+F^R)/2$ as the matched null. It preserves the probability of each unordered reversal pair. Its two- and three-symbol prefix laws are those of $F$, since the reversed prefixes come from suffixes of $F$ and stationarity plus the lower-order identities make their marginal laws equal. This gives population-level indistinguishability for the lower-order independent observations. It also gives a finite-sample upper bound on the power attainable from the full four-word counts.

At $t=0.15$ the full law has $D(F\Vert S)=4.2219558\times10^{-6}$ nats per episode. If $\alpha=0.05$ is a size bound under $S^{\otimes n}$, Pinsker's inequality and additivity give

$$
\operatorname{power}\le \alpha+\sqrt{nD(F\Vert S)/2}.
$$

At $n=2{,}048$ this caps the power of any level-5% test at **11.58%**. Applying KL data processing to the rejection decision gives $nD(F\Vert S)\ge d(0.8\Vert0.05)$ for 80% power, where $d$ is binary KL. This requires at least **451,555 independent episodes** under the same observation law and matched null.

For a fixed reverse pair, let $q$ be the sum of its probabilities and $r$ the conditional probability of its first member. The informative count $K$ has law $\operatorname{Binomial}(n,q)$, and the first orientation count $J$ given $K$ has law $\operatorname{Binomial}(K,r)$. Under $S$, the conditional $r$ is $1/2$. For each $K$ the two-sided test rejects when the fair-binomial two-sided $p$-value is at most $0.05$. Integrating the rejection probability over $K$ gives the following C7 power for the fixed pair. The runner bounds omitted binomial mass by $10^{-13}$ and evaluates the retained sum in floating point.

| Independent episodes | Probability of rejection under C7 |
| ---: | ---: |
| 2,048 | 3.0120% |
| 1,000,000 | 61.7157% |
| 2,000,000 | 89.2601% |
| 5,000,000 | 99.9056% |

At 2,048 episodes the matched-null sign size is 2.9299%. The discreteness of the sign count makes the test conservative.

## Six-phase positive control and scoring

The independent positive control starts at a uniform phase of a six-site ring. Each step moves one site clockwise with probability $0.9$ and counterclockwise with probability $0.1$. The clockwise readout is `001011`. This uses the six-symbol block in Arola-Fernández and Lacasa’s illustrative sequence as the cyclic readout of a stationary random walk. The positive control produces `1101` and `1011` with probabilities $0.091/6$ and $0.819/6$. Given one of these words, `1011` has probability $0.9$ under the forward law and $0.5$ under its matched null. The sign test at 128 episodes has 96.0284% calculated power and 2.9348% calculated size. [Section III.A, four-symbol example](https://doi.org/10.1103/PhysRevE.108.014201)

| Method | Readings and statistic |
| --- | --- |
| Word Bowker at length 2 or 3 | First two or three readings of each episode. Sum $(n_w-n_{w^R})^2/(n_w+n_{w^R})$ over reversal pairs with positive totals. |
| Word Bowker at length 4 | All four readings. The same weighted sum over four-word reversal pairs. |
| Word-frequency total variation | All four readings. Sum $\lvert n_w-n_{w^R}\rvert/n$ over four-word reversal pairs, the empirical total variation between forward and reverse words. |
| Fixed-pair sign | All four readings, restricted to `0101`/`1010` for C7 or `1101`/`1011` for the six-phase control. Apply the exact two-sided binomial test conditional on the pair total. |

Under a symmetric independent word law, conditional on the count of each reverse pair, each episode's orientation is a fair coin. Thus the runner independently splits each reversal-pair total with a fair binomial draw and holds the palindrome counts fixed. It uses 999 draws at each prefix length, sharing the four-word draws between Bowker and total variation. The Monte Carlo tests count ties as exceedances and include the observed score in the exchangeable rank. The independent episodes provide the sampling unit and the evidence concerns these fixed word laws and budgets. [Frozen confirmation design](superpowers/specs/2026-12-03-detectability-frontier-design.md)

Run the study with `.venv/bin/python -m scripts.run_word_frontier --output NEW_DIR`. Use `.venv/bin/python -m scripts.run_word_frontier --verify DIR` to reproduce the saved word counts from the observation seed and derive the scores, decisions, and summary again using the calibration seed recipe.
