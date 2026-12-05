# Fixed-budget circular diffusion

Protocol SHA-256 `7a32ff6c6c7c11265c7174f5961da47d89ddd176320e02c5dd593dc58e41b466`. The confirmation uses 1,000 independent groups of eight stationary paths per condition and shares each path across schedules. The clean signed-sine null gate **passed**.

## Simulated rejection probability

Percent of groups rejecting at 5% on clean phase. The regular schedule uses an 18 s lag. The last column gives the paired burst minus sparse difference in percentage points with a conservative 95% interval.

| Drift × 3 s | Statistic | Sparse (%) | Burst (%) | Regular (%) | Paired difference (pp) |
|---|---|---:|---:|---:|---:|
| 0 | signed_sine | 4.1 | 4.3 | 4.2 | +0.2 [-2.7, 3.1] |
| 0 | principal_current | 4.8 | 3.6 | 4.6 | -1.2 [-4.0, 1.6] |
| 0 | sector_current | 2.3 | 2.9 | 3.1 | +0.6 [-1.7, 2.9] |
| 0 | bowker | 4.6 | 4.0 | 5.5 | -0.6 [-3.5, 2.4] |
| 0 | reference_lr | 4.1 | 4.6 | 4.5 | +0.5 [-2.5, 3.5] |
| 0.10 | signed_sine | 31.5 | 50.7 | 89.2 | +19.2 [13.3, 25.0] |
| 0.10 | principal_current | 30.1 | 28.4 | 83.6 | -1.7 [-7.5, 4.1] |
| 0.10 | sector_current | 18.2 | 23.2 | 22.4 | +5.0 [-0.2, 10.1] |
| 0.10 | bowker | 9.5 | 21.4 | 48.3 | +11.9 [7.2, 16.5] |
| 0.10 | reference_lr | 48.4 | 50.0 | 90.7 | +1.6 [-4.4, 7.6] |
| π | signed_sine | 3.9 | 3.6 | 4.8 | -0.3 [-3.1, 2.5] |
| π | principal_current | 7.6 | 3.9 | 5.6 | -3.7 [-7.0, -0.4] |
| π | sector_current | 4.4 | 0.4 | 2.8 | -4.0 [-5.9, -2.0] |
| π | bowker | 4.2 | 5.5 | 5.6 | +1.3 [-1.7, 4.3] |
| π | reference_lr | 4.6 | 3.6 | 5.3 | -1.0 [-3.9, 1.9] |

## Calibration and orientation

One-sided 95% Clopper–Pearson upper limits for the clean signed-sine passive rejection probability were sparse 41/1000 (upper 5.29%), burst 43/1000 (upper 5.51%), regular 42/1000 (upper 5.40%).

Every group-level test enumerates all 256 whole-path reversals and counts ties in the two-sided tail. For Bowker each reversed path transposes its eight-sector transition table. Sparse and burst use their declared short pairs. Regular uses every successive pair. Under stationary reversible paths on the mirror-symmetric grids, the independent path orientations make the conditional randomization rank super-uniform, including ties. Monte Carlo intervals condition on this generative setting. Wilson intervals use the independent groups. Paired intervals subtract simultaneous 97.5% two-sided exact binomial bounds for the two discordance probabilities (Bonferroni).

The likelihood detection statistic uses the fixed reference drift magnitude 0.10/3 rad/s throughout. The true-magnitude likelihood is an orientation oracle for clean and commonly shifted phases. The reference score on four-bin or noisy data uses the clean kernel as a plug-in statistic. Bowker is time-even and has only detection results.

Forward-orientation credit is (1 + sign)/2 on each simulated path. A zero score earns half credit. This is a separate estimand from group rejection probability. At half-turn drift the clean known-magnitude likelihood gives sparse 68.88%, burst 49.73%, regular 50.00%.

## Exact controls and variance

A uniform angle with independent wrapped increments of mean ωh and unwrapped variance 2Dh is stationary. Reversing any finite stationary record negates drift on the reflected time grid. Reflecting all angles in zero also exchanges the two drift laws and preserves every cosine reading. Thus the entire cosine-only law, and every statistic of it, is blind to drift orientation. For both quadratures the observed phasor gives E sin(Δθ) = exp(−Dh) sin(ωh). At ωh ∈ πℤ the wrapped increment kernel is even and a regular sequence of such independent increments has a reversible path law. Away from the alias the nonzero sine moment separates the laws. These full-path statements use the stationary uniform start.

At half-turn drift and the 3 s lag the fixed-lag population sine is zero on both schedules. The regular 18 s grid is exactly blind at every gap. The sparse 34 s and burst 158 s gaps retain first-harmonic attenuation factors exp(−34/15) = 0.10366 and exp(−158/15) = 0.00002663, respectively. Their all-gap oracle uses that residual information.

For a clean short increment, Var(sin Δθ) = [1 − exp(−4Dh) cos(2ωh)]/2 − exp(−2Dh) sin²(ωh). Short increments have disjoint interiors, hence burst variance / sparse variance = 16/28. Independent localization errors have variance σ² per reading. Adjacent burst differences share an endpoint with covariance −σ² in their phase errors, so the exact clean ratio no longer applies. Four-bin sensitivity replaces each phase by its sector’s left endpoint. Independent 0.05-radian localization noise is shared across schedules at common timestamps and the common shift sensitivity adds 0.37 radians.

The orientation log likelihood is Σ[log k(Δθ−ωh;Dh)−log k(Δθ+ωh;Dh)] over all actual gaps. Here k(x;a) is the periodic sum of exp[−(x+2πj)²/(4a)]/√(4πa). The computation uses log image sums for a < 1 and Fourier harmonics above it. The independent Fourier checks use 257 phase values at every distinct gap and compare path scores to absolute tolerance 10⁻¹⁰. Machine-scale cancellation in a signed sum is treated as zero within eight epsilons times the sum of absolute contributions. Flip comparisons count numerical ties within 64 epsilons of the maximum orbit statistic.

Full condition, sensitivity and method results are in [detection.csv](detection.csv), [paired.csv](paired.csv) and [orientation.csv](orientation.csv). Per-group p-values, rejection bits, and per-path orientation signs are in [decisions.npz](decisions.npz). The axis order, sentinel and numerical checks appear in [summary.json](summary.json). Runtime and peak process RSS for this machine appear in [runtime.json](runtime.json).

Replay from the repository root with `PYTHONPATH=src .venv/bin/python -m scripts.run_phase_benchmark --protocol protocols/phase_budget_v1.json --verify results/phase_benchmark`.
