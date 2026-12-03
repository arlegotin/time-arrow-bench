# Third-party notices and prior work

| Source | Role in this release |
|---|---|
| Rahul Dandekar and P. L. Krapivsky, *Dynamic Space Packing* (2023) | Prior work on the neighbor-removal process and its stationary distribution on graphs. [Paper](https://doi.org/10.1088/1742-5468/ad0223) |
| Massimiliano Zanin, *Assessing discrete time series irreversibility through detailed balance analysis* (2026) and `irreversibility` 1.4.0 | The official statistic is called through the installed package, which is licensed under AGPL-3.0-only. The benchmark supplies the within-pair conditional calibration and validates the count-table evaluation against the official API. [Paper](https://doi.org/10.1016/j.chaos.2025.117717) · [Package release](https://pypi.org/project/irreversibility/1.4.0/) · [Upstream source](https://gitlab.com/MZanin/irreversibilitytestslibrary) |
| Albert H. Bowker, *A Test for Symmetry in Contingency Tables* (1948) | The symmetry statistic used in the full-state and count-only reference tests. [Paper](https://doi.org/10.1080/01621459.1948.10483284) |
| Belinda Phipson and Gordon K. Smyth, *Permutation P-values Should Never Be Zero* (2010) | The Monte Carlo calibration includes the observed outcome in the rank. [Paper](https://doi.org/10.2202/1544-6115.1585) |
| Andrea I. Luppi and colleagues, *Information decomposition reveals hidden high-order contributions to temporal irreversibility* (2023) | Prior work on how higher-order observations can reveal temporal asymmetry. [Preprint](https://arxiv.org/abs/2308.05664) |
| Teresa Dalle Nogare and Ben D. Fulcher, *Identifying statistical indicators of temporal asymmetry using a data-driven approach* (2026) | A broad prior comparison of time-reversal statistics on simulated processes. [Paper](https://doi.org/10.1103/4nb2-398s) |
| Lluís Arola-Fernández and Lucas Lacasa, *Irreversibility of symbolic time series: A cautionary tale* (2023) | Prior binary short-word result and an illustrative string beginning `001011`, which the six-phase positive control uses as its readout. The benchmark defines its own stochastic phase chain and conditional calibration. [Paper](https://doi.org/10.1103/PhysRevE.108.014201) |

The overlap witness was motivated by the supplied unpublished note *An exact test for irreversible local revision* (1 November 2026). Its authorship and priority are unresolved. The original note and its companion source archive are held privately. The released results cover the benchmark implementation and its independently checked cases.

The public release licenses cover original project material. Dependencies remain under their own licenses. The dependency lock, wheel hashes, and upstream version records identify the runtime used for the reported run.
