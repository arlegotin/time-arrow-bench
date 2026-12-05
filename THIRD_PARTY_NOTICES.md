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

## Observation-budget study

Cai Dieball, Yasamin Mohebi-Satalsari, Angel B. Zuccolotto-Bernez, Stefan U. Egelhaaf, Manuel Alejandro Escobedo Sanchez and Aljaž Godec supplied the original optical colloid coordinate tables, metadata and archive documentation, distributed under CC BY 4.0. This study subsamples coordinates and computes separate phase scores and summaries. The data manifest identifies the exact upstream files. [Zenodo data](https://doi.org/10.5281/zenodo.13908799) · [Experimental paper](https://doi.org/10.1039/D4SM01189A) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The sensor-placement proof also uses the graphical orientation-walk perspective of Athanasiadis and Diaconis. Selecting a vertex and directing its incident edges inward makes its sinks follow the local packing update. [Functions of random walks on hyperplane arrangements, §5.A](https://arxiv.org/pdf/0912.1686#page=20)

## Independent drive study

The optical-trap recordings and calibration metadata are from Thalyta Tavares Martins, André Hernandes Alves Malavazi, Lucas Prado Kamizaki, Artyom Petrosyan, Benjamin Besga, Sergio Ciliberto and Sérgio Muniz. The source archive is licensed under CC BY 4.0. The first study uses four recordings and matches rising and falling ramps by monitored laser power. The fixed-drive study evaluates ten further recordings using the archived bead and instrument signals. [Data and calibration code](https://doi.org/10.5281/zenodo.17201161) · [Experimental methods](https://doi.org/10.1140/epjp/s13360-025-07181-4) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

NASA's Prognostics Center of Excellence provides the Randomized Battery Usage Data Set. The experiment is attributed to Brian Bole, Chetan Kulkarni and Matthew Daigle. The source Zenodo deposit specifies CC BY 4.0. This study selects the first prescribed pulse and first random step of each sign and computes orientation and post-pulse relaxation decisions. [NASA PCoE repository](https://data.nasa.gov/dataset/randomized-battery-usage-1-random-walk) · [Versioned source deposit](https://doi.org/10.5281/zenodo.15277374)

## Retinal recordings

Stephen J. Eglen and colleagues curated the retinal-wave repository. Hong-ping Xu and colleagues supplied the 2011 recordings. Lowry A. Kirkby and Marla B. Feller supplied the 2013 recordings. This release derives binary activity windows and orientation scores from their archived spike trains. The data deposit specifies CC0 1.0. The input manifest identifies each recording and byte digest. [Dataset](https://doi.org/10.5524/100089) · [Archive methods](https://doi.org/10.1186/2047-217X-3-3) · [Xu et al.](https://doi.org/10.1016/j.neuron.2011.04.028) · [Kirkby and Feller](https://doi.org/10.1073/pnas.1222150110) · [Input manifest](inputs/retinal_waves_v1.csv)
