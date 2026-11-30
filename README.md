# MACE-Envtok

[![Tests](https://github.com/E1582271-dotcom/MACE-Envtok/actions/workflows/tests.yml/badge.svg)](https://github.com/E1582271-dotcom/MACE-Envtok/actions/workflows/tests.yml)
[![Lint](https://github.com/E1582271-dotcom/MACE-Envtok/actions/workflows/lint.yml/badge.svg)](https://github.com/E1582271-dotcom/MACE-Envtok/actions/workflows/lint.yml)
[![Python 3.11–3.12](https://img.shields.io/badge/python-3.11%E2%80%933.12-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Paper: arXiv 2610.14392](https://img.shields.io/badge/paper-arXiv%3A2610.14392-b31b1b)](https://arxiv.org/abs/2610.14392)

**If only 1 % of a large materials dataset is kept, which 1 %, and what would it
cost to relabel it at a higher level of theory?**

Moerman et al., *Atoms that Matter* ([arXiv:2610.14392](https://arxiv.org/abs/2610.14392)),
train MACE on under 1 % of OMat24 and come close to the model trained on all of
it. They compare three ways of choosing that 1 %: their EnvTok descriptors,
DIRECT sampling, and random draws.

This repository is an independent re-training of their EnvTok model and a closer
look at that comparison. MACE is written from scratch in PyTorch, trained once on
the published EnvTok subset (795,721 structures, 6.57M atoms), and scored on every
benchmark of the paper next to the authors' released models. The second training,
the structures behind the six published id lists and the authors' per-structure
benchmark outputs then show what the comparison between the three selections can
and cannot decide.

<p align="center">
  <img src="results/figures/overview.svg" width="100%"
       alt="Six panels comparing this work with the authors' EnvTok, DIRECT and random-subset models and with MACE-OMAT-0 on OMat24 validation, MatPES bulk and non-bulk, MatCalc shear modulus, MD stability and Li-ion migration barriers, with the spread of the random subsets as a grey band">
</p>

*This work and the authors' released subset models on six benchmarks. MACE-OMAT-0,
trained on all of OMat24, is the dashed reference. The small grey dots are the
authors' four random subsets, and the grey band is where another random draw
would fall with 95 % probability (their mean ± 3.56 standard deviations, from
Student's t distribution for four draws): a model inside it is not distinguishable
from another random draw. Panel (d) shows the median absolute shear-modulus
error; the table below gives the signed median. The lines in (e) and (f) are
95 % intervals. The tags give the distance of
the test data from the training data: in distribution (ID), dataset shift, or out
of distribution (OOD).*

## Findings

1. **The 1 % result reproduces.** Trained by other code on another machine, the
   EnvTok subset gives a force MAE of 109.4 meV/Å on 591,981 held-out OMat24
   frames, against 112.1 for the authors' own model and 84.5 for MACE-OMAT-0. The
   two EnvTok models differ by the gaps in the table below: distinguishable at
   the 5 % level on 2 of 16 summary metrics, and on held-out OMat24 by less than
   EnvTok's gain over random. Each benchmark pipeline was first checked by rerunning or
   rescoring the authors' models against their published per-structure outputs.
2. **The subsets are matched in atoms, not in structures.** At about 6.5M atoms each,
   EnvTok holds 795,721 structures, DIRECT 458,754 and a random draw 356,249:
   2.2 times the energy and stress labels and optimiser steps of a random subset.
   EnvTok takes small cells (8.3 atoms on average against 18.3) and almost none of
   the 3,000 K AIMD frames (0.3 % of its structures against 14.2 %); those frames
   are the large cells, of 51 to 100 atoms, so the two cannot be told apart here. At the
   k-point density of MatPES, relabelling it would take 2.2 times as many
   calculations as a random subset but, by a proxy built from the cells, no more
   work: 0.87, 0.79 or 0.23 of the random subset's cost, depending on which part
   of a plane-wave calculation dominates
   ([what the subsets are](#what-the-subsets-are)).
3. **The redundancy sits in the large, high-temperature frames, and for the
   formation energy returns diminish early.** 3,000 K AIMD frames are 52 % of the held-out atoms and 2.4 % of the
   training atoms, yet the force error on them is 1.30 times that of the full-data
   model, as on the other sub-datasets (1.25 to 1.37). With random data alone the
   formation-energy MAE falls from 90 to 77 to 65 meV/atom at 0.9M, 1.8M and 6.5M
   atoms; the rest of OMat24, 99 % of it, brings it to 56. That is one metric,
   taken against MatPES-PBE references without U, so part of the 56 is the level
   of theory; on the shear modulus and the heat capacity the last step is as
   large as the one before it, and on held-out forces the full data are 28 %
   better ([docs/SUBSETS.md](docs/SUBSETS.md#how-far-random-data-go)).
4. **Near the training data the selection matters, and a second training moves
   the numbers half to three quarters as much. In MD and in the mean Li-barrier
   error, EnvTok and DIRECT are not separated.** On held-out OMat24 the authors' EnvTok
   model is 4.7 meV/Å ahead of their random subsets, 6.5 standard deviations of
   the four draws (p = 0.01): under one training protocol the gain is real.
   Training the same subset again here moves that number by 2.7 meV/Å, 58 % of
   the gain. In MD at up to 3,000 K and 500 GPa the two EnvTok models diverge in
   0 and 6 of 80 runs and DIRECT in 9: all fewer than any of the four random
   draws (14, 15, 33 and 23), as the paper reports (one-sided p = 0.03 with the
   three models as units, 0.07 with the two subsets), but not separated from one
   another (p = 0.6 for 6 against 9), and the random draws differ among
   themselves by more than chance (p = 0.002). On Li migration barriers the mean
   errors of this work, the authors' EnvTok model and DIRECT are not separated.
   On non-bulk MatPES structures (periodic in fewer than three dimensions:
   layered, chain and molecular crystals, 80,766 of 323,096) DIRECT is ahead of
   the authors' EnvTok model by 6.3 standard deviations (p = 0.02) and of this
   work's training of the same subset by 3.2 (p = 0.11)
   ([the noise floor](#the-noise-floor)).
5. **Rankings change when models are scored on the same items.** The paper's
   Li-barrier table takes each model's MAE over the hops its own band converged
   on. On the 552 hops without Hubbard U that all eight models converged, this
   work, the authors' EnvTok model and DIRECT are at 0.102, 0.105 and 0.102 eV,
   each with a 95 % interval 0.05 to 0.06 eV wide (a bootstrap over the 243 host
   structures, because hops in one host are not independent): the barriers do
   not rank the three selections.
6. **For β-Li<sub>3</sub>PS<sub>4</sub> the 1 % models split in a way that does
   not follow the selection, and for half of the models the comparison with AIMD
   depends on the cell.** The AIMD reference lists its diffusivities, so they
   are compared directly, at its temperatures and at its lattice parameters: the
   NPT lattice of each temperature, 7 to 8 % larger in volume than the Materials
   Project cell, here in a supercell of 384 atoms. There, at 498 K and from
   three velocity seeds per model, the full-data model is at 1.39 times the AIMD
   diffusivity, this work and two random draws at 1.80 to 2.15 times, and the
   authors' EnvTok model, DIRECT and the other two random draws at 6.95 to 8.58
   times. The two trainings of the EnvTok subset are in different groups, and so
   are the random draws, two and two.
   Against the Materials Project cell, four of the eight models move by about a
   factor 2, three towards AIMD and one away, and four stay within their errors
   ([Li-ion transport](#li-ion-transport)).

DIRECT is behind EnvTok in distribution (force MAE 118.6 against 112.1 meV/Å).
Against the random draws it is behind in energy (28.67 against 26.68 ± 0.17
meV/atom; 11.6 SD, p = 0.002) and in formation energy (74.3 against 65.5 ± 2.4
meV/atom; 3.8 SD, p = 0.04), not distinguishable in force (2.5 SD), and ahead on
non-bulk structures (median 228.7 against 249.3 ± 3.6 meV/Å; 5.7 SD, p = 0.015).
It is one subset and one model, built by the paper's authors in the configuration
described in [docs/SUBSETS.md](docs/SUBSETS.md#the-direct-subset): single-stage,
with structures taken by distance from the cluster centre and not by size.

## The noise floor

Each subset model was trained once. Two scales say how much a number can move
without the selection method changing: the spread of the authors' four random
subsets, which mixes the draw of the subset with the randomness of training, and
the gap between the two trainings of the EnvTok subset (this work and the
authors'), which differ in code, early-stopping set and seed. The last three
columns give differences in standard deviations (SD) of the four random subsets,
with a two-sided p-value from Student's t distribution with three degrees of
freedom: at the 5 % level one model differs from the mean of the four random
models beyond 3.56 SD, and two single models differ beyond 4.50 SD. "Better" and
"worse" say where the authors' EnvTok model stands. This work is the better of
the two EnvTok trainings on 14 of the 16 summary metrics, so their gap is a shift
between two protocols and not scatter about one.

| Metric | This work | Authors, EnvTok | Authors, DIRECT | Authors, random (4 draws) | MACE-OMAT-0 | Two trainings (SD) | EnvTok against random (SD) | EnvTok against DIRECT (SD) |
|---|---|---|---|---|---|---|---|---|
| Held-out OMat24, energy MAE (meV/atom) | 24.59 | 25.47 | 28.67 | 26.68 ± 0.17 | 17.47 | 5.1 (p = 0.036) | 7.1 better (p = 0.008) | 18.7 better (p = 0.001) |
| Held-out OMat24, force MAE (meV/Å) | 109.4 | 112.1 | 118.6 | 116.8 ± 0.7 | 84.5 | 3.8 (p = 0.075) | 6.5 better (p = 0.010) | 9.0 better (p = 0.008) |
| MatPES bulk, median force MAE (meV/Å) | 110.1 | 112.6 | 119.3 | 115.4 ± 0.8 | 83.6 | 3.2 (p = 0.107) | 3.6 better (p = 0.0497) | 8.6 better (p = 0.009) |
| MatPES non-bulk, median force MAE (meV/Å) | 240.4 | 251.7 | 228.7 | 249.3 ± 3.6 | 158.9 | 3.1 (p = 0.115) | 0.7 worse (p = 0.602) | 6.3 worse (p = 0.021) |
| Formation energy MAE (meV/atom) | 62.9 | 62.7 | 74.3 | 65.5 ± 2.4 | 56.0 | 0.1 (p = 0.954) | 1.2 better (p = 0.371) | 4.9 better (p = 0.040) |
| Shear modulus, median signed error (%) | −4.9 | −5.8 | −8.0 | −5.7 ± 0.6 | 1.4 | 1.5 (p = 0.370) | 0.2 worse (p = 0.871) | 3.8 better (p = 0.077) |
| Force softening, median (%) | 3.63 | 3.77 | 3.90 | 3.33 ± 0.13 | 2.40 | 1.0 (p = 0.521) | 3.3 worse (p = 0.058) | 1.0 better (p = 0.516) |
| MD runs physically diverged (% of runs) | 0.00 | 7.50 | 11.25 | 26.65 ± 11.04 | 38.75 | 0.7 (p = 0.664) | 1.7 better (p = 0.218) | 0.3 better (p = 0.826) |
| Li barriers on common hops, no U (meV) | 102 | 105 | 102 | 97 ± 11 | 110 | 0.3 (p = 0.835) | 0.8 worse (p = 0.530) | 0.3 worse (p = 0.835) |
| Li barriers on common hops, with U (meV) | 240 | 227 | 247 | 237 ± 10 | 250 | 1.4 (p = 0.402) | 1.0 better (p = 0.428) | 2.1 better (p = 0.234) |

The table is [results/paired/scoreboard.md](results/paired/scoreboard.md), written
by `envtok-mace paired`; every metric and its definition is in
[results/paired/noise_floor.csv](results/paired/noise_floor.csv). The
formation-energy MAE is over each model's own converged structures, 456 to 469 of
474, as in the paper. Of the sixteen
summary metrics ([results/paired/summary.json](results/paired/summary.json)), the
two EnvTok trainings are distinguishable on 2. The authors' EnvTok model is
resolved against their random subsets on 5, each time as the better one, and
against DIRECT on 6: on 5 as the better one, and on the non-bulk MatPES median as
the worse one. Resolved means p < 0.05 for that metric alone, without a
correction for the number of metrics, and a difference larger than the gap
between the two trainings.

<p align="center">
  <img src="results/figures/variance.svg" width="72%"
       alt="For fifteen metrics, three differences in units of the standard deviation of the four random subsets: between the two trainings of the EnvTok subset, between EnvTok and the random subsets, and between EnvTok and DIRECT, with the 5 % levels at 3.56 and 4.50 standard deviations">
</p>

*Three differences per metric, in standard deviations of the four random subsets.
The shading ends at 3.56 SD, the 5 % level for one model against the mean of the
four random models, and the line at 4.50 SD is the level for two single models.
A hollow marker means that the authors' EnvTok model is the worse of the two. For
the energies, forces and stresses on held-out OMat24, EnvTok is beyond its level
against random and against DIRECT, and the gap between the two trainings is half
to three quarters of EnvTok's gain over random. For MD stability, Li barriers and
the tail of non-bulk errors all three differences are inside.*

Three consequences, each with its numbers in [docs/RESULTS.md](docs/RESULTS.md):

- "0 of 80 diverged" is one training. Its 95 % upper bound is 4.5 %, and against
  the authors' 6 of 80 an exact test gives p = 0.03; but the four random subsets,
  trained by one protocol, range from 14 to 33, so a difference of 6 between two
  trainings says little about the subset. MACE-OMAT-0 diverges in 31 of 80 runs,
  inside the range of the random draws; neither the paper nor this repository
  explains it, so the test ranks subsets and not the amount of data.
- Pooled means over MatPES non-bulk structures are set by a few structures (from
  1,126 to 137,634 meV/Å across the four random subsets), so medians are compared.
- Between this work and the authors' EnvTok model, the 95 % interval of the
  paired difference includes zero for kappa_SRME (0.381 against 0.405; −0.065 to
  +0.021) and just excludes it for the WBM relaxations (0.0895 against 0.0920;
  −0.0051 to −0.0001); MACE-OMAT-0 is better than both on both.

## What the subsets are

The paper fixes the budget "in atoms rather than structures, because the number of
atoms governs both the cost of DFT labels and the cost of training". The six
published id lists, and the structures extracted for them from OMat24, show what
that choice leaves unequal.

<p align="center">
  <img src="results/figures/subsets.svg" width="100%"
       alt="Four panels: number of structures in the EnvTok, DIRECT and random subsets; distribution of atoms per cell; shares of the OMat24 sub-datasets; and relabelling cost proxies relative to a random subset">
</p>

| | EnvTok | DIRECT | Random (4 draws) |
|---|---|---|---|
| Structures | 795,721 | 458,754 | 356,247–356,249 |
| Atoms | 6,566,253 | 6,532,238 | 6.50–6.51M |
| Atoms per structure: mean / median / 90th percentile | 8.3 / 7 / 14 | 14.2 / 10 / 24 | 18.3 / 10 / 60 |
| Optimiser steps per epoch at 1,024 structures | 777 | 448 | 347 |
| 3,000 K AIMD frames, share of structures | 0.3 % | 8.7 % | 14.2 % |
| Parent materials / space groups | 563,262 / 184 | 271,354 / 197 | about 310,600 / 196–203 |
| Atoms with a force above 50 eV/Å | 0.057 % | 0.138 % | 0.055 % |
| Relabelling, number of calculations (random = 1) | 2.23 | 1.29 | 1 |
| Relabelling cost proxy, three regimes (random = 1) | 0.87 / 0.79 / 0.23 | 0.96 / 0.94 / 0.80 | 1 |

The cost proxy takes, for every structure, the k-point mesh that VASP generates at
the MatPES setting (KSPACING = 0.22 Å⁻¹) and sums k N², k² N³ and k N³ over a
subset: the regimes where applying the Hamiltonian, exact exchange or
orthogonalisation dominates. For a meta-GGA such as r2SCAN the first and the
third apply, and for cells this small the first; the second is for hybrid
functionals. It is not a prediction of core-hours: it leaves out symmetry, the
number of electrons per atom, the number of SCF steps and vacuum. Under each
of the three, the EnvTok subset costs less to relabel than a random subset with
the same number of atoms, and gives 2.2 times as many labelled structures.

<p align="center">
  <img src="results/figures/redundancy.svg" width="100%"
       alt="Left: share of training and held-out atoms per kind of OMat24 sub-dataset, with the force error of this work relative to MACE-OMAT-0. Right: formation-energy MAE against the number of random training atoms, with the EnvTok and DIRECT models and the full-data model">
</p>

*(a) The EnvTok training set against the held-out set, by kind of OMat24
sub-dataset. (b) Formation-energy MAE of the authors' random subsets of three
sizes (four draws each), of their EnvTok and DIRECT models and of this work; the
two EnvTok points are 0.2 meV/atom apart and drawn side by side.* Tables:
[results/subsets/](results/subsets), [results/matcalc/data_scaling.csv](results/matcalc/data_scaling.csv);
details and the configuration of the DIRECT subset: [docs/SUBSETS.md](docs/SUBSETS.md).

## Li-ion transport

Beyond the paper: NVT molecular dynamics of five solid electrolytes
(Li<sub>10</sub>GeP<sub>2</sub>S<sub>12</sub>, Li<sub>7</sub>P<sub>3</sub>S<sub>11</sub>,
β-Li<sub>3</sub>PS<sub>4</sub>, Li<sub>6</sub>PS<sub>5</sub>Cl, Li<sub>3</sub>InCl<sub>6</sub>)
with this work, the authors' EnvTok, DIRECT and four random-subset models, and
MACE-OMAT-0, compared with AIMD and not with experiment. Every model was run in
every structure at every temperature: 364 runs, none of which diverged. This
work and the authors' EnvTok model have three velocity seeds throughout the
Materials Project cells, and every model has three at 498 and 548 K in the cells
of the AIMD runs; every other diffusivity is one run.

<p align="center">
  <img src="results/figures/li_transport.svg" width="100%"
       alt="Arrhenius plots of Li diffusivity in five solid electrolytes for eight models, with error bars except for the four random draws; for beta-Li3PS4, diffusivity in the cells of the AIMD runs with the AIMD values, and the ratio of model to AIMD diffusivity in two cells">
</p>

*(a–e) Li diffusivity in the Materials Project cell, one point per temperature,
pooled over its velocity seeds: three for this work and the authors' EnvTok
model, one for the other models. Error bars are drawn for every model except the
four random draws, whose errors are in `transport_runs.csv`.
(f) β-Li<sub>3</sub>PS<sub>4</sub> in the cells of the AIMD runs of Žguns and
Yildiz, with their diffusivities, which are drawn without their errors; at the
two lower temperatures every model's point is pooled over three seeds.
(g) Model over AIMD diffusivity at the lowest and the highest AIMD temperature:
open circles in the Materials Project cell, filled markers in the AIMD cells.
Panel g shows no ranges; they are in the tables of
[docs/RESULTS.md](docs/RESULTS.md#li-ion-transport).*

- **Errors.** Each diffusivity carries an error after He et al. (2018), from the
  maximum of the total mean squared displacement of its runs. Its median is
  10.8 % over the 229 usable combinations of model, structure and temperature,
  64 of which pool three seeds; the usual block errors are about half as large
  (median 5.5 %). Where three seeds are pooled, the error is the larger of that
  estimate and the standard error of the three, which is the larger in 8 of
  those 64 combinations. Summed over all fits, the scatter is smaller than these
  errors allow (χ² of 88.8 on 133 degrees of freedom), so overall the errors are
  on the cautious side. Li<sub>6</sub>PS<sub>5</sub>Cl is the exception: its
  fits alone sum to 22.0 on 16, and three of the eight combinations in which
  the seeds scatter more than the estimate are in it (0.196 against 0.136 at
  600 K for the authors' EnvTok model, `transport_runs.csv`).
- **Extrapolation.** Arrhenius fits are weighted, and the conductivity
  extrapolated to 300 K comes with the one-sigma range of that fit alone (a
  factor 1.2 to 2.2). The range does not cover the choice of temperature window
  or of cell: for MACE-OMAT-0 in β-Li<sub>3</sub>PS<sub>4</sub>, the fit over 500
  to 900 K in the Materials Project cell extrapolates to 9.5 mS/cm and the fit
  over 498 to 648 K in the cells of the AIMD runs to 0.14 mS/cm (this work: 5.9
  and 0.44 mS/cm; `transport_fits.csv`).
- **Fast conductors.** For Li<sub>10</sub>GeP<sub>2</sub>S<sub>12</sub> the eight
  models give activation energies of 0.126 to 0.169 eV (AIMD: 0.21 ± 0.04 eV) and
  for Li<sub>7</sub>P<sub>3</sub>S<sub>11</sub> 0.151 to 0.179 eV (AIMD: 0.187 eV):
  all below the AIMD value, and not separated from one another.
- **One run and three seeds.** Fitted one by one, the three seeds give, for
  Li<sub>6</sub>PS<sub>5</sub>Cl, 0.304, 0.302 and 0.389 eV with this work
  (0.343 ± 0.024 eV pooled) and 0.398, 0.332 and 0.279 eV with the authors'
  EnvTok model (0.347 ± 0.027 eV pooled); for
  Li<sub>10</sub>GeP<sub>2</sub>S<sub>12</sub>, 0.193, 0.128 and 0.150 eV
  (0.159 ± 0.019 eV pooled) and 0.162, 0.147 and 0.173 eV (0.160 ± 0.018 eV
  pooled). The other six models have one run per temperature in the Materials
  Project cells, so a difference between two of them there is one run against
  one run, and their errors are larger than those of the two models with three
  seeds for that reason (for Li<sub>10</sub>GeP<sub>2</sub>S<sub>12</sub>, 0.024
  to 0.025 eV against 0.018 and 0.019 eV).
- **β-Li<sub>3</sub>PS<sub>4</sub>.** In the Materials Project cell every model
  is at 1.9 to 7.5 times the AIMD diffusivity at 498 K. That AIMD value belongs
  to a cell 7 % larger, so the like-for-like comparison is the one in the cells
  of the AIMD runs. There, MACE-OMAT-0 is at 1.18 to 1.46 times the AIMD
  diffusivity at the four temperatures and gives 0.454 ± 0.033 eV, where the
  AIMD diffusivities fitted by the same code give 0.474 ± 0.016 eV. The seven
  1 % models form two groups there that do not follow the selection method: this
  work and random draws 1 and 4 at 1.80 to 2.15 times AIMD at 498 K, with 0.394
  to 0.419 eV; the authors' EnvTok model, DIRECT and random draws 2 and 3 at
  6.95 to 8.58 times, with 0.221 to 0.240 eV. At 498 K each is the mean of three
  seeds, and every single seed lies with its group (1.5 to 2.3 and 6.1 to 9.2
  times; `diffusion_runs.csv`). From 548 K up the first group is as close to
  AIMD as MACE-OMAT-0 (0.96 to 1.38 times against 1.18 to 1.46), and at 498 K
  the one-sigma range of MACE-OMAT-0 (1.13 to 1.72) overlaps those of the two
  random draws of that group.
- **The cell.** From the Materials Project cell to the AIMD cells the ratio at
  498 K falls for this work (3.70 to 2.15), random draw 1 (4.24 to 1.84) and
  MACE-OMAT-0 (3.12 to 1.39), rises for random draw 2 (4.63 to 8.58), and stays
  within its one-sigma range for the other four models. In the Materials Project
  cell it is a fit over 500 to 650 K read at 498 K, from one run per temperature
  for six of the models. The two groups belong to the AIMD cells: in the
  Materials Project cell the seven 1 % models lie at 1.87, 3.70, 4.24, 4.63,
  6.41, 6.85 and 7.48 times the AIMD diffusivity, random draw 2 between the two.

The numbers are in [results/diffusion/](results/diffusion) (`transport_fits.csv`,
`transport_windows.csv`, `transport_vs_aimd_D.csv`, and `diffusion_summary.json`
for the single seeds); the protocol and every comparison are in
[docs/RESULTS.md](docs/RESULTS.md#li-ion-transport).

## What this does not show

- **One training.** This work is one model from one seed. The DIRECT and random
  models are the authors'. The gap between the two EnvTok trainings mixes
  implementation, early-stopping set and seed, and no model was trained here on
  the DIRECT or random subsets. The noise scale is the spread of four draws:
  the p-values assume that a single model scatters as one of them does, and they
  are not corrected for the number of metrics.
- **One level of theory.** Everything is PBE with the Materials Project's Hubbard
  U. Nothing here is relabelled, and the cost proxy is not a timing.
- **MatPES is PBE without U.** The energy MAE of every OMat24-trained model is
  4.6 to 6.8 times larger on MatPES bulk than on held-out OMat24 (128 against
  25 meV/atom for this work, 118 against 17 for MACE-OMAT-0), so only forces are
  compared. The excess is largest on the metals with U, oxygen and fluorine, but
  the two sets differ in more than U and it cannot be assigned to U alone. For
  the two EnvTok models the forces show no such excess once the element
  proportions are matched ([docs/MATPES.md](docs/MATPES.md)).
- **Li transport.** Ordered Materials Project cells; runs of 100 ps (200 ps in
  the cells of the AIMD runs), with three velocity seeds only where the section
  above says so and one run elsewhere; a hop distance of 3 Å for every material
  in the error estimate; a Haven ratio of 1; and for
  Li<sub>6</sub>PS<sub>5</sub>Cl and Li<sub>3</sub>InCl<sub>6</sub> AIMD
  references in other cells. For β-Li<sub>3</sub>PS<sub>4</sub> no model was
  run at its own equilibrium volume: the static pressure of the starting
  structure (`pressure_GPa` of `transport_runs.csv`) is 0.4 to 1.4 GPa in the
  Materials Project cell and −1.8 to −3.5 GPa in the cells of the AIMD runs,
  depending on the model. Those cells take the lattice parameters of the AIMD
  runs, not their supercell, and the runs start from the Materials Project
  structure strained to them, after 10 ps of equilibration. In the four models
  closest to AIMD at 498 K (this work, random draws 1 and 4, MACE-OMAT-0) Li
  moves about one hop distance within the fit window (a mean squared
  displacement of 6.3 to 10.5 Å² in the seed that moved least, against 9 Å² for
  one hop), and their diffusivities carry errors of 15 to 17 %, against 9 to
  10 % for the other four. The two groups in β-Li<sub>3</sub>PS<sub>4</sub> are
  observed, not explained.

## Use the model

The weights are attached to the
[v1.0.0 release](https://github.com/E1582271-dotcom/MACE-Envtok/releases/tag/v1.0.0)
as `mace-envtok-1.0.0.pt` (35 MB): the best epoch of the run, with which every
reported number was computed. They cover the 68 elements Z = 1–56 and 72–83.

```python
import envtok_mace

atoms.calc = envtok_mace.load_calculator("mace-envtok-1.0.0.pt")  # any ASE Atoms; CPU, float64
```

The calculator works with MatCalc and other ASE-based tools, and
`envtok-mace export-mace` writes the weights as a mace-torch model file for
`MACECalculator` and LAMMPS: [docs/USAGE.md](docs/USAGE.md). Intended use, limits
and speed: [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## Reproduce

```bash
uv sync                          # Python 3.12, torch 2.7.1, e3nn 0.4.4 (+ mace-torch for the tests)
uv run pytest                    # unit, parity, distributed, analysis and figure tests
uv run envtok-mace paired        # paired statistics and the noise floor, from results/
uv run envtok-mace transport     # Li transport with errors, from results/diffusion/
uv run envtok-mace figures       # every figure, from results/
```

Every benchmark number on this page comes from a file in [results/](results), and
[docs/REPRODUCE.md](docs/REPRODUCE.md) maps each figure and table to its command
and inputs. The subset census (`envtok-mace subsets`) needs the authors' id lists
and, for the cell sizes and the cost proxy, the structures extracted from OMat24
(`scripts/nscc/extract_subsets.pbs`). Training and the benchmarks run on a GPU
cluster: [docs/NSCC.md](docs/NSCC.md). Training data are not redistributed: the
subsets are rebuilt from [OMat24](https://huggingface.co/datasets/facebook/OMAT24)
(CC BY 4.0) with the ids the authors published on
[Zenodo](https://doi.org/10.5281/zenodo.23137852).

## Implementation

- **The model** is written without importing mace-torch and follows its
  conventions, so that its weights load: with the authors' weights the two agree
  to within 4e-13 eV/Å on forces in float64 ([docs/PARITY.md](docs/PARITY.md)). e3nn and cuEquivariance
  provide the equivariant primitives.
- **Training** ran on 8 A100 GPUs for 21.7 h (173 GPU-hours), with early stopping
  at epoch 696. Losses are normalised across all ranks, so 8 GPUs give the same
  updates as one GPU with 8-step gradient accumulation (1.5e-8 relative), and a
  run can resume on another number of GPUs. A training step reaches 94 % of
  mace-torch's throughput with the same GPU kernels.
- **Benchmarks beyond the paper**: accuracy per element and sub-dataset, diatomic
  curves, equations of state, NVE drift, phonons and thermal conductivity, WBM
  relaxations. The pipelines for the last two reproduce the published values of
  MACE-MPA-0.

Details: [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md) and
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Repository layout

```
src/envtok_mace/   data/ model/ train/ eval/ bench/ analysis/ plots/, and the CLI
configs/train/     training configurations (CPU debug, 8-GPU pilot, full run)
scripts/           data download and cluster job scripts
tests/             unit, parity, distributed, analysis and figure tests; 40 OMat24 structures as fixtures
docs/              results in full, subsets, implementation, usage, protocols, reproduction
results/           every reported number and figure, small files only
```

## Related projects

A standalone part of a computational portfolio on sulfide solid electrolytes by the same author:

- [Solid-Electrolyte-Screening](https://github.com/E1582271-dotcom/Solid-Electrolyte-Screening) screens all 21,712 Li-containing Materials Project entries down to 62 candidate Li–S compositions.
- [Solid-Electrolyte-MLIP-MD](https://github.com/E1582271-dotcom/Solid-Electrolyte-MLIP-MD) classifies those 62 compositions with MACE-MP-0 molecular dynamics under a pre-registered protocol (11 fast conductors).
- [Solid-Electrolyte-Inverse-Design](https://github.com/E1582271-dotcom/Solid-Electrolyte-Inverse-Design) generates Li–P–S structures outside the Materials Project with MatterGen (43 stable, unique and novel; not yet simulated).
- [MLIP-fine-tune](https://github.com/E1582271-dotcom/MLIP-fine-tune) compares universal and DFT-fine-tuned potentials with DFT and AIMD for Li transport in Li<sub>6</sub>PS<sub>5</sub>Cl.

## Citation

If you use this code, please cite it with the metadata in
[CITATION.cff](CITATION.cff), which GitHub shows as "Cite this repository".
Please also cite the paper it re-trains:

- E. Moerman, I. Poltavsky, A. Charkin-Gorbulin, A. Tkatchenko. *Atoms that Matter:
  Largest Materials Datasets Are 99% Redundant, and Local Chemistry Can Guide the
  Required 1%.* arXiv:2610.14392 (2026).
  Code: https://github.com/em819/omat24-chemenv-subset

The other works used:

- I. Batatia et al. *MACE: Higher Order Equivariant Message Passing Neural Networks
  for Fast and Accurate Force Fields.* NeurIPS 2022. https://github.com/ACEsuit/mace
- L. Barroso-Luque et al. *Open Materials 2024 (OMat24) Inorganic Materials Dataset
  and Models.* arXiv:2410.12771 (2024).
- J. Qi, T. W. Ko, B. C. Wood, T. A. Pham, S. P. Ong. *Robust training of machine
  learning interatomic potentials with dimensionality reduction and stratified
  sampling (DIRECT).* npj Comput. Mater. 10, 43 (2024).
- A. D. Kaplan et al. *A Foundational Potential Energy Surface Dataset for
  Materials (MatPES).* arXiv:2503.04070 (2025).
- MatCalc and MatCalc-Bench: https://github.com/materialyzeai/matcalc
- S. P. Ong et al. *Python Materials Genomics (pymatgen).* Comput. Mater. Sci. 68,
  314 (2013).
- MLIP Arena: the stability benchmark (RM24 structures), the diatomic and
  equation-of-state tasks and their WBM set:
  https://huggingface.co/datasets/atomind/mlip-arena
- J. Riebesell et al. *Matbench Discovery – A framework to evaluate machine
  learning crystal stability predictions.* arXiv:2308.14920. Its κ_SRME task and
  WBM relaxation protocol are used here: https://github.com/janosh/matbench-discovery
- B. Póta, P. Ahlawat, G. Csányi, M. Simoncelli. *Thermal conductivity predictions
  with foundation atomistic models.* arXiv:2408.00755 (2024).
- A. Togo, L. Chaput, T. Tadano, I. Tanaka. *Implementation strategies in phonopy
  and phono3py.* J. Phys.: Condens. Matter 35, 353001 (2023).
- H.-C. Wang, S. Botti, M. A. L. Marques. *Predicting stable crystalline compounds
  using chemical similarity (WBM).* npj Comput. Mater. 7, 12 (2021).
- A. Dembitskiy et al. *Benchmarking machine learning models for predicting lithium
  ion migration (LiTraj).* npj Comput. Mater. 11, 131 (2025),
  doi:10.1038/s41524-025-01571-z
- X. He, Y. Zhu, A. Epstein, Y. Mo. *Statistical variances of diffusional
  properties from ab initio molecular dynamics simulations.* npj Comput. Mater. 4,
  18 (2018).
- The AIMD references, among them Ong et al. (2013) and Mo et al. (2012) for
  Li<sub>10</sub>GeP<sub>2</sub>S<sub>12</sub>, Chu et al. (2016) for
  Li<sub>7</sub>P<sub>3</sub>S<sub>11</sub> and Žguns and Yildiz (2022) for
  β-Li<sub>3</sub>PS<sub>4</sub>, are listed with their DOIs in
  [results/diffusion/literature_aimd.csv](results/diffusion/literature_aimd.csv)
  and [literature_aimd_D.csv](results/diffusion/literature_aimd_D.csv).

## Acknowledgements

The computational work for this project was performed on resources of the
National Supercomputing Centre, Singapore (https://www.nscc.sg). The comparison
models, subset ids and benchmark results are the authors' public release on
Zenodo (CC BY 4.0).

## License

The code is released under the MIT license ([LICENSE](LICENSE)). The trained
weights are released under CC BY 4.0, like the OMat24 data they were trained on.
Datasets and third-party results keep their own licenses. The test fixtures are
OMat24 structures (CC BY 4.0).
