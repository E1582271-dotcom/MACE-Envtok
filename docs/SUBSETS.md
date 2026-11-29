# The six training subsets

The paper compares three ways of choosing about 1 % of OMat24: its EnvTok
descriptors, DIRECT sampling and random draws. Its authors published the structure
ids of six subsets on [Zenodo](https://doi.org/10.5281/zenodo.23137852): one
EnvTok subset, one DIRECT subset and four random draws, each with about 6.5
million atoms. This page says what the six lists contain.

The paper fixes the budget "in atoms rather than structures, because the number of
atoms governs both the cost of DFT labels and the cost of training" (its Methods).
The tables below show what equal atoms leave unequal.

`envtok-mace subsets` writes the census of this page to
[results/subsets/](../results/subsets), and `envtok-mace scaling` the
[data-scaling tables](#how-far-random-data-go):

- **From the id lists alone:** structures, parent materials, prototypes, space
  groups, OMat24 sub-datasets and overlaps (`census.csv`, `sources.csv`,
  `overlap.csv`).
- **From the structures** (`--frames`): atoms, cell sizes, force magnitudes,
  elements and a proxy for the cost of relabelling (`cells.csv`, `forces.csv`,
  `elements.csv`, `relabel_cost.csv`). The structures of the EnvTok subset are
  the training set; those of the DIRECT and random subsets are extracted from
  OMat24 by `scripts/nscc/extract_subsets.pbs`.

In the tables, the random column gives the range over the four draws. No model
was trained here on the DIRECT or random subsets: the models trained on them are
the authors' ([RESULTS.md](RESULTS.md)).

## Contents

- [Size: atoms, structures and labels](#size-atoms-structures-and-labels)
- [Cell sizes](#cell-sizes)
- [OMat24 sub-datasets](#omat24-sub-datasets)
- [Parents, prototypes and space groups](#parents-prototypes-and-space-groups)
- [Overlap between the lists](#overlap-between-the-lists)
- [Force magnitudes](#force-magnitudes)
- [What relabelling would cost](#what-relabelling-would-cost)
- [Where the redundancy sits](#where-the-redundancy-sits)
- [How far random data go](#how-far-random-data-go)
- [The DIRECT subset](#the-direct-subset)

<p align="center">
  <img src="../results/figures/subsets.svg" width="100%"
       alt="Four panels: number of structures in the EnvTok, DIRECT and random subsets; distribution of atoms per cell; shares of the OMat24 sub-datasets; and relabelling cost proxies relative to a random subset">
</p>

*The three kinds of subset at about 6.5 million atoms each. Structures in the
subset (a). Share of structures against the number of atoms in the cell (b). Share
of structures by kind of OMat24 sub-dataset, with the share of 3,000 K AIMD frames
printed (c). Relabelling relative to a random subset: the number of calculations
and three cost proxies (d). The random subsets are drawn as the mean of the four
draws.*

## Size: atoms, structures and labels

Each structure carries one energy label and one stress label, and each atom one
force label. So at equal atoms the subsets have the same number of force labels
and different numbers of energy and stress labels, and an epoch at a fixed batch
of structures has a different number of optimiser steps
([census.csv](../results/subsets/census.csv)).

| | EnvTok | DIRECT | Random (4 draws) |
|---|---|---|---|
| Structures | 795,721 | 458,754 | 356,247–356,249 |
| Atoms | 6,566,253 | 6,532,238 | 6,496,886–6,513,135 |
| Atoms per structure, mean | 8.25 | 14.24 | 18.24–18.28 |
| Atoms per structure, median | 7 | 10 | 10 |
| Atoms per structure, 90th percentile | 14 | 24 | 60 |
| Energy and stress labels, relative to random | 2.23 | 1.29 | 1.00 |
| Force labels, relative to random | 1.009 | 1.004 | 0.999–1.001 |
| Optimiser steps per epoch at 1,024 structures | 777 | 448 | 347 |

The EnvTok subset has 2.2 times the structures of a random subset, and so 2.2
times the energy and stress labels and the optimiser steps per epoch. The DIRECT
subset has 1.3 times.

## Cell sizes

Shares of structures and of atoms by the number of atoms in the cell
([cells.csv](../results/subsets/cells.csv), which has one row per size up to 20
atoms).

| Atoms in the cell | Structures: EnvTok | DIRECT | Random | Atoms: EnvTok | DIRECT | Random |
|---|---|---|---|---|---|---|
| 1 to 5 | 45.7 % | 38.3 % | 29.7–29.8 % | 23.5 % | 12.3 % | 7.0–7.1 % |
| 6 to 10 | 29.0 % | 25.9 % | 23.6–23.7 % | 32.2 % | 16.8 % | 11.6–11.7 % |
| 11 to 20 | 24.5 % | 25.6 % | 30.3–30.5 % | 40.5 % | 26.8 % | 24.8–25.0 % |
| 21 to 50 | 0.4 % | 1.2 % | 1.6–1.7 % | 1.3 % | 2.5 % | 2.5–2.6 % |
| 51 to 100 | 0.3 % | 9.0 % | 14.5–14.6 % | 2.6 % | 41.5 % | 53.6–53.8 % |
| More than 100 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 0.1 % | 0.1 % |

Cells of 51 to 100 atoms hold more than half of the atoms of a random subset and
2.6 % of the atoms of the EnvTok subset.

## OMat24 sub-datasets

OMat24 has eleven sub-datasets, read here from the structure ids and grouped in
four kinds ([sources.csv](../results/subsets/sources.csv), which lists the eleven
separately).

| Kind of sub-dataset | Structures: EnvTok | DIRECT | Random | Atoms: EnvTok | DIRECT | Random |
|---|---|---|---|---|---|---|
| AIMD, 1,000 K | 43.4 % | 42.0 % | 40.6–40.8 % | 30.7 % | 18.6 % | 16.9–17.1 % |
| AIMD, 3,000 K | 0.3 % | 8.7 % | 14.1–14.2 % | 2.4 % | 39.8 % | 52.0–52.2 % |
| Rattled (six sub-datasets) | 38.5 % | 39.1 % | 34.9–35.1 % | 55.7 % | 36.7 % | 26.7–26.8 % |
| Rattled and relaxed | 17.8 % | 10.2 % | 10.0–10.2 % | 11.3 % | 4.9 % | 4.1–4.2 % |

The EnvTok subset holds 2,545 frames of 3,000 K AIMD, the DIRECT subset 39,849
and the random subsets 50,342 to 50,590.

## Parents, prototypes and space groups

An OMat24 structure id names the parent material, its anonymous formula (the
prototype here), its space group and its sub-dataset. The effective number of a
set of classes is the exponential of its Shannon entropy: the number of equally
used classes that would be as diverse
([census.csv](../results/subsets/census.csv)).

| | EnvTok | DIRECT | Random (4 draws) |
|---|---|---|---|
| Parent materials | 563,262 | 271,354 | 310,548–310,632 |
| Frames per parent, mean | 1.41 | 1.69 | 1.15 |
| Parents with one frame | 72.0 % | 73.4 % | 87.0 % |
| Most frames of one parent | 17 | 53 | 6–7 |
| Prototypes (anonymous formulas) | 754 | 1,027 | 1,030–1,084 |
| Prototypes, effective number | 17.0 | 13.2 | 19.9–20.1 |
| Space groups | 184 | 197 | 196–203 |
| Space groups, effective number | 28.6 | 20.5 | 32.4–32.5 |

## Overlap between the lists

The number of structures two lists share is set against the number expected if
both were drawn at random from the 64,648,643 OMat24 training frames that are left
after the authors' element filter ([overlap.csv](../results/subsets/overlap.csv)).
The excess is given in standard deviations of a Poisson count.

| Pair | Shared | Expected by chance | Shared / expected | Excess (SD) |
|---|---|---|---|---|
| EnvTok and DIRECT | 6,191 | 5,647 | 1.10 | +7.2 |
| EnvTok and a random subset (4 pairs) | 4,308–4,481 | 4,385 | 0.98–1.02 | −1.2 to +1.5 |
| DIRECT and a random subset (4 pairs) | 2,447–2,592 | 2,528 | 0.97–1.03 | −1.6 to +1.3 |
| Two random subsets (6 pairs) | 1,947–2,011 | 1,998 | 0.97–1.01 | −1.1 to +0.3 |

- The EnvTok and DIRECT subsets share 6,191 structures, against 5,647 expected by
  chance: 0.8 % of the EnvTok subset and 1.3 % of the DIRECT subset.
- The four random lists share 35 ids by construction. These are kept out of the
  chance estimate for the pairs of random subsets.

## Force magnitudes

The norm of the DFT force on each atom
([forces.csv](../results/subsets/forces.csv)).

| | EnvTok | DIRECT | Random (4 draws) |
|---|---|---|---|
| Mean force norm (eV/Å) | 2.36 | 2.54 | 2.04–2.05 |
| Median force norm (eV/Å) | 1.14 | 1.30 | 1.13–1.14 |
| Atoms above 0.1 eV/Å | 96.9 % | 97.4 % | 97.2–97.3 % |
| Atoms above 1 eV/Å | 55.0 % | 60.4 % | 55.4–55.5 % |
| Atoms above 5 eV/Å | 11.1 % | 10.4 % | 7.4–7.5 % |
| Atoms above 10 eV/Å | 3.61 % | 3.55 % | 2.62–2.67 % |
| Atoms above 50 eV/Å | 0.057 % | 0.138 % | 0.054–0.056 % |

## What relabelling would cost

A subset chosen at one level of theory could be relabelled at a higher one. The
number of calculations is the number of structures. What each calculation costs
depends on the cell, so the census adds a proxy
([relabel_cost.csv](../results/subsets/relabel_cost.csv)).

For every structure it takes the k-point mesh that VASP generates at a fixed
`KSPACING` (0.22 Å⁻¹, the MatPES setting), n_i = max(1, ceil(|b_i| / KSPACING))
along each reciprocal vector, before any symmetry reduction. With k the number of
k-points and N the number of atoms, the work of a plane-wave code per k-point
grows as N² where applying the Hamiltonian dominates (bands times grid points) and
as N³ where orthogonalisation does, and exact exchange couples pairs of k-points.
So the proxy sums k N², k N³ and k² N³ over a subset. For a semi-local or
meta-GGA functional such as r2SCAN the first and the third apply, and for cells
of this size (8 to 18 atoms on average, at most 100) the first; the second is
for hybrid functionals.

| Relative to a random subset | EnvTok | DIRECT | Random (4 draws) |
|---|---|---|---|
| Calculations | 2.23 | 1.29 | 1.000 |
| k-points before symmetry | 2.97 | 1.32 | 0.999–1.001 |
| k N², Hamiltonian application | 0.87 | 0.96 | 0.998–1.002 |
| k² N³, exact exchange | 0.79 | 0.94 | 0.998–1.002 |
| k N³, orthogonalisation | 0.23 | 0.80 | 0.997–1.004 |

A structure of the EnvTok subset has 312 k-points on average, one of the DIRECT
subset 241 and one of a random subset 235.

**What the proxy leaves out.** It is not a prediction of core-hours. It leaves out
symmetry, the number of electrons per atom, the number of SCF steps and vacuum.
So only ratios between subsets mean anything, and the spread between the three
regimes, 0.23 to 0.87 for the EnvTok subset, says how far the answer depends on
the regime. Nothing was relabelled here, and no calculation was timed.

## Where the redundancy sits

Per OMat24 sub-dataset: its share of the atoms of the EnvTok training set and of
the 591,981 held-out frames, and the force MAE of three models on its held-out
frames. A sub-dataset that is rare in training and common in the held-out set, yet
predicted no worse than the others, is redundant
([redundancy_by_source.csv](../results/subsets/redundancy_by_source.csv)).

| Sub-dataset | Share of training atoms | Share of held-out atoms | Held-out / training | Force MAE (meV/Å): this work | Authors, EnvTok | MACE-OMAT-0 | This work / MACE-OMAT-0 | Authors, EnvTok / MACE-OMAT-0 |
|---|---|---|---|---|---|---|---|---|
| `aimd-from-PBE-1000-npt` | 16.2 % | 8.5 % | 0.52 | 79.4 | 82.4 | 58.1 | 1.37 | 1.42 |
| `aimd-from-PBE-1000-nvt` | 14.4 % | 8.3 % | 0.58 | 80.4 | 83.2 | 58.6 | 1.37 | 1.42 |
| `aimd-from-PBE-3000-npt` | 1.2 % | 22.7 % | 19.09 | 104.0 | 106.7 | 80.2 | 1.30 | 1.33 |
| `aimd-from-PBE-3000-nvt` | 1.2 % | 29.3 % | 23.99 | 106.1 | 108.8 | 81.8 | 1.30 | 1.33 |
| `rattled-1000` | 18.8 % | 8.3 % | 0.44 | 138.2 | 141.1 | 109.5 | 1.26 | 1.29 |
| `rattled-1000-subsampled` | 6.1 % | 3.0 % | 0.49 | 140.8 | 143.3 | 111.4 | 1.26 | 1.29 |
| `rattled-300` | 9.3 % | 4.9 % | 0.53 | 126.3 | 128.6 | 100.2 | 1.26 | 1.28 |
| `rattled-300-subsampled` | 5.4 % | 2.6 % | 0.48 | 140.7 | 143.0 | 111.6 | 1.26 | 1.28 |
| `rattled-500` | 9.9 % | 5.3 % | 0.54 | 129.8 | 132.7 | 102.8 | 1.26 | 1.29 |
| `rattled-500-subsampled` | 6.2 % | 3.0 % | 0.48 | 139.3 | 142.2 | 111.1 | 1.25 | 1.28 |
| `rattled-relax` | 11.3 % | 4.1 % | 0.36 | 113.3 | 116.4 | 86.2 | 1.31 | 1.35 |

The two 3,000 K AIMD sub-datasets hold 2.4 % of the training atoms and 52.0 % of
the held-out atoms. The force error of this work on them is 1.30 times that of
MACE-OMAT-0, inside the range of the other sub-datasets, 1.25 to 1.37.

<p align="center">
  <img src="../results/figures/redundancy.svg" width="100%"
       alt="Left: share of training and held-out atoms per kind of OMat24 sub-dataset, with the force error of this work relative to MACE-OMAT-0. Right: formation-energy MAE against the number of random training atoms, with the EnvTok and DIRECT models and the full-data model">
</p>

*The EnvTok training set against the held-out set, by kind of OMat24 sub-dataset,
with the force error of this work relative to MACE-OMAT-0 (a). Formation-energy
MAE of the authors' random subsets of three sizes, four draws each, of their
EnvTok and DIRECT models and of this work (b). The two EnvTok points are 0.2
meV/atom apart and drawn side by side.*

## How far random data go

Besides the 6.5-million-atom subsets, the authors trained MACE on smaller random
subsets of OMat24, about 0.92 and 1.8 million atoms with four draws each, and
published the MatCalc-Bench outputs of every model. `envtok-mace scaling` scores
them with the functions of this repository's MatCalc runner, so every metric is
defined as in [RESULTS.md](RESULTS.md#matcalc-bench-materials-properties). The
sizes are the authors' rounded figures. The random columns give the mean ±
standard deviation of the four draws
([data_scaling.csv](../results/matcalc/data_scaling.csv), one row per model, and
[data_scaling_summary.csv](../results/matcalc/data_scaling_summary.csv)).

| Metric | Random, 0.92 M atoms | Random, 1.8 M atoms | Random, 6.5 M atoms | Authors, EnvTok | This work | Authors, DIRECT | MACE-OMAT-0 |
|---|---|---|---|---|---|---|---|
| Formation-energy MAE (meV/atom) | 90.1 ± 3.2 | 77.3 ± 1.7 | 65.5 ± 2.4 | 62.7 | 62.9 | 74.3 | 56.0 |
| Bulk modulus, median signed error (%) | +3.0 ± 1.3 | +2.1 ± 0.9 | +2.7 ± 0.2 | +1.5 | +1.4 | +2.0 | +3.2 |
| Shear modulus, median signed error (%) | −14.7 ± 0.3 | −10.2 ± 1.0 | −5.7 ± 0.6 | −5.8 | −4.9 | −8.0 | +1.4 |
| Bulk modulus, median absolute error (%) | 10.5 ± 0.2 | 9.0 ± 0.2 | 7.3 ± 0.2 | 6.3 | 6.1 | 6.8 | 6.0 |
| Shear modulus, median absolute error (%) | 25.7 ± 0.3 | 21.0 ± 0.8 | 16.6 ± 0.3 | 16.7 | 15.1 | 18.6 | 11.8 |
| Heat capacity, median absolute error (%) | 1.28 ± 0.16 | 0.87 ± 0.03 | 0.69 ± 0.05 | 0.76 | 0.73 | 0.83 | 0.36 |
| Force softening, median (%) | 5.36 ± 0.20 | 4.39 ± 0.15 | 3.33 ± 0.13 | 3.77 | 3.63 | 3.90 | 2.40 |

The EnvTok and DIRECT subsets and this work have about 6.5 million atoms, and
MACE-OMAT-0 was trained on all of OMat24. On every metric but the signed
bulk-modulus error, the two smaller random sizes differ from the value at 6.5
million atoms by more than the larger of the two standard deviations
(`within_one_sd_of_largest`). The last step, to all of OMat24, is smaller than
the one before it for the formation energy (9.4 after 11.9 meV/atom), the
softening and the bulk modulus, and as large or larger for the absolute
shear-modulus error (4.8 after 4.4 percentage points) and the heat capacity (0.33
after 0.18). The formation energy is taken against MatPES-PBE elemental
references, without Hubbard U, so part of what remains at full data is the level
of theory.

## The DIRECT subset

The DIRECT subset was built by the paper's authors, and the model trained on it is
theirs. Its results are in [RESULTS.md](RESULTS.md). It was built as follows.

- **Features.** 128-dimensional structure features of the matgl checkpoint
  `M3GNet-Eform-MP-2018.6.1`. This checkpoint was the default encoder of the maml
  reference implementation until October 2026. The DIRECT paper (Qi et al., npj
  Comput. Mater. 10, 43, 2024) reports a model trained on the 2019.4.1 Materials
  Project data.
- **Reduction.** The features are standardised and reduced to 21 principal
  components by Kaiser's rule, which keep 82 % of the variance.
- **Clustering.** BIRCH into 116,500 requested clusters, of which 116,328 are
  non-empty, at a threshold of 0.1092 found by bisection.
- **Selection.** k = 4 structures per cluster, chosen to reach about 460,000
  structures: 458,754 structures and 6,532,238 atoms. Within a cluster the
  structures are taken by distance rank from the centroid (the `center`
  criterion, as in the DIRECT paper). The `smallest` criterion, which takes the
  structures with the fewest atoms and which MatPES used, was not used; it would
  give smaller cells, so the cell sizes and relabelling proxies of the DIRECT
  subset above belong to this criterion.
- **Stages.** It is single-stage, as in the DIRECT paper. MatPES used a two-stage
  scheme: structure features first, then atomic features within clusters.
- **One subset, one model.** There is one DIRECT subset and one model trained on
  it.
- **Reproducibility.** BIRCH depends on the order of the rows, so only the
  deposited id list reproduces the subset.

These numbers measure this configuration of DIRECT on OMat24.
