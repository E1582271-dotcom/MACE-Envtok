# Results in full

Every benchmark of this repository, with its tables and figures. The comparison
models are the authors' released ones, scored by the same code as ours. Every
number here comes from a file in [results/](../results), named where the number is
given, and `envtok-mace figures` redraws every figure from those files.

- Protocols: [BENCHMARKS.md](BENCHMARKS.md) and [MATPES.md](MATPES.md).
- The six training subsets: [SUBSETS.md](SUBSETS.md).
- The command and the input files behind each table and figure:
  [REPRODUCE.md](REPRODUCE.md).

The models are named as follows. *This work* is the model of this repository,
trained once on the EnvTok subset. *Authors, EnvTok*, *DIRECT* and *random 1–4*
are the six models the paper's authors trained and released, one per subset.
*MACE-OMAT-0* is the public model trained on all of OMat24. Not every benchmark
was run for every model:

| Benchmark | This work | Authors, EnvTok | Authors, DIRECT and random 1–4 | MACE-OMAT-0 | MACE-MPA-0 |
|---|---|---|---|---|---|
| Held-out OMat24, MatPES, MatCalc-Bench, MD stability, nebDFT2k | yes | yes | yes | yes | no |
| Per-structure accuracy, diatomics, equation of state, NVE drift | yes | yes | no | yes | no |
| Latent-space distance | yes | yes | no | no | no |
| Thermal conductivity, WBM relaxations | yes | yes | no | yes | pipeline check |
| Li-ion transport | yes | yes | yes | yes | no |

## Contents

- [How to read the comparisons](#how-to-read-the-comparisons)
- [Accuracy against DFT](#accuracy-against-dft)
- [OMat24 held-out](#omat24-held-out-in-distribution)
- [MatPES](#matpes-dataset-shift-and-out-of-distribution)
- [MatCalc-Bench](#matcalc-bench-materials-properties)
- [MD stability](#md-stability)
- [Li-ion migration barriers](#li-ion-migration-barriers-nebdft2k)
- [Error and distance from the training data](#error-and-distance-from-the-training-data)
- [Physical sanity](#physical-sanity)
- [Phonons and thermal conductivity](#phonons-and-thermal-conductivity)
- [WBM relaxations](#wbm-relaxations)
- [Li-ion transport](#li-ion-transport)

<p align="center">
  <img src="../results/figures/overview.svg" width="100%"
       alt="Six panels comparing this work with the authors' EnvTok, DIRECT and random-subset models and with MACE-OMAT-0: force MAE on held-out OMat24, median force MAE on MatPES bulk and non-bulk, median absolute shear-modulus error, share of MD runs that diverged, and Li barrier MAE on the common hops, with the spread of the random subsets as a grey band">
</p>

*This work and the authors' released subset models on six benchmarks.
MACE-OMAT-0, trained on all of OMat24, is the dashed reference. The small grey
dots are the authors' four random subsets. The grey band is the 95 % prediction
band for one more random draw: their mean ± 3.56 standard deviations. In panels e
and f the band covers most of the axis: there, four draws do not say where a fifth
would fall. Panel d shows the median absolute shear-modulus error, and panel f the
barrier MAE on the hops that all eight models converged, in hosts without Hubbard
U. The lines in e and f are 95 % intervals: an exact binomial interval for the
diverged runs, and a bootstrap over host structures for the barriers. The tags
give the distance of the test data from the training data: in distribution (ID),
dataset shift, or out of distribution (OOD).*

## How to read the comparisons

Each subset has one model. This work is one training of the EnvTok subset, and the
authors trained one model on each of their six subsets. A difference between two
models therefore mixes the selection method with the randomness of one training.
Two scales in the files say how large the second part is.

- **The spread of the random subsets.** The authors' four random subsets were
  trained by one protocol. The standard deviation (SD) of a metric over the four
  models mixes the draw of the subset with the randomness of training.
- **The gap between the two trainings.** This work and the authors' EnvTok model
  are two trainings on the same structures, by different code and with a different
  early-stopping set. Their difference measures how much a re-training moves a
  metric.

`envtok-mace paired` reads every difference in units of that standard deviation
and tests it with a Student t distribution on 3 degrees of freedom, one fewer than
the four draws ([results/paired/noise_floor.csv](../results/paired/noise_floor.csv)).

- **One model against the mean of the four random models.** The difference is
  divided by SD √(1 + 1/4). It differs at the two-sided 5 % level beyond 3.56 SD.
- **Two single models:** the two EnvTok trainings, or EnvTok against DIRECT. The
  difference is divided by SD √2, and the 5 % level is at 4.50 SD.
- **Why not two standard deviations.** With four draws, one more random draw falls
  outside their mean ± 2 SD 17 % of the time.
- **Assumption.** A single model is taken to scatter like one random-subset model:
  normally, with the same variance. For two trainings of one subset this overstates
  the noise, because the spread of the random models also contains the draw of the
  subset. That test is conservative for two trainings by one protocol. The two
  trainings here also differ in code and early-stopping set, and this work is the
  better of the two on 14 of the 16 summary metrics: the gap is a shift between
  two protocols, not scatter about one.
- **Distinguishable, resolved.** The two EnvTok trainings are called
  distinguishable where their p-value is below 0.05. A difference between two
  selections is called resolved where its p-value is below 0.05 and it is larger
  than the gap between the two EnvTok trainings: a difference smaller than what a
  second training of one subset moves cannot be credited to the subset.
- **Per metric.** The 5 % level holds for one metric at a time. It is not
  corrected for the number of metrics.
- **Direction.** Every difference between selections says which side is better,
  whatever the direction of the metric.

The table below is [results/paired/scoreboard.md](../results/paired/scoreboard.md).
Its last three columns give differences in standard deviations of the four random
subsets with their two-sided p-values. "Better" and "worse" refer to the authors'
EnvTok model.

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

On the held-out force MAE, for example, the four random subsets have a standard
deviation of 0.72 meV/Å. The two EnvTok trainings differ by 2.73 meV/Å, 3.8 SD,
which is not distinguishable at the 5 % level (p = 0.075). The authors' EnvTok
model is 4.69 meV/Å below the mean of their random subsets, 6.5 SD (p = 0.010),
and that is more than the gap between the two trainings, so it is resolved.

[results/paired/summary.json](../results/paired/summary.json) counts the outcomes
over sixteen summary metrics. They are the first fourteen rows of
[results/tables/id_ood_summary.csv](../results/tables/id_ood_summary.csv) and the
two Li-barrier rows on the common hops; the barrier rows on each model's own hops
are not among them.

- **The two EnvTok trainings** are distinguishable on 2 of the 16: the held-out
  energy MAE (5.1 SD, p = 0.036), and the pooled mean of the MatPES bulk force
  error (6.2 SD, p = 0.022), a row that the table itself marks as not robust.
- **The authors' EnvTok model against their random subsets** is resolved on 5,
  all with EnvTok better: energy, force and stress on held-out OMat24, the bulk
  modulus, and the median force error on MatPES bulk. The last one is borderline:
  3.566 SD against a threshold of 3.558, p = 0.0497. Of the 11 that are not
  resolved, EnvTok is the better one on 6 and the worse one on 5: the median force
  error on MatPES non-bulk (0.7 SD), the shear modulus (0.2 SD), the heat capacity
  (1.2 SD), the force softening (3.3 SD, p = 0.058) and the Li barriers on the
  common hops without U (0.8 SD).
- **The authors' EnvTok model against DIRECT** is resolved on 6. EnvTok is better
  on 5: energy, force and stress on held-out OMat24, the median force error on
  MatPES bulk and the formation energy. DIRECT is better on 1: the median force
  error on MatPES non-bulk (6.3 SD, p = 0.021). Of the 10 that are not resolved,
  EnvTok is the better one on 7 and DIRECT on 3: the pooled force error on MatPES
  non-bulk (0.05 SD), the MD completion (0.09 SD) and the Li barriers on the
  common hops without U (0.3 SD).

<p align="center">
  <img src="../results/figures/variance.svg" width="72%"
       alt="For fifteen metrics, three differences in units of the standard deviation of the four random subsets: between the two trainings of the EnvTok subset, between EnvTok and the random subsets, and between EnvTok and DIRECT, with the 5 % levels at 3.56 and 4.50 standard deviations and hollow markers where EnvTok is the worse of the two">
</p>

*Three differences per metric, in standard deviations of the four random subsets:
between the two trainings of the EnvTok subset, between the authors' EnvTok model
and their random subsets, and between it and DIRECT. The shading ends at 3.56 SD,
the 5 % level for one model against the random mean. The line at 4.50 SD is the
5 % level for two single models. A hollow marker means that the authors' EnvTok
model is the worse of the two. That is so against the random subsets on the MatPES
non-bulk force, the shear modulus, the heat capacity, the force softening and the
Li barriers without U, and against DIRECT on the MatPES non-bulk force, the MD
completion, the Li barriers without U and the MatPES non-bulk tail. Markers that
would coincide are stacked. The Li barriers are those on the common hops, and the
pooled MatPES means are left out.*

Where two models were scored on the same items (hops, structures or MD runs), the
sections below also compare them item by item:

- **Paired difference.** The difference of the two means, with a 95 % percentile
  bootstrap interval over 10,000 joint resamples of the structures (seed 0,
  [results/paired/settings.json](../results/paired/settings.json)).
- **Wilcoxon signed-rank test.** Two-sided, on the per-structure differences. It
  looks at the typical structure, where the mean is set by a few large errors.
- **Li barriers.** Hops in one host structure are not independent. The bootstrap
  therefore draws host structures, and the Wilcoxon test runs on the mean
  difference of each host.
- **Counts of MD runs.** Exact binomial (Clopper–Pearson) intervals, Fisher's
  exact test, the exact McNemar test on the runs where two models disagree, and
  exact permutation and rank tests. They use no random numbers.

Two kinds of rows are called "random" on this page. In the scoreboard it is the
mean ± standard deviation of the four models' values. In the MatCalc-Bench and
MD-stability tables it can also be the four models' structures or runs pooled, as
the paper reports them; each table says which.

## Accuracy against DFT

Every structure's predicted energy, forces and stress were saved next to its DFT
values, for three models on the 591,981 held-out OMat24 frames and on MatPES, then
reduced to the tables in [results/accuracy/](../results/accuracy). Their totals
reproduce the tables below to better than 1e-7 on OMat24 and 2e-5 on MatPES.

<p align="center">
  <img src="../results/figures/parity.svg" width="100%" alt="Predicted against DFT energy, force and stress on held-out OMat24, for three models">
</p>

*Predicted against DFT on held-out OMat24, coloured by the share of points in each
bin. The force axes are compressed around zero, because forces span five decades.
Stress here is the mean over the six independent components, which is why it is
higher than the nine-component mean in the table below.*
The same figure is available for
[MatPES bulk](../results/figures/parity_matpes_bulk.svg) and
[MatPES non-bulk](../results/figures/parity_matpes_non_bulk.svg).

<p align="center">
  <img src="../results/figures/element_errors.svg" width="100%" alt="Force MAE per element on a periodic table, and its ratio to the authors' EnvTok model">
</p>

*Force MAE per element on held-out OMat24. It is highest for C (281 meV/Å), N (254)
and Re (232), and lowest for Na (29), K (37) and Li (39). In all 63 elements with at
least 1,000 atoms, this work is at 0.95–0.99 times the authors' EnvTok model. Ar, Kr
and Xe have only 6, 66 and 40 atoms in this set, so they get no number
([per_element.csv](../results/accuracy/omat24_val90/per_element.csv)).*

<p align="center">
  <img src="../results/figures/error_by_source.svg" width="100%" alt="Force and energy MAE per OMat24 sub-dataset, and each sub-dataset's share of the training and held-out atoms">
</p>

*Errors per OMat24 sub-dataset. Force error is lowest on 1,000 K AIMD (79–80 meV/Å)
and highest on the rattled sets (113–141). Energy error stands out only on
`rattled-relax`: 45.9 meV/atom against 18.5–25.4 elsewhere. The 3,000 K AIMD frames
hold 52% of the held-out atoms and 2.4% of the training atoms, yet their force error
(104–106 meV/Å) is below that of every rattled set. With one training run, this
figure does not show why
([per_source.csv](../results/accuracy/omat24_val90/per_source.csv),
[training_sources.csv](../results/accuracy/omat24_val90/training_sources.csv)).*

<p align="center">
  <img src="../results/figures/error_vs_force.svg" width="100%" alt="Median force error against the size of the DFT force, on held-out OMat24, MatPES bulk and MatPES non-bulk">
</p>

*Median force error against the size of the DFT force. Around 1 eV/Å the median
relative error is 12% on held-out OMat24, 27% on MatPES bulk and 37% on non-bulk.
Below about 0.03 eV/Å on OMat24 and 0.18 eV/Å on MatPES, the error is as large as the
force itself. Atoms below 0.01 eV/Å are not drawn. On MatPES that bin holds 228,101
atoms. Their median force error is 0.012 meV/Å and their median relative error 5e5:
most of these DFT forces are zero to rounding, where a relative error says little
about accuracy (`force_magnitude.csv` in [results/accuracy/](../results/accuracy)).*

## OMat24 held-out (in distribution)

These 591,981 validation frames were used neither for training nor for model
selection. The table gives the MAE in meV/atom, meV/Å and meV/Å³
([val90_heldout_all.json](../results/eval/val90_heldout_all.json),
[val90_heldout_omat0.json](../results/eval/val90_heldout_omat0.json)).

| Model | Training data | Energy | Force | Stress |
|---|---|---|---|---|
| **This work, EnvTok subset** | 795,721 structures | 24.59 | 109.4 | 2.879 |
| Authors, EnvTok subset | same | 25.47 | 112.1 | 2.946 |
| Authors, random subsets (mean ± SD of 4 draws) | same number of atoms | 26.68 ± 0.17 | 116.8 ± 0.7 | 3.084 ± 0.019 |
| Authors, DIRECT subset | same number of atoms | 28.67 | 118.6 | 3.125 |
| MACE-OMAT-0 | all of OMat24 | 17.47 | 84.5 | 2.577 |

The authors selected their models on the full validation set, which contains
these frames, so this comparison favours them.

The two EnvTok trainings differ by 0.88 meV/atom, 2.73 meV/Å and 0.067 meV/Å³.
That is 5.1, 3.8 and 3.5 standard deviations of the four random subsets, with
p = 0.036, 0.075 and 0.090. At the 5 % level the two trainings are distinguishable
on the energy and not on the force or the stress
([noise_floor.csv](../results/paired/noise_floor.csv)).

## MatPES (dataset shift and out of distribution)

MatPES PBE 2025.2 is a different dataset. The 323,096 of its 433,189 structures
whose elements the models cover are used, binned as in the paper. The bulk structures resemble the training data. The non-bulk structures,
cells with a periodic dimensionality below 3, lie outside it. The table gives the
per-structure force MAE in meV/Å, as median / pooled mean
([results/matpes/tables/](../results/matpes/tables), `f_mae_comp_bulk.csv` and
`f_mae_comp_non_bulk.csv`).

| Model | Bulk (242,319) | Non-bulk (80,766) |
|---|---|---|
| **This work** | 110.1 / 143.3 | 240.4 / 320.7 |
| Authors, EnvTok | 112.6 / 148.6 | 251.7 / 3,904 |
| Authors, random (range of 4 draws) | 114.2–115.9 / 149.7–151.7 | 246.2–254.6 / 1,126–137,634 |
| Authors, DIRECT | 119.3 / 151.2 | 228.7 / 327.1 |
| MACE-OMAT-0 | 83.6 / 126.4 | 158.9 / 275.4 |

<p align="center">
  <img src="../results/figures/matpes_tail.svg" width="100%" alt="Share of atoms in structures whose force error exceeds a threshold, for MatPES bulk and non-bulk">
</p>

*The tail of the error distribution: the share of atoms in structures whose
force MAE exceeds the value on the x axis. On non-bulk structures, the authors'
EnvTok model and the random subsets keep a long tail of structures where the
forces blow up. This work and DIRECT have far fewer.*

The pooled non-bulk mean is set by these few structures. Across the four random
subsets it varies more than 100-fold, so the medians are the comparable numbers.

- **The tail in numbers.** This work has 1,481 atoms with a force error above
  10 eV/Å, against 4,693 for the authors' EnvTok model
  ([rerun_check.json](../results/matpes/rerun_check.json)). The share of non-bulk
  atoms in structures whose force MAE exceeds 10 eV/Å is 0.020 % for this work,
  0.47 % for the authors' EnvTok model, 0.037 % for DIRECT and 0.29 to 1.16 % for
  the four random subsets. On this share the two EnvTok trainings differ by 1.2
  standard deviations of the random subsets (p = 0.46)
  ([noise_floor.csv](../results/paired/noise_floor.csv)).
- **Relative to the full-data model.** With pooled means on all three test sets,
  the force error of this work is 1.29, 1.13 and 1.16 times that of MACE-OMAT-0
  on held-out OMat24, MatPES bulk and MatPES non-bulk. With the medians on MatPES
  it is 1.32 and 1.51 times. Earlier versions drew the pooled OMat24 mean and the
  two MatPES medians in one figure (`gap_id_ood`), which has been removed.
- **Rerun check.** Rescoring the authors' EnvTok model with this pipeline
  reproduces their published per-atom file: the same 3,011,678 atoms in the same
  order, a median relative difference of the per-atom force-error norm of 6.9e-6,
  and 472 atoms that differ by more than 1e-3 eV/Å
  ([rerun_check.json](../results/matpes/rerun_check.json),
  [MATPES.md](MATPES.md)).

### Level of theory

MatPES and OMat24 are not computed at the same level of theory.

- **MatPES PBE** is computed without Hubbard U (pymatgen's `MatPESStaticSet`:
  PBE_64 pseudopotentials, 680 eV cutoff).
- **OMat24** follows the Materials Project settings: PBE with U on the oxides and
  fluorides of Co, Cr, Fe, Mn, Mo, Ni, V and W, PBE_54 pseudopotentials, 520 eV.

The paper describes MatPES as "computed at the same PBE/PBE+U level as OMat24".
Energies of an OMat24-trained model on MatPES therefore carry an offset between
the two levels of theory, which has nothing to do with the model. On MatPES bulk
the pooled energy MAE is 128.5 meV/atom for this work, 130.3 for the authors'
EnvTok model and 118.0 for MACE-OMAT-0, against 24.6, 25.5 and 17.5 on held-out
OMat24 (`abs_d_energy_per_atom_bulk.csv` in
[results/matpes/tables/](../results/matpes/tables)).

`envtok-mace theory-level` sets the errors on MatPES bulk against those on
held-out OMat24, where the level of theory is that of the training data
([element_offsets.csv](../results/accuracy/matpes/element_offsets.csv),
[element_offsets_summary.json](../results/accuracy/matpes/element_offsets_summary.json)).
The energy error of an element is taken over every structure that contains it. The
per-element numbers cover the 63 elements with at least 1,000 atoms on MatPES
bulk: the 8 metals with U, O and F, and 53 others.

| Model | Energy MAE (meV/atom), all structures: MatPES bulk | Held-out OMat24 | Median per-element energy MAE on MatPES bulk: metals with U | O and F | Other elements | The same on held-out OMat24: metals with U | O and F | Other elements |
|---|---|---|---|---|---|---|---|---|
| **This work** | 128.5 | 24.6 | 209 | 315 | 69 | 35 | 43 | 23 |
| Authors, EnvTok | 130.3 | 25.5 | 210 | 316 | 71 | 34 | 43 | 24 |
| MACE-OMAT-0 | 118.0 | 17.5 | 199 | 302 | 59 | 25 | 29 | 16 |

| Model | Force MAE (meV/Å), all atoms: MatPES bulk | Held-out OMat24 | Held-out OMat24 with the elements in the proportions of MatPES bulk | Elements with a higher force MAE on MatPES bulk, of 63 | Median per-element ratio, MatPES bulk over held-out OMat24: metals with U, O and F | Other elements | Mann–Whitney p |
|---|---|---|---|---|---|---|---|
| **This work** | 143.3 | 109.4 | 143.8 | 14 | 1.06 | 0.87 | 0.0012 |
| Authors, EnvTok | 148.6 | 112.1 | 148.0 | 13 | 1.04 | 0.86 | 0.0021 |
| MACE-OMAT-0 | 126.4 | 84.5 | 106.1 | 16 | 1.23 | 0.81 | 2.6e-5 |

- **Energies: the evidence is the magnitude.** The energy MAE on MatPES bulk is
  5.2, 5.1 and 6.8 times that on held-out OMat24 in the three models. The excess
  is 103.9, 104.8 and 100.6 meV/atom: training on all of OMat24 leaves it where it
  was. The per-element energy MAE is higher on MatPES bulk for all 63 elements
  in all three models: for this work by a factor 1.4 to 20.9, median 3.5. The
  factor is larger for the metals with U, O and F (median 6.9) than for the other
  elements (2.9; Mann–Whitney p = 9.5e-5). For the eight metals with U the energy
  MAE of this work is 162 to 380 meV/atom on MatPES bulk, against 24 to 44 meV/atom
  on held-out OMat24.
- **The correlation between models is not the evidence.** The per-element energy
  MAE of any two of the three models correlates above 0.998 on MatPES bulk (0.9999
  between the two EnvTok models). Between the same models and over the same 63
  elements it is 0.951 to 0.996 on held-out OMat24, where there is no offset.
  Models agree on which elements are hard in either set.
- **Forces.** Forces are what the paper and this repository compare. Over all
  atoms the force MAE is 1.31, 1.33 and 1.50 times higher on MatPES bulk, but for
  most elements it is lower there: the median per-element ratio is 0.89, 0.88 and
  0.84. The two test sets differ in composition. Oxygen is 25 % of the atoms of
  MatPES bulk and 4 % of those of held-out OMat24. With the elements of held-out
  OMat24 weighted in the proportions of MatPES bulk, the two EnvTok models have the
  same force MAE on both sets (143.8 against 143.3 meV/Å, 148.0 against 148.6).
  For MACE-OMAT-0 an excess of 19 % remains (126.4 against 106.1). The per-element
  ratio is higher for the metals with U, O and F than for the other elements in
  all three models, which is suggestive and not conclusive.
- **What the comparison does not show.**
  - It cannot assign the energy excess to the Hubbard U. An element's error is
    taken over every structure that contains it, so the oxides and fluorides of
    the metals with U are not separated from their other compounds. The two
    datasets also differ in pseudopotential release, cutoff, k-point density and
    smearing. The largest per-element energy MAE is that of Ba (468 to 475
    meV/atom in the three models), an element without U, and the 53 other
    elements still have a median factor of 2.9.
  - It works with absolute errors, so it does not show a signed, constant shift.
  - The two test sets hold different structures, so a ratio of errors mixes the
    level of theory with how hard the structures are. The weighting by
    composition takes out the proportions of the elements, and nothing else.
  - The 19 % force excess of MACE-OMAT-0 at matched composition cannot be divided
    between the level of theory and that model's closeness to held-out OMat24.

## MatCalc-Bench (materials properties)

The table gives median errors against DFT. The formation energy is given as the
paper's MAE. The random row pools the structures of the four random-subset models,
as the paper does ([matcalc_summary.json](../results/matcalc/matcalc_summary.json)).
Each model's formation-energy MAE is over its own converged structures, 456 to 469
of 474 (`n_eform` in [data_scaling.csv](../results/matcalc/data_scaling.csv)), and
against MatPES-PBE elemental references, which are without Hubbard U.

| Model | E_form MAE (meV/atom) | Bulk modulus | Shear modulus | Shear modulus, absolute | C_V (300 K) | Force softening |
|---|---|---|---|---|---|---|
| **This work** | 62.9 | +1.4 % | −4.9 % | 15.1 % | +0.41 % | 3.6 % |
| Authors, EnvTok | 62.7 | +1.5 % | −5.8 % | 16.7 % | +0.51 % | 3.8 % |
| Authors, random (4 draws pooled) | 65.5 | +2.7 % | −5.6 % | 16.6 % | +0.38 % | 3.3 % |
| Authors, DIRECT | 74.3 | +2.0 % | −8.0 % | 18.6 % | +0.44 % | 3.9 % |
| MACE-OMAT-0 | 56.0 | +3.2 % | +1.4 % | 11.8 % | +0.13 % | 2.4 % |

- **Pipeline check.** The authors' EnvTok model, run through this pipeline on 40
  structures per task, reproduces their published values. The moduli, the heat
  capacity and the softening agree to 2e-10 relative, and the formation energy to
  a median of 2e-4 ([rerun_check.json](../results/matcalc/rerun_check.json)).
  Formation energies agree less closely because each relaxation starts from a
  randomly perturbed structure.
- **Two trainings.** The two EnvTok models differ by 0.2 meV/atom in the
  formation-energy MAE, 0.1 standard deviations of the four random subsets
  (p = 0.95), and by 0.9 percentage points in the shear-modulus bias, 1.5 standard
  deviations (p = 0.37) ([noise_floor.csv](../results/paired/noise_floor.csv)).
- **Random data of other sizes.** The authors' smaller random subsets are scored
  by the same code in [SUBSETS.md](SUBSETS.md#how-far-random-data-go).

## MD stability

The test runs 80 NPT simulations from 300 K and 0 GPa to 3,000 K and 500 GPa
over 10 ps. Completion is scored at the authors' step speed, because the
protocol's wall-clock limit truncates slow runs: the row of this work is its runs
cut where the authors' EnvTok setup would have run out of time. As measured, this
work completes 99.9 %. The other rows are the authors' published runs
([stability_summary.json](../results/stability/stability_summary.json),
[paired/stability.json](../results/paired/stability.json)).

A run that was cut by the time limit or ended out of memory counts as not
diverged, so the diverged share of all runs is a lower bound. The table therefore
also gives the share among the runs that reached a verdict, finished or diverged.
One run of random 4 is missing from the published files, so its shares are over
the 79 runs that exist.

| Model | Mean completion | Physically diverged | 95 % interval of that share | Diverged among the runs with a verdict | Out of memory |
|---|---|---|---|---|---|
| **This work** | 96.1 % | 0 / 80 | 0–4.5 % | 0 / 61 | 0 |
| Authors, EnvTok | 92.1 % | 6 / 80 | 2.8–15.6 % | 6 / 60 = 10.0 % | 1 |
| Authors, DIRECT | 92.9 % | 9 / 80 | 5.3–20.3 % | 9 / 60 = 15.0 % | 2 |
| Authors, random 1 | 88.4 % | 14 / 80 | 9.9–27.6 % | 14 / 62 = 22.6 % | 1 |
| Authors, random 2 | 87.1 % | 15 / 80 | 10.9–29.0 % | 15 / 60 = 25.0 % | 0 |
| Authors, random 3 | 72.1 % | 33 / 80 | 30.4–52.8 % | 33 / 64 = 51.6 % | 3 |
| Authors, random 4 | 76.8 % | 23 / 79 | 19.4–40.4 % | 23 / 58 = 39.7 % | 4 |
| Authors, random (4 draws pooled) | 81.1 % | 85 / 319 | | | 8 |
| MACE-OMAT-0 | 75.4 % | 31 / 80 | 28.1–50.3 % | 31 / 57 = 54.4 % | 9 |

<p align="center">
  <img src="../results/figures/md_divergence.svg" width="55%" alt="Share of MD runs that have diverged against simulation time, temperature and pressure">
</p>

*The share of runs that have physically diverged, against simulation time and the
linear ramps of temperature and pressure. This work is drawn at the authors' step
speed.*

- **0 of 80 is one training.** No run of this work diverged. The exact 95 % upper
  bound on its divergence rate is 4.5 %, and 5.9 % among the 61 runs that reached a
  verdict at the authors' step speed. Against the 6 of 80 of the authors' EnvTok
  model, Fisher's exact test gives p = 0.028 and the exact McNemar test p = 0.031:
  six runs diverge in their model and not in this one, none the other way.
- **Both selected subsets are below every random draw.** The three models trained
  on a selected subset diverge in 0, 6 and 9 runs, and the four random-subset
  models in 14, 15, 33 and 23, as the paper reports. An exact rank test with the
  seven models as units gives p = 1/35 = 0.029 one-sided and 2/35 = 0.057
  two-sided. Two of the three selected models are trainings of one subset. With
  subsets as units, the EnvTok subset counted once by the worse of its two
  trainings, it gives p = 1/15 = 0.067 one-sided and 0.13 two-sided
  (`selected_against_random` in `paired/stability.json`). The ordering is as the
  paper reports it; its support is no stronger than the second of these tests.
- **EnvTok and DIRECT are not separated from each other.** The authors' DIRECT
  model diverges in 9 runs and their EnvTok model in 6: Fisher's exact p = 0.59.
  The paper's text gives 11 % for DIRECT, which is 9 of 80.
- **The random draws differ among themselves by more than chance.** One common
  rate does not describe their 14, 15, 33 and 23 runs: Pearson's chi-square gives
  p = 0.002 (exact permutation p = 0.0017). The four models ran the same
  structures. On the 79 structures that all four have, Cochran's Q gives
  p = 0.0003 (exact permutation p = 0.0002): the standard deviation of the four
  counts is 8.4 runs, where 3.3 would be expected if the models differed by chance
  alone. Without the matching the pair is 8.8 against 3.9. The four were trained
  by one protocol and differ in the draw of the subset and in the randomness of
  training. The gap between the two EnvTok trainings, 7.5 percentage points, is
  0.7 standard deviations of the four shares (p = 0.66).
- **MACE-OMAT-0.** Its 31 diverged runs do not include its 9 runs that ended out
  of memory. The classification counts those separately, and out of memory takes
  precedence over divergence.
- **Hard structures.** 13 of the 80 structures diverge in at least four of the
  authors' seven models. They hold 44 % of all divergences of those models, and
  none of them diverges in this work.

## Li-ion migration barriers (nebDFT2k)

The test computes 1,656 hops; the MAE is taken over converged bands. The DFT
reference is PBE without Hubbard U, while the training data use U for oxides
and fluorides of eight transition metals. Hosts that need U are therefore a
separate column.

**As published: each model on its own converged hops**
([nebdft2k_summary.json](../results/nebdft2k/nebdft2k_summary.json)). The sets
differ from model to model, so this table does not rank the models.

| Model | Without U (eV) | Hops, of 621 | With U (eV) | Hops, of 1,035 |
|---|---|---|---|---|
| **This work** | 0.138 | 601 | 0.259 | 1,000 |
| Authors, EnvTok | 0.124 | 603 | 0.269 | 1,009 |
| Authors, random (mean ± SD of 4 draws) | 0.148 ± 0.037 | 595–604 | 0.264 ± 0.019 | 1,009–1,017 |
| Authors, DIRECT | 0.116 | 604 | 0.316 | 1,003 |
| MACE-OMAT-0 | 0.146 | 597 | 0.270 | 1,000 |

One hop is missing from the published results of the authors' EnvTok model (with
U, 1,034 results) and one from random 4 (without U, 620).

**On the hops all eight models converged:** 552 without U, in 243 host
structures, and 936 with U, in 546 host structures
([paired/neb.csv](../results/paired/neb.csv)). Hops in one host are not
independent, so the 95 % interval of each MAE is a bootstrap over hosts. Values
are in eV.

| Model | Without U: MAE (95 % interval) | Median error | With U: MAE (95 % interval) | Median error |
|---|---|---|---|---|
| **This work** | 0.102 (0.081–0.130) | 0.049 | 0.240 (0.216–0.267) | 0.145 |
| Authors, EnvTok | 0.105 (0.079–0.140) | 0.046 | 0.227 (0.202–0.254) | 0.130 |
| Authors, DIRECT | 0.102 (0.082–0.132) | 0.056 | 0.247 (0.213–0.294) | 0.142 |
| Authors, random 1 | 0.086 (0.072–0.103) | 0.047 | 0.232 (0.206–0.262) | 0.130 |
| Authors, random 2 | 0.096 (0.078–0.120) | 0.047 | 0.251 (0.219–0.288) | 0.136 |
| Authors, random 3 | 0.094 (0.077–0.115) | 0.047 | 0.230 (0.205–0.257) | 0.138 |
| Authors, random 4 | 0.111 (0.089–0.139) | 0.049 | 0.234 (0.207–0.264) | 0.140 |
| MACE-OMAT-0 | 0.110 (0.073–0.168) | 0.037 | 0.250 (0.209–0.306) | 0.135 |

**Paired on those hops** ([paired/neb_pairs.csv](../results/paired/neb_pairs.csv)).
The difference is the MAE over the hops of the first model minus that of the
second, in eV, with a bootstrap interval over hosts. The Wilcoxon test runs on
the mean difference of each host, and belongs with the count of hosts next to
it, not with the sign of the difference of the MAEs: a mean over hops and a count
over hosts can point in opposite directions.

| Hosts | First model | Second model | Difference of the MAEs | 95 % interval | Hosts with the smaller error: first / second | Wilcoxon p, on hosts |
|---|---|---|---|---|---|---|
| Without U (243) | **This work** | Authors, EnvTok | −0.003 | −0.034 to +0.022 | 114 / 129 | 0.22 |
| Without U (243) | **This work** | Authors, DIRECT | 0.000 | −0.029 to +0.031 | 126 / 117 | 0.20 |
| Without U (243) | **This work** | MACE-OMAT-0 | −0.008 | −0.062 to +0.032 | 87 / 156 | 2e-4 |
| Without U (243) | Authors, EnvTok | Authors, DIRECT | +0.003 | −0.031 to +0.040 | 138 / 105 | 0.049 |
| With U (546) | **This work** | Authors, EnvTok | +0.014 | −0.002 to +0.029 | 237 / 309 | 2e-4 |
| With U (546) | **This work** | Authors, DIRECT | −0.007 | −0.049 to +0.021 | 268 / 278 | 0.50 |
| With U (546) | **This work** | MACE-OMAT-0 | −0.009 | −0.062 to +0.024 | 275 / 271 | 0.32 |
| With U (546) | Authors, EnvTok | Authors, DIRECT | −0.021 | −0.062 to +0.007 | 301 / 245 | 1e-4 |

- **No interval of a difference of MAEs in this table excludes zero.** The MAEs of
  this work, the authors' EnvTok model and DIRECT are not separated, without U or
  with U.
- **The two EnvTok models.** Without U neither the means nor the hosts separate
  them: this work has the smaller error on 114 of 243 hosts (p = 0.22). With U the
  authors' model has the smaller error on 309 of 546 hosts (p = 2e-4), while the
  interval of the difference of the MAEs, −0.002 to +0.029 eV, includes zero.
- **EnvTok and DIRECT.** The authors' EnvTok model has the smaller error on 138 of
  243 hosts without U (p = 0.049) and on 301 of 546 with U (p = 1e-4). The
  intervals of the differences of the MAEs include zero in both.
- **MACE-OMAT-0.** Without U it has the smaller error on 156 of 243 hosts
  (p = 2e-4), and a larger MAE than this work; a few bands set its mean.
- **A few bands set the means.** On the common hops, 17 without U and 54 with U
  are off by more than 1 eV in at least one model. Without them the MAE of every
  model is 0.065 to 0.086 eV without U and 0.174 to 0.191 eV with U
  (`mae_common_without_large_eV`).
- **By anion.** The same MAEs for oxides, sulfides, halides and other hosts are in
  [paired/neb_by_anion.csv](../results/paired/neb_by_anion.csv), with intervals
  over hosts. Some groups rest on few hosts. Without U: oxides 404 hops in 178
  hosts, sulfides 69 in 35, halides 48 in 23, others 31 in 7. With U: oxides 907
  in 529, halides 17 in 16, others 12 hops in one host, which has no interval.

<p align="center">
  <img src="../results/figures/neb_parity.svg" width="75%" alt="Predicted against DFT migration barriers, for hosts without and with Hubbard U">
</p>

*Without U the predicted barriers are unbiased (median error −4 meV). With U
they are systematically high (+83 meV), as expected from the mismatch in the
level of theory.*

## Error and distance from the training data

Each atom is described by the model's 256 invariant features. A PCA on 1M
training atoms keeps 33 components (95 % of the variance). Each test atom gets
its mean distance to the 5 nearest training atoms. The atoms of the three test
sets together are then split into ten equal groups by that distance
([latent_ours.json](../results/latent/latent_ours.json)).

| Decile of distance | Distance | Median force error (meV/Å): OMat24 validation | MatPES bulk | MatPES non-bulk | Share of the set's atoms: OMat24 validation | MatPES bulk | MatPES non-bulk |
|---|---|---|---|---|---|---|---|
| 1 (nearest) | 0.01–0.15 | 59 | 50 | 61 | 13.3 % | 12.3 % | 1.2 % |
| 2 | 0.15–0.21 | 93 | 106 | 93 | 13.9 % | 11.8 % | 2.3 % |
| 3 | 0.21–0.25 | 123 | 163 | 137 | 10.8 % | 12.1 % | 3.3 % |
| 4 | 0.25–0.29 | 152 | 192 | 183 | 9.9 % | 12.0 % | 4.2 % |
| 5 | 0.29–0.32 | 179 | 206 | 206 | 9.8 % | 11.5 % | 5.7 % |
| 6 | 0.32–0.37 | 203 | 226 | 241 | 10.4 % | 10.8 % | 7.5 % |
| 7 | 0.37–0.42 | 226 | 252 | 284 | 10.7 % | 9.9 % | 9.9 % |
| 8 | 0.42–0.50 | 248 | 284 | 330 | 10.2 % | 8.7 % | 13.6 % |
| 9 | 0.50–0.65 | 281 | 340 | 436 | 8.0 % | 6.9 % | 20.2 % |
| 10 (farthest) | above 0.65 | 349 | 529 | 765 | 3.0 % | 3.9 % | 32.1 % |

- **The force error rises with that distance in every test set**, from
  50–61 meV/Å in the nearest tenth of atoms to 349–765 meV/Å in the farthest
  (Spearman ρ = 0.37–0.54).
- **MatPES bulk atoms are as close to the training data as validation atoms.**
  32 % of non-bulk atoms fall in the farthest tenth, against 3 % of validation
  atoms.
- **The three sets have the same error only close to the training data.** Their
  median force errors agree to within 15 meV/Å in the two nearest deciles. From
  the third decile on they differ at the same distance, and in the farthest they
  are 349, 529 and 765 meV/Å. The farthest decile has no upper bound, and non-bulk
  atoms reach farther inside it: the 99th percentile of their distance is 2.47,
  against 0.81 for validation atoms.
- **The authors' EnvTok model shows the same pattern.** In its farthest decile the
  median force errors are 404, 541 and 903 meV/Å
  ([latent_authors_envtok.json](../results/latent/latent_authors_envtok.json)).

The analysis is in [src/envtok_mace/analysis/latent.py](../src/envtok_mace/analysis/latent.py),
and all benchmarks are collected by distance from the training data in
[results/tables/id_ood_summary.md](../results/tables/id_ood_summary.md).

<p align="center">
  <img src="../results/figures/latent_distance.svg" width="100%" alt="Share of atoms and median force error against latent-space distance decile, for this work and the authors' EnvTok model">
</p>

## Physical sanity

Three of MLIP Arena's checks were run on three models: this work, the authors'
EnvTok model and MACE-OMAT-0. A sensible pair curve or equation of state has one
well. Unit tests also cover extensivity under supercells, forces summing to zero,
locality beyond the cutoff and smoothness at the cutoff
([tests/test_model_physics.py](../tests/test_model_physics.py)).

| Check | This work | Authors, EnvTok | MACE-OMAT-0 |
|---|---|---|---|
| Homonuclear diatomic curves with one well, of 68 elements | 54 | 39 | 57 |
| Diatomic wells deeper than 12 eV | H, B, C, F | N, F, Si, P, Cr, Mn | Ar |
| Equation-of-state curves with one well, of 610 WBM structures | 597 | 593 | 598 |
| Bulk modulus from those curves, median \|ΔK\| against MACE-OMAT-0 | 3.7 GPa | 3.7 GPa | — |

<p align="center">
  <img src="../results/figures/diatomics.svg" width="100%" alt="Energy of two atoms against distance for 16 elements, for three models">
</p>

*Two atoms in vacuum, relative to two isolated atoms, for 16 of the 68 elements.
No homonuclear bond is as strong as 12 eV, so the wells deeper than that in the
table are curves that collapse at short range. This work's H, C and F curves
collapse in this figure; so do the authors' N, F, Si, P and Mn. Every element is in
[results/diatomics/](../results/diatomics). The
[equations of state](../results/figures/eos.svg) of the three models overlap. The set
has no DFT moduli, so the bulk modulus is compared with MACE-OMAT-0.*

NVE molecular dynamics on 20 WBM supercells started at 300 and 1,000 K and ran for
10 ps, in float32 and float64. The median total-energy drift is about 1e-4
meV/atom/ps for every model and both precisions, near what the fit can resolve,
so the drift does not rank the models
([figure](../results/figures/nve_drift.svg)). The largest drifts, 0.02 meV/atom/ps,
all come from one structure, C27Rb27Ti81. It heats far above its starting
temperature in all three models
([nve_runs.csv](../results/nve/nve_runs.csv)).

## Phonons and thermal conductivity

This is Matbench Discovery's κ_SRME task: the lattice thermal conductivity at
300 K of the 103 phononDB-PBE binaries, from phono3py and the Wigner transport
equation. κ_SRME is the mean symmetric relative error, so lower is better. A
structure that breaks its symmetry or has imaginary modes scores 2. The same
phonons give the highest frequency and the heat capacity at 300 K against DFT.
Run through this pipeline, MACE-MPA-0 gives a κ_SRME of 0.4131
([kappa_summary.json](../results/kappa/kappa_summary.json)) against its published
0.4123.

| Model | κ_SRME | κ_SRE | ω_max MAE (THz) | C_V MAE at 300 K (J/K/mol) | Scored 2 |
|---|---|---|---|---|---|
| **This work** | 0.381 | 0.201 | 0.62 | 0.12 | 1 (PbS, imaginary modes) |
| Authors, EnvTok | 0.405 | 0.222 | 0.68 | 0.15 | 0 |
| MACE-OMAT-0 | 0.248 | 0.127 | 0.31 | 0.066 | 0 |
| MACE-MPA-0, pipeline check | 0.413 | 0.205 | 0.83 | 0.28 | 0 |

<p align="center">
  <img src="../results/figures/kappa.svg" width="100%" alt="Predicted against DFT thermal conductivity for three models, and the distribution of per-structure errors">
</p>

*Predicted against DFT conductivity (a–c), and the cumulative share of structures
by their own κ_SRME (d).*

**Paired on the same structures**
([paired/kappa_pairs.csv](../results/paired/kappa_pairs.csv)). The difference is
the κ_SRME of this work minus that of the other model.

| Other model | Structures | Difference | 95 % interval | Structures where this work is lower | Wilcoxon p |
|---|---|---|---|---|---|
| Authors, EnvTok | all 103 | −0.024 | −0.065 to +0.021 | 52 | 0.22 |
| Authors, EnvTok | 102, without PbS | −0.037 | −0.072 to −0.004 | 52 | 0.16 |
| MACE-OMAT-0 | all 103 | +0.133 | +0.098 to +0.177 | 19 | 4e-13 |
| MACE-OMAT-0 | 102, without PbS | +0.117 | +0.092 to +0.143 | 19 | 7e-13 |
| MACE-MPA-0 | all 103 | −0.032 | −0.074 to +0.015 | 63 | 0.011 |
| MACE-MPA-0 | 102, without PbS | −0.047 | −0.080 to −0.015 | 63 | 0.006 |

The difference between the two EnvTok models, −0.024, is not significant: its
interval runs from −0.065 to +0.021. Without PbS, the one structure that scores 2
in this work, the interval ends at −0.004, just short of zero, while the Wilcoxon
test finds no difference (p = 0.16). MACE-OMAT-0 is better than this work, with an
interval far from zero.

## WBM relaxations

This is Matbench Discovery's geometry-optimisation task on 10,000 WBM structures,
drawn with a fixed seed from those whose elements are all in the model's table:
- **Relaxation:** from the initial WBM geometry with FIRE on a FrechetCellFilter,
  to 0.05 eV/Å, for at most 500 steps.
- **Score:** the normalised RMSD to the DFT-relaxed structure, from
  StructureMatcher. A pair that does not match counts as 1 in the mean.
- **Pipeline check:** MACE-MPA-0, run through this pipeline, reproduces its
  published RMSD on the same structures (0.0850 against 0.0854). The median
  difference per structure is 4e-8
  ([wbm_summary.json](../results/wbm/wbm_summary.json)).

| Model | Mean RMSD | No match | Median RMSD, matched | Steps, median |
|---|---|---|---|---|
| **This work** | 0.089 | 727 | 0.0068 | 27 |
| Authors, EnvTok | 0.092 | 745 | 0.0071 | 27 |
| MACE-OMAT-0 | 0.081 | 662 | 0.0052 | 26 |
| MACE-MPA-0, pipeline check | 0.085 | 688 | 0.0062 | 26 |

<p align="center">
  <img src="../results/figures/wbm.svg" width="100%" alt="Cumulative distribution of the RMSD to the DFT structure for three models, and this work's RMSD per structure against the authors' EnvTok model and MACE-OMAT-0">
</p>

*The RMSD to the DFT structure: its cumulative distribution (a), and this work
against the authors' EnvTok model (b) and MACE-OMAT-0 (c), per structure. Values
below 1e-4, about 20 % of structures, are drawn at 1e-4. The curves in (a) end at
the share of structures that match.*

**Paired on the same 10,000 structures**
([paired/wbm_pairs.csv](../results/paired/wbm_pairs.csv)). The difference is the
mean RMSD of this work minus that of the other model, with an unmatched structure
counted as 1.

| Other model | Difference | 95 % interval | Unmatched in this work only / in the other only | On the structures matched in both |
|---|---|---|---|---|
| Authors, EnvTok | −0.0026 | −0.0051 to −0.0001 | 89 / 107 | −0.0006 (−0.0010 to −0.0001), 9,166 structures |
| MACE-OMAT-0 | +0.0085 | +0.0057 to +0.0112 | 153 / 88 | +0.0029 (+0.0024 to +0.0034), 9,185 structures |
| MACE-MPA-0 | +0.0044 | +0.0014 to +0.0076 | 160 / 121 | +0.0012 (+0.0007 to +0.0018), 9,152 structures |

The interval of the difference between the two EnvTok models, −0.0051 to −0.0001,
excludes zero only marginally: its upper end is 4 % of the difference. The
Wilcoxon test on the per-structure differences gives p = 9e-8: this work is lower
on 4,847 structures and higher on 4,461, with 692 ties. MACE-OMAT-0
is better than this work, with an interval far from zero.

- **Unmatched structures:** about 7 % of structures do not match, and they make up
  most of each mean. 496 of them match in none of the four models, MACE-MPA-0
  included ([wbm_structures.csv](../results/wbm/wbm_structures.csv)).
- **Level of theory:** the WBM structures were relaxed with the Materials
  Project's DFT settings, while three of these models were trained on OMat24. So
  part of the gap is the difference between the two levels of theory; MACE-MPA-0
  is trained on data with the Materials Project's settings.
- **Scope:** this is a 10,000-structure subset, and only the RMSD is reported,
  not the F1 score for stability. These numbers are not comparable with the
  Matbench Discovery leaderboard.

## Li-ion transport

Five solid electrolytes were run in NVT molecular dynamics:
Li<sub>10</sub>GeP<sub>2</sub>S<sub>12</sub>, Li<sub>7</sub>P<sub>3</sub>S<sub>11</sub>,
β-Li<sub>3</sub>PS<sub>4</sub>, Li<sub>6</sub>PS<sub>5</sub>Cl and
Li<sub>3</sub>InCl<sub>6</sub>. These are predictions compared with AIMD, not with
experiment. `envtok-mace diffusion` runs the MD, and `envtok-mace transport`
redoes the analysis of every run with an error on every number. The run-level
protocol is in [BENCHMARKS.md](BENCHMARKS.md#li-ion-diffusion-in-solid-electrolytes-envtok-mace-diffusion).

- **Structures:** each electrolyte in the ordered structure the Materials Project
  computed, repeated to at least 200 atoms (351–540 atoms), at the fixed PBE cell.
- **MD:** NVT, 10 ps of equilibration and then a 100 ps production run for each
  temperature and velocity seed. The temperatures are 600, 700, 800 and 900 K,
  plus 500 and 550 K for Li<sub>7</sub>P<sub>3</sub>S<sub>11</sub> and 500, 550 and
  650 K for β-Li<sub>3</sub>PS<sub>4</sub>, whose AIMD references reach down to
  them.
- **Diffusivity:** D is the slope of the Li mean squared displacement, averaged
  over time origins, for lags between 5 % and 50 % of the production run. The
  displacement is taken after removing the drift of the framework's centre.
- **Error of a diffusivity:** the runner gives each D an error from four blocks of
  its trajectory. That error is too small, because it misses the correlation
  between blocks of one trajectory. The error used here follows He, Zhu, Epstein
  and Mo (npj Comput. Mater. 4, 18, 2018, Eqs. 8 and 9), who relate the relative
  standard deviation of D to the total mean squared displacement:
  RSD = 3.43 / √N_eff + 0.04, with N_eff = max TMSD / a². TMSD is the number of Li
  ions times their mean squared displacement, its maximum is taken over the whole
  curve against lag, and a is the distance between neighbouring Li sites, set to
  3 Å for every material here.
- **The tables use that maximum.** Every run was scored again from its
  trajectory, so every record holds the maximum of its curve, and the column
  `total_msd_from` of `transport_runs.csv` says so. A record without it has only
  the TMSD at the end of the fit window, a lag of 50 % of the run, which is
  smaller and gives a larger error; the first table below says what that value
  would have given instead
  ([transport_checks.json](../results/diffusion/transport_checks.json)). With
  the maximum the errors are, overall, still on the cautious side: summed over
  all fits, χ² is below the number of degrees of freedom, and the three seeds
  of a combination scatter more than the estimate in a minority of the
  combinations that have three usable seeds. Both are in the first table.
  Li<sub>6</sub>PS<sub>5</sub>Cl is the exception: over its fits alone χ² is
  above the degrees of freedom (first table), and it holds more than its share
  of the combinations in which the seeds scatter more than the estimate
  (`rel_err_from` of `transport_runs.csv`). There the errors cannot be called
  cautious.
- **Replicas:** runs of one model, structure and temperature with other initial
  velocities are pooled. D is their geometric mean. Its error is the larger of the
  estimate above for their summed TMSD and, from three replicas on, the standard
  error of their scatter. Two replicas with the same seed are one run twice and
  are refused. Two further seeds were run for this work and for the authors'
  EnvTok model in every Materials Project cell at every temperature, and for
  all eight models in the AIMD cells at 498 and 548 K. Every other combination
  is one run (`n_replicas` of `transport_runs.csv`).
- **Fits:** ln D against 1/kT is fitted by least squares weighted with those
  errors. The errors are taken as real: the covariance is not rescaled, and the
  reduced χ² says whether they describe the scatter. The covariance gives the
  error of the activation energy and of D extrapolated to 300 K, hence a one-sigma
  range of the Nernst–Einstein conductivity, for which a Haven ratio of 1 is
  assumed.
- **Excluded runs:** a run whose framework flows, or in which Li barely moves, is
  left out of the fits, by a criterion fixed before the runs.
- **Comparison with AIMD:** a fit is compared with an AIMD activation energy only
  over the temperatures inside the window of that AIMD study. For
  β-Li<sub>3</sub>PS<sub>4</sub> the diffusivities themselves are compared with
  the AIMD runs of Žguns and Yildiz (PRX Energy 1, 023003, 2022; Table S3 of their
  Supplemental Material, in
  [literature_aimd_D.csv](../results/diffusion/literature_aimd_D.csv)), at the
  same temperatures. This is done in the Materials Project cell and in the cell of
  their runs, whose volume is about 8 % larger. The structures in their cells are
  named `_aimdcell`: one cell for each temperature at which they have at least
  three AIMD runs, each run for 200 ps at that temperature only. These cells
  take the lattice parameters of the AIMD runs, not their supercell: the
  supercell of the Materials Project structure is strained to them, the atoms
  moving with the cell, and equilibrated for 10 ps like every other run.
- **No model at its own volume:** every cell is fixed and the same for all
  models, and no model was run at its own equilibrium volume. The column
  `pressure_GPa` of `transport_runs.csv` gives the static pressure of each
  starting structure. For β-Li<sub>3</sub>PS<sub>4</sub> it is positive
  (compression) for every model in the Materials Project cell and negative
  (tension) for every model in the AIMD cells.

The AIMD references and their DOIs are in
[literature_aimd.csv](../results/diffusion/literature_aimd.csv).

<p align="center">
  <img src="../results/figures/li_transport.svg" width="100%"
       alt="Arrhenius plots of Li diffusivity in five solid electrolytes for eight models, with error bars except for the four random draws; for beta-Li3PS4, diffusivity in the cells of the AIMD runs with the AIMD values, and the ratio of model to AIMD diffusivity in two cells">
</p>

*Li diffusivity against inverse temperature in the Materials Project cell (a–e),
one point per temperature, pooled over its velocity seeds: three for this work
and the authors' EnvTok model, one for the other models. Error bars are drawn
for every model except the four random draws, whose errors are in
`transport_runs.csv`. β-Li<sub>3</sub>PS<sub>4</sub> in the cells of the AIMD
runs, with the AIMD diffusivities, which are drawn without their errors (f); at
the two lower temperatures every model's point is pooled over three seeds. Model
over AIMD diffusivity at the lowest and the highest AIMD temperature (g): open
circles in the Materials Project cell, filled markers in the AIMD cells. Panel g
shows no ranges; they are in the two tables of model D over AIMD D.*

**The tables are generated.** `envtok-mace transport` writes the five
`transport_*.csv` files and `transport_checks.json` in
[results/diffusion/](../results/diffusion), and
`envtok-mace transport-tables --write` writes the tables below from them, from
`diffusion_runs.csv` and from the two literature tables; no number of this
section is given outside the tables, and each table names its file and columns.
The first table says how many combinations of model, structure and temperature
have replicas with other initial velocities. Where a temperature is one run, a
difference between two models in one cell of a table is one run against one run:
that holds for six of the eight models in the Materials Project cells, and for
every model at the two higher temperatures of the AIMD cells. The other two
models, this work and the authors' EnvTok model, have three runs per temperature
in the Materials Project cells, and their errors there are smaller than those of
the six for that reason. A dash is a cell in which no model was run, a fit with
fewer than three usable temperatures, or a value its source does not give.

<!-- transport tables: begin -->

**Runs and their errors** (`diffusion_runs.csv`, `transport_runs.csv`). He et al. count the effective hops of a run from the maximum of its total mean squared displacement over the whole curve against lag; in the 358 usable runs whose trajectories were scored again (**This work**; Authors, EnvTok; Authors, DIRECT; Authors, random 1; Authors, random 2; Authors, random 3; Authors, random 4; MACE-OMAT-0) that maximum is 1.94 (median; range 1.20 to 2.54) times the value at the end of the fit window. With those runs pooled into the 229 diffusivities of the tables, the error from the maximum is 0.81 (median; range 0.68 to 0.89) times the error from the value at the end of the fit window (`transport_checks.json`).

| Quantity | Value |
|---|---|
| Runs in `diffusion_runs.csv` | 364 |
| Combinations of model, structure and temperature in `transport_runs.csv` | 232 |
| Of these, usable in a fit | 229 |
| Combinations with replicas of other initial velocities | 66 |
| Of these, with at least 3 usable runs, whose scatter can then be the error | 64 |
| Diffusivities whose error is the scatter of replicas | 8 |
| Median error of a diffusivity from four blocks (`rel_err_block`) | 5.5 % |
| Total mean squared displacement that the error after He et al. is taken from (`total_msd_from`) | its maximum over the curve against lag |
| Median error from the total mean squared displacement (`rel_err_he`) | 10.8 % |
| Median ratio of the two, combination by combination | 2.1 |
| Range of `rel_err_he` | 6 to 31 % |
| Usable combinations in which Li moved less than one hop distance (`msd_end_min_A2` below a² = 9 Å²) | 6 |
| Summed χ² of the 48 weighted fits over their degrees of freedom (`transport_checks.json`) | 88.8 / 133 |
| The same per structure, over the fits of all models (`chi2_reduced` and `n_temperatures` of `transport_fits.csv`) | Li10GeP2S12: 11.3 / 16; Li7P3S11: 12.7 / 30; β-Li3PS4: 26.3 / 39; Li6PS5Cl: 22.0 / 16; Li3InCl6: 8.1 / 16; β-Li3PS4 in the AIMD cells: 8.3 / 16 |
| Median error of those 229 pooled diffusivities, from the value at the end of the fit window and from the maximum of the curve | 13.5 % and 10.8 % |
| Summed χ² of the 48 fits of those runs alone over their degrees of freedom, with the error from the value at the end of the fit window and from the maximum of the curve | 57.6 / 133 and 88.8 / 133 |

**Temperatures run** (K), per model and structure (`transport_runs.csv`).

| Model | Li10GeP2S12 | Li7P3S11 | β-Li3PS4 | Li6PS5Cl | Li3InCl6 | β-Li3PS4 in the AIMD cells |
|---|---|---|---|---|---|---|
| **This work** | 600, 700, 800, 900 | 500, 550, 600, 700, 800, 900 | 500, 550, 600, 650, 700, 800, 900 | 600, 700, 800, 900 | 600, 700, 800, 900 | 498, 548, 598, 648 |
| Authors, EnvTok | 600, 700, 800, 900 | 500, 550, 600, 700, 800, 900 | 500, 550, 600, 650, 700, 800, 900 | 600, 700, 800, 900 | 600, 700, 800, 900 | 498, 548, 598, 648 |
| Authors, DIRECT | 600, 700, 800, 900 | 500, 550, 600, 700, 800, 900 | 500, 550, 600, 650, 700, 800, 900 | 600, 700, 800, 900 | 600, 700, 800, 900 | 498, 548, 598, 648 |
| Authors, random 1 | 600, 700, 800, 900 | 500, 550, 600, 700, 800, 900 | 500, 550, 600, 650, 700, 800, 900 | 600, 700, 800, 900 | 600, 700, 800, 900 | 498, 548, 598, 648 |
| Authors, random 2 | 600, 700, 800, 900 | 500, 550, 600, 700, 800, 900 | 500, 550, 600, 650, 700, 800, 900 | 600, 700, 800, 900 | 600, 700, 800, 900 | 498, 548, 598, 648 |
| Authors, random 3 | 600, 700, 800, 900 | 500, 550, 600, 700, 800, 900 | 500, 550, 600, 650, 700, 800, 900 | 600, 700, 800, 900 | 600, 700, 800, 900 | 498, 548, 598, 648 |
| Authors, random 4 | 600, 700, 800, 900 | 500, 550, 600, 700, 800, 900 | 500, 550, 600, 650, 700, 800, 900 | 600, 700, 800, 900 | 600, 700, 800, 900 | 498, 548, 598, 648 |
| MACE-OMAT-0 | 600, 700, 800, 900 | 500, 550, 600, 700, 800, 900 | 500, 550, 600, 650, 700, 800, 900 | 600, 700, 800, 900 | 600, 700, 800, 900 | 498, 548, 598, 648 |

**Runs left out of the fits** (6 of the 364 runs of `diffusion_runs.csv`, in 4 combinations of model, structure and temperature). In each of them the framework's mean squared displacement is above 1.5 Å². Where a combination has other runs, its diffusivity is pooled from those; 3 combinations have no usable run (`usable` is False in `transport_runs.csv`) and are in no fit.

| Model | Structure | Temperature (K) | Runs left out | Framework MSD of each (Å²) |
|---|---|---|---|---|
| **This work** | Li7P3S11 | 800 | 1 of 3 | 1.56 |
| **This work** | Li7P3S11 | 900 | 3 of 3 | 2.43, 2.26, 2.50 |
| Authors, DIRECT | Li7P3S11 | 900 | 1 of 1 | 1.64 |
| Authors, random 4 | β-Li3PS4 | 900 | 1 of 1 | 1.59 |

**Usable combinations in which Li moved less than one hop distance** (6; `msd_end_min_A2` below a² = 9 Å² in `transport_runs.csv`: the Li mean squared displacement at the end of the fit window, the smallest of the replicas where a combination has several). They stay in the fits, with the error of their diffusivity (`rel_err`).

| Model | Structure | Temperature (K) | Li MSD (Å²) | Relative error of D |
|---|---|---|---|---|
| **This work** | β-Li3PS4 | 500 | 8.6 | 17 % |
| Authors, random 1 | β-Li3PS4 in the AIMD cell | 498 | 8.3 | 16 % |
| Authors, random 4 | β-Li3PS4 | 500 | 5.2 | 31 % |
| Authors, random 4 | β-Li3PS4 in the AIMD cell | 498 | 8.1 | 16 % |
| MACE-OMAT-0 | β-Li3PS4 | 500 | 7.7 | 28 % |
| MACE-OMAT-0 | β-Li3PS4 in the AIMD cell | 498 | 6.3 | 17 % |

**Activation energy in the Materials Project cell** (eV; weighted fit over every usable temperature, with its error and, in brackets, the number of temperatures; `Ea_eV`, `Ea_err_eV`, `n_temperatures` of `transport_fits.csv`). A dash means fewer than three usable temperatures.

| Model | Li10GeP2S12 | Li7P3S11 | β-Li3PS4 | Li6PS5Cl | Li3InCl6 |
|---|---|---|---|---|---|
| **This work** | 0.159 ± 0.019 (4) | 0.163 ± 0.012 (5) | 0.273 ± 0.011 (7) | 0.343 ± 0.024 (4) | 0.257 ± 0.020 (4) |
| Authors, EnvTok | 0.160 ± 0.018 (4) | 0.177 ± 0.009 (6) | 0.209 ± 0.010 (7) | 0.347 ± 0.027 (4) | 0.254 ± 0.018 (4) |
| Authors, DIRECT | 0.126 ± 0.025 (4) | 0.151 ± 0.017 (5) | 0.220 ± 0.015 (7) | 0.296 ± 0.031 (4) | 0.227 ± 0.026 (4) |
| Authors, random 1 | 0.169 ± 0.024 (4) | 0.175 ± 0.013 (6) | 0.240 ± 0.016 (7) | 0.298 ± 0.030 (4) | 0.242 ± 0.027 (4) |
| Authors, random 2 | 0.141 ± 0.025 (4) | 0.179 ± 0.012 (6) | 0.250 ± 0.015 (7) | 0.286 ± 0.029 (4) | 0.221 ± 0.026 (4) |
| Authors, random 3 | 0.138 ± 0.024 (4) | 0.178 ± 0.013 (6) | 0.191 ± 0.014 (7) | 0.319 ± 0.031 (4) | 0.231 ± 0.027 (4) |
| Authors, random 4 | 0.156 ± 0.025 (4) | 0.177 ± 0.012 (6) | 0.319 ± 0.025 (6) | 0.355 ± 0.029 (4) | 0.285 ± 0.027 (4) |
| MACE-OMAT-0 | 0.154 ± 0.025 (4) | 0.173 ± 0.012 (6) | 0.250 ± 0.017 (7) | 0.300 ± 0.033 (4) | 0.230 ± 0.026 (4) |

**Conductivity extrapolated to 300 K** (mS/cm, Nernst–Einstein with a Haven ratio of 1, with its one-sigma range; `sigma300_mS_cm`, `sigma300_low_mS_cm`, `sigma300_high_mS_cm`). The range is a factor 1.2 to 2.2 either way (`sigma300_factor`).

| Model | Li10GeP2S12 | Li7P3S11 | β-Li3PS4 | Li6PS5Cl | Li3InCl6 |
|---|---|---|---|---|---|
| **This work** | 64 (41–99) | 83 (64–110) | 5.9 (4.5–7.6) | 0.46 (0.26–0.82) | 3.4 (2.1–5.4) |
| Authors, EnvTok | 65 (43–98) | 60 (49–73) | 26 (21–33) | 0.49 (0.25–0.93) | 5.0 (3.2–7.6) |
| Authors, DIRECT | 130 (73–240) | 96 (68–140) | 19 (14–26) | 1.7 (0.82–3.7) | 8.3 (4.5–15) |
| Authors, random 1 | 52 (29–93) | 59 (44–78) | 11 (7.5–16) | 1.6 (0.77–3.3) | 5.7 (3.0–11) |
| Authors, random 2 | 100 (59–190) | 62 (47–82) | 9.8 (7.0–14) | 2.9 (1.5–5.8) | 9.8 (5.3–18) |
| Authors, random 3 | 110 (60–190) | 57 (43–75) | 41 (30–56) | 1.2 (0.56–2.4) | 7.3 (3.8–14) |
| Authors, random 4 | 70 (39–130) | 64 (49–85) | 1.7 (1.0–3.0) | 0.55 (0.27–1.1) | 2.0 (1.1–3.8) |
| MACE-OMAT-0 | 73 (40–130) | 63 (48–83) | 9.5 (6.5–14) | 1.2 (0.53–2.6) | 7.8 (4.2–15) |

**Activation energy against AIMD in the same structure** (eV; each model fitted over its usable temperatures inside the window of the AIMD study, or over all of them where the window is not recorded; in brackets the difference from the AIMD value in units of the combined error; `transport_windows.csv`). Where the study states no error, the combined error is the model's alone. The AIMD runs of β-Li3PS4 are in other cells than the Materials Project cell (their volumes are in the table of those runs below), so for β-Li3PS4 the like-for-like comparison is the one in those cells, in the last tables.

| Model | Li10GeP2S12: 0.21 ± 0.04 eV, 600–1,200 K (Ong et al. 2013) | Li10GeP2S12: 0.21 eV, 600–1,500 K (Mo et al. 2012) | Li7P3S11: 0.187 eV, 400–1,200 K (Chu et al. 2016) | β-Li3PS4: 0.49 ± 0.02 eV, 500–650 K (Žguns and Yildiz 2022) |
|---|---|---|---|---|
| **This work** | 0.159 ± 0.019 (−1.2σ) | 0.159 ± 0.019 (−2.7σ) | 0.163 ± 0.012 (−2.0σ) | 0.307 ± 0.032 (−4.9σ) |
| Authors, EnvTok | 0.160 ± 0.018 (−1.1σ) | 0.160 ± 0.018 (−2.8σ) | 0.177 ± 0.009 (−1.1σ) | 0.217 ± 0.027 (−8.1σ) |
| Authors, DIRECT | 0.126 ± 0.025 (−1.8σ) | 0.126 ± 0.025 (−3.3σ) | 0.151 ± 0.017 (−2.2σ) | 0.191 ± 0.039 (−6.8σ) |
| Authors, random 1 | 0.169 ± 0.024 (−0.9σ) | 0.169 ± 0.024 (−1.7σ) | 0.175 ± 0.013 (−0.9σ) | 0.267 ± 0.046 (−4.4σ) |
| Authors, random 2 | 0.141 ± 0.025 (−1.5σ) | 0.141 ± 0.025 (−2.8σ) | 0.179 ± 0.012 (−0.7σ) | 0.266 ± 0.041 (−4.9σ) |
| Authors, random 3 | 0.138 ± 0.024 (−1.5σ) | 0.138 ± 0.024 (−3.0σ) | 0.178 ± 0.013 (−0.7σ) | 0.225 ± 0.038 (−6.2σ) |
| Authors, random 4 | 0.156 ± 0.025 (−1.1σ) | 0.156 ± 0.025 (−2.1σ) | 0.177 ± 0.012 (−0.8σ) | 0.396 ± 0.054 (−1.6σ) |
| MACE-OMAT-0 | 0.154 ± 0.025 (−1.2σ) | 0.154 ± 0.025 (−2.2σ) | 0.173 ± 0.012 (−1.2σ) | 0.371 ± 0.048 (−2.3σ) |

**Activation energy against AIMD in another cell** (same columns; `comparable` is False in `literature_aimd.csv`). These AIMD values are for other cells than the ones run here, so they are context, not a test.

| Model | Li6PS5Cl: 0.524 eV, 600–1,200 K (Deng et al. 2017) | Li3InCl6: 0.20 eV, 600–1,000 K (Park et al. 2020) |
|---|---|---|
| **This work** | 0.343 ± 0.024 (−7.7σ) | 0.257 ± 0.020 (+2.9σ) |
| Authors, EnvTok | 0.347 ± 0.027 (−6.6σ) | 0.254 ± 0.018 (+3.0σ) |
| Authors, DIRECT | 0.296 ± 0.031 (−7.3σ) | 0.227 ± 0.026 (+1.1σ) |
| Authors, random 1 | 0.298 ± 0.030 (−7.4σ) | 0.242 ± 0.027 (+1.5σ) |
| Authors, random 2 | 0.286 ± 0.029 (−8.3σ) | 0.221 ± 0.026 (+0.8σ) |
| Authors, random 3 | 0.319 ± 0.031 (−6.7σ) | 0.231 ± 0.027 (+1.1σ) |
| Authors, random 4 | 0.355 ± 0.029 (−5.7σ) | 0.285 ± 0.027 (+3.2σ) |
| MACE-OMAT-0 | 0.300 ± 0.033 (−6.8σ) | 0.230 ± 0.026 (+1.2σ) |

**The AIMD runs of β-Li3PS4** (Žguns and Yildiz 2022; `literature_aimd_D.csv`, pooled per temperature as in `transport_vs_aimd_D.csv`: the geometric mean of the runs, with the larger of their scatter and their stated errors).

| Temperature (K) | AIMD runs | Length of each (ps) | AIMD D (cm² s⁻¹) | Error of D | Cell volume relative to the Materials Project cell | Models run in that cell |
|---|---|---|---|---|---|---|
| 498 | 3 | 1,000–1,260 | 8.12e-07 | 13 % | 1.073 | 8 |
| 523 | 1 | 630 | 1.62e-06 | 14 % | 1.075 | — |
| 548 | 3 | 600–780 | 2.85e-06 | 9 % | 1.077 | 8 |
| 573 | 1 | 420 | 4.00e-06 | 18 % | 1.078 | — |
| 598 | 4 | 420–1,192 | 6.25e-06 | 5 % | 1.081 | 8 |
| 648 | 3 | 600–1,060 | 1.22e-05 | 3 % | 1.085 | 8 |

**Model D over AIMD D in the cells of the AIMD runs** (`cell` is `aimd` in `transport_vs_aimd_D.csv`; the model was simulated in that cell at that temperature; in brackets the one-sigma range from both errors).

| Model | 498 K | 548 K | 598 K | 648 K |
|---|---|---|---|---|
| **This work** | 2.15 (1.76–2.62) | 1.38 (1.19–1.60) | 1.34 (1.17–1.52) | 1.18 (1.06–1.31) |
| Authors, EnvTok | 6.95 (5.90–8.18) | 3.66 (3.23–4.14) | 2.10 (1.87–2.37) | 1.61 (1.46–1.78) |
| Authors, DIRECT | 7.01 (5.96–8.24) | 3.23 (2.85–3.66) | 2.40 (2.14–2.69) | 1.56 (1.41–1.73) |
| Authors, random 1 | 1.84 (1.50–2.25) | 1.30 (1.12–1.50) | 1.16 (1.01–1.34) | 1.19 (1.07–1.33) |
| Authors, random 2 | 8.58 (7.32–10.05) | 3.63 (3.21–4.11) | 2.64 (2.37–2.95) | 1.92 (1.74–2.11) |
| Authors, random 3 | 8.13 (6.93–9.53) | 3.71 (3.27–4.19) | 2.63 (2.35–2.94) | 1.97 (1.79–2.17) |
| Authors, random 4 | 1.80 (1.47–2.20) | 1.12 (0.96–1.30) | 1.21 (1.05–1.40) | 0.96 (0.85–1.07) |
| MACE-OMAT-0 | 1.39 (1.13–1.72) | 1.38 (1.20–1.60) | 1.46 (1.28–1.68) | 1.18 (1.06–1.32) |

**Model D over AIMD D in the Materials Project cell** (`cell` is `materials_project`; the model's weighted fit over the AIMD temperature range, read at the AIMD temperature; same brackets).

| Model | 498 K | 523 K | 548 K | 573 K | 598 K | 648 K |
|---|---|---|---|---|---|---|
| **This work** | 3.70 (3.09–4.44) | 2.61 (2.20–3.10) | 2.02 (1.80–2.28) | 1.92 (1.58–2.32) | 1.59 (1.48–1.71) | 1.29 (1.19–1.40) |
| Authors, EnvTok | 6.85 (5.80–8.08) | 4.37 (3.72–5.14) | 3.09 (2.77–3.45) | 2.70 (2.24–3.25) | 2.07 (1.93–2.23) | 1.47 (1.36–1.59) |
| Authors, DIRECT | 6.41 (5.24–7.82) | 3.97 (3.31–4.77) | 2.74 (2.41–3.11) | 2.33 (1.92–2.83) | 1.75 (1.60–1.92) | 1.20 (1.07–1.33) |
| Authors, random 1 | 4.24 (3.37–5.34) | 2.86 (2.33–3.50) | 2.13 (1.84–2.45) | 1.94 (1.59–2.37) | 1.56 (1.41–1.71) | 1.19 (1.06–1.33) |
| Authors, random 2 | 4.63 (3.76–5.70) | 3.12 (2.59–3.77) | 2.32 (2.03–2.65) | 2.12 (1.74–2.58) | 1.70 (1.55–1.86) | 1.30 (1.16–1.44) |
| Authors, random 3 | 7.48 (6.14–9.11) | 4.82 (4.02–5.78) | 3.44 (3.03–3.90) | 3.02 (2.49–3.67) | 2.34 (2.15–2.55) | 1.68 (1.52–1.86) |
| Authors, random 4 | 1.87 (1.44–2.43) | 1.46 (1.16–1.82) | 1.23 (1.05–1.45) | 1.27 (1.03–1.56) | 1.14 (1.02–1.26) | 1.05 (0.93–1.19) |
| MACE-OMAT-0 | 3.12 (2.45–3.97) | 2.36 (1.92–2.92) | 1.96 (1.69–2.27) | 1.96 (1.61–2.40) | 1.72 (1.57–1.89) | 1.54 (1.38–1.72) |

**Activation energy of β-Li3PS4 in the cells of the AIMD runs** (eV; weighted fit over the temperatures in brackets; rows `beta-Li3PS4_aimdcell` of `transport_fits.csv`, and `transport_aimd_fits.csv` for the AIMD diffusivities fitted by the same code).

| Diffusivities | Activation energy (eV) | Reduced χ² |
|---|---|---|
| **This work** | 0.394 ± 0.031 (498, 548, 598, 648 K) | 0.06 |
| Authors, EnvTok | 0.221 ± 0.024 (498, 548, 598, 648 K) | 0.92 |
| Authors, DIRECT | 0.229 ± 0.024 (498, 548, 598, 648 K) | 0.30 |
| Authors, random 1 | 0.419 ± 0.032 (498, 548, 598, 648 K) | 0.10 |
| Authors, random 2 | 0.228 ± 0.023 (498, 548, 598, 648 K) | 0.28 |
| Authors, random 3 | 0.240 ± 0.023 (498, 548, 598, 648 K) | 0.07 |
| Authors, random 4 | 0.394 ± 0.033 (498, 548, 598, 648 K) | 0.53 |
| MACE-OMAT-0 | 0.454 ± 0.033 (498, 548, 598, 648 K) | 1.91 |
| AIMD runs, fitted by the same code | 0.474 ± 0.016 (498, 523, 548, 573, 598, 648 K) | 0.77 |
| AIMD, as reported by Žguns and Yildiz 2022 | 0.49 ± 0.02 | — |

<!-- transport tables: end -->

How to read the tables:

- An activation energy differs from an AIMD value "by nσ" when their difference is
  n times the combined error. Two fits of one model over different temperatures
  share runs, so they are not independent.
- The columns `Ea_unweighted_eV` and `Ea_unweighted_err_eV` of
  `transport_fits.csv` hold an unweighted fit of the same diffusivities, pooled
  over the seeds where there are several. The unweighted fits of the single
  seeds, among them the ones v1.1.0 published over every usable temperature,
  are in `diffusion_summary.json`, one per run label: the first seed under the
  label of the model's runs and the further seeds under labels ending in `_s1`
  and `_s2`.
- For the two models with three seeds at every temperature of the Materials
  Project cells, the three single-seed activation energies of
  `diffusion_summary.json` show how far one run per temperature fixes an
  activation energy. That spread is the scale for a difference between two
  models that have one run per temperature.
- In the tables of β-Li3PS4 in the AIMD cells, the columns for 498 and 548 K
  rest on three seeds per model and those for 598 and 648 K on one run. The two
  groups into which the 1 % models fall at 498 K are therefore groups of means
  of three seeds; the diffusivity of each seed is in `diffusion_runs.csv`.
- A ratio of 1 in the last tables means that the model and AIMD give the same
  diffusivity at that temperature. The range in brackets combines the error of the
  model's diffusivity with that of the AIMD value.
- In the first table the two displacements are compared run by run, and every
  error is that of a diffusivity, pooled over its seeds where it has several.
  The median error is therefore not that of a single run: by the same estimate,
  one run of a pooled combination has a larger error than its runs together.
- A usable combination in which Li moved less than one hop distance per ion
  stays in the fits, with the error of its diffusivity. The block lists these
  combinations. For one with replicas it gives the smallest displacement of its
  seeds and the error of the pooled diffusivity, which is the estimate from the
  summed displacement of the seeds or, where that is larger, their scatter
  (`rel_err_from` of `transport_runs.csv`). The scatter is the larger one for
  this work in the Materials Project cell of β-Li3PS4 at its lowest temperature.
- The table of activation energies "against AIMD in the same structure" sets
  β-Li3PS4 in the Materials Project cell against AIMD runs in larger cells, whose
  volumes the table of the AIMD runs gives. That column is context, like the
  table "in another cell". The like-for-like comparisons are those in the cells
  of the AIMD runs; there, too, the supercell is larger than that of the AIMD
  study, at its lattice parameters.
- Each AIMD run is longer than a model run in its cell, which is 200 ps, as the
  table of the AIMD runs shows.
- The conductivity at 300 K is an extrapolation from 500 or 600 K, with a Haven
  ratio of 1. Its range is that of the fit alone: it takes one straight line
  down to 300 K and does not cover the choice of temperature window or of cell.
  `transport_fits.csv` holds the same extrapolation from the fits in the AIMD
  cells (rows `beta-Li3PS4_aimdcell`). For this work, random draw 1 and
  MACE-OMAT-0 it lies more than an order of magnitude below the value from the
  Materials Project cell, far outside the range given here.
