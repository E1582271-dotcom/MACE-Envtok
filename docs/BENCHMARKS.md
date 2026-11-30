# Benchmark protocols

This page covers the benchmarks that drive the model through ASE: relaxations,
elastic constants, phonons, molecular dynamics and nudged elastic bands.
- **The paper's three benchmarks:** MatCalc-Bench, MD stability and nebDFT2k.
- **Added in v1.1.0:**
  - homonuclear diatomics, equations of state and NVE drift;
  - phonons and thermal conductivity;
  - WBM relaxations;
  - Li-ion diffusion in solid electrolytes.

MatPES, a plain energy/force/stress test, is described in [MATPES.md](MATPES.md).
The results of every benchmark, with their intervals and paired comparisons, are in
[RESULTS.md](RESULTS.md).

## Common setup

- **Calculator.** `envtok_mace.eval.ase_calc.EnvTokCalculator` rebuilds the
  neighbour list on every call with the training radius graph and returns
  ASE-convention stress. It matches the batched pipeline to 1e-12, and its forces
  and stress equal finite-difference derivatives of the energy
  (`tests/test_ase_calc.py`).
- **Precision.** float64, as in the paper. The exceptions are Li diffusion, which
  runs in float32, and NVE drift, which runs in both precisions.
- **Libraries.** Pinned to the authors' benchmark environment (the `bench`
  extra): matcalc 0.5.1, phonopy 4.1.0 with phonors 0.2.1, mlip-arena 0.2.0 and
  litraj 0.1.
- **Comparison models.** They differ from benchmark to benchmark:
  - MatCalc-Bench, MD stability and nebDFT2k (and held-out OMat24 and MatPES):
    the authors' published results for their EnvTok, DIRECT and four
    random-subset models and for MACE-OMAT-0;
  - diatomics, equation of state and NVE drift: the authors' EnvTok model and
    MACE-OMAT-0, run through our code;
  - thermal conductivity and WBM relaxations: those two, and MACE-MPA-0 as a check
    of the pipeline against its published values;
  - Li diffusion: the authors' EnvTok, DIRECT and four random-subset models and
    MACE-OMAT-0, run through our code.
- **Validation.** Every pipeline was checked twice before our model was scored:
  1. the authors' published per-structure results, rescored with our code, must
     give the paper's numbers;
  2. the authors' released model, run through our pipeline, must reproduce their
     per-structure results.

## MatCalc-Bench (`envtok-mace matcalc`)

| Task | Data | Quantity |
|---|---|---|
| Equilibrium | 474 WBM structures | formation energy against tabulated MatPES-PBE elemental references; fingerprint distance to the DFT structure |
| Elasticity | 3,127 MP binaries | bulk and shear modulus (VRH), relaxed-ion, 6 strains per axis |
| Phonon | 1,050 Alexandria binaries | heat capacity C_V at 300 K |
| Softening | 480 WBM high-energy states | 1 − slope of predicted vs DFT forces |

Structures with elements outside the model's table are dropped. Moduli and heat
capacities are scored as signed percentage errors; failed calculations and
non-positive predictions are excluded, as in the paper.

**Validation.** Scoring the authors' CSVs with our code gives the paper's
formation-energy MAE of 62.7 meV/atom and shear-modulus median of −5.8 %. Their
EnvTok model, run through our pipeline on 40 structures per task, reproduces
their published values:

| Quantity | Largest relative difference |
|---|---|
| K | 1e-13 |
| G | 4e-13 |
| C_V | 2e-10 |
| Softening scale | 2e-10 |
| Formation energy | 2e-4 (median) |

Formation energies agree less closely because each relaxation starts from a
randomly perturbed structure.

**Results** (median; formation energy also as the paper's MAE).

| Model | E_form MAE (meV/atom) | E_form median | K signed | G signed | C_V signed | Softening |
|---|---|---|---|---|---|---|
| **Ours** | 62.9 | 25.3 | +1.41 % | −4.88 % | +0.41 % | 3.63 % |
| Authors, EnvTok | 62.7 | 28.0 | +1.47 % | −5.77 % | +0.51 % | 3.77 % |
| Authors, DIRECT | 74.3 | 35.8 | +2.01 % | −8.03 % | +0.44 % | 3.90 % |
| Authors, random (4 seeds pooled) | 65.5 | 27.3 | +2.73 % | −5.62 % | +0.38 % | 3.32 % |
| MACE-OMAT-0 | 56.0 | 18.8 | +3.17 % | +1.42 % | +0.13 % | 2.40 % |

The paper notes that subset training biases G low. Our model has the smallest G
bias among the subset models, by 0.9 percentage points against the authors' EnvTok
model: 1.5 standard deviations of the random subsets (p = 0.37), so the ordering
is not resolved. The mean G error (+16 %) is larger than for the
authors' EnvTok model (+3.6 %): a handful of structures with very large positive
errors, beyond the 95th percentile, dominate the mean. Our 95th percentile
(67.7 %) is lower than theirs (73.0 %). Full distributions are in
`results/matcalc/matcalc_summary.json`.

## MD stability (`envtok-mace stability`)

- **Runs.** 80 NPT compression runs on RM24 random mixtures (77–1,500 atoms),
  using mlip-arena's own MD task: 300 → 3,000 K and 0 → 500 GPa over 10 ps.
- **Wall-clock budget.** Each run gets three attempts of 600 s wall time.
- **Outcomes.** Each run is classified as survived, physically diverged
  (singular NPT cell, or temperature above 1e5 K), OOM, other failure or
  truncated, in the paper's order of precedence.

**Validation.** On the authors' published runs, the classifier gives the
paper's numbers:

| Model | Mean completion | Divergences |
|---|---|---|
| EnvTok | 92.1 % | 6 / 80 |
| DIRECT | 92.9 % | 9 / 80 |
| MACE-OMAT-0 | 75.4 % | 31 / 80 |
| Random subsets | — | 85 / 319 (one run of random 4 is missing from the published files) |

The paper's text gives 11 % for DIRECT, which is 9 of 80.

**Speed.** The completion score depends on how fast a step is, because slow runs
are truncated by the wall-clock budget. Against the authors' runs on the same
structures, our runs were faster:

| Our backend | Runs | Median speed-up over the authors |
|---|---|---|
| cuEquivariance | 70 | 2.5× |
| e3nn | 10 | 1.35× |

The per-step medians are in `results/stability/speed_vs_authors.json`.

So every model is also scored with each run cut where the authors' EnvTok setup
would have run out of time ("at their speed"). Scoring the authors' runs this way
leaves their divergence counts unchanged. Their mean completion moves by at most
0.2 percentage points (random seed 3: 72.12 to 71.97 %), and one run of that
model changes from finished to truncated
(`results/stability/stability_summary.json`).

**Results.**

| Model | Mean completion | Finished | Physically diverged | OOM | Truncated |
|---|---|---|---|---|---|
| **Ours, at the authors' speed** | **96.1 %** | 61 | **0** | 0 | 19 |
| Ours, as measured | 99.9 % | 79 | 0 | 0 | 1 |
| Authors, EnvTok | 92.1 % | 54 | 6 | 1 | 19 |
| Authors, DIRECT | 92.9 % | 51 | 9 | 2 | 18 |
| Authors, random (4 seeds pooled) | 81.1 % | 159 / 319 | 85 / 319 | 8 / 319 | 67 / 319 |
| MACE-OMAT-0 | 75.4 % | 26 | 31 | 9 | 14 |

No run of our model diverged. This is one training run. The authors' four random
seeds range from 14 to 33 divergences, so stability under this protocol varies a
lot from run to run. The exact intervals and tests are in
[RESULTS.md](RESULTS.md#md-stability).

- One run of random seed 4 is missing from the published files. Its counts are
  over the 79 runs that exist, and the pooled counts over 319. In the mean
  completion the missing run counts as zero, as in the published summary.
- A run that was truncated or ended out of memory counts as not diverged, so the
  diverged share of all runs is a lower bound. `results/paired/stability.json`
  also has the share among the runs that reached a verdict.
- MACE-OMAT-0's 31 diverged runs do not include its 9 out-of-memory runs, which
  are classified first.

## LiTraj nebDFT2k (`envtok-mace nebdft2k`)

**Protocol.** 1,656 Li-vacancy hops, following the paper's variant of the LiTraj
recipe:

1. relax both end-points (FIRE, fmax 0.05 eV/Å, up to 10,000 steps);
2. relax the climbing-image band (k = 5 eV/Å², improved tangent, same limits);
3. take the barrier as max − min energy along the band.

A hop is scored if the largest force component is below 0.1 eV/Å. Hosts with
Hubbard-U elements are reported separately, since the DFT reference has no U.

**Validation.** Rescoring the authors' hops gives:

- 0.124 eV MAE without U for EnvTok;
- 0.148 ± 0.037 eV for the random seeds.

Both match the paper. On the hop that was checked, their model run through our
pipeline reproduces the barrier (0.48480 eV) and the optimiser step counts
(47 / 50 / 62).

**Results** (converged hops, eV).

| Model | Without U: MAE | RMSE | median abs | With U: MAE |
|---|---|---|---|---|
| **Ours** | 0.138 | 0.440 | 0.053 | 0.259 |
| Authors, EnvTok | 0.124 | 0.372 | 0.050 | 0.269 |
| Authors, DIRECT | 0.116 | 0.325 | 0.059 | 0.316 |
| Authors, random (4 seeds) | 0.148 ± 0.037 | 0.795 | 0.051 | 0.264 |
| MACE-OMAT-0 | 0.146 | 0.728 | 0.038 | 0.270 |

Each model is scored here on the hops its own band converged on, as in the paper,
so the sets differ from model to model and the table does not rank the models.
On the 552 hops without U and the 936 with U that all eight models converged,
the models are compared in
[RESULTS.md](RESULTS.md#li-ion-migration-barriers-nebdft2k)
(`results/paired/neb.csv`, `neb_pairs.csv`). Hops in one host structure are not
independent: those hops lie in 243 and 546 hosts. The intervals there resample
hosts, and the tests run on the mean of each host. The host of a hop is the part
of its `edge_id` before the first underscore.

## Homonuclear diatomics (`envtok-mace diatomics`)

**Protocol.** This is MLIP Arena's homonuclear task for each of the 68 elements:
- **Curve:** two atoms in vacuum, from 0.9 × the covalent radius to 3.1 × the
  van der Waals radius, in 0.01 Å steps.
- **Code:** the arena's own function is called without prefect, and the arena's
  smoothness metrics are computed from each curve.
- **Energy zero:** the arena puts it at the largest distance. For light elements
  that distance lies inside the 6 Å cutoff, so the curves are referenced to two
  isolated atoms computed with the same model.

**Results.** These are counts over 68 elements.

| Model | One well | Repulsive at close range | Wells deeper than 12 eV |
|---|---|---|---|
| **Ours** | 54 | 66 | H, B, C, F |
| Authors, EnvTok | 39 | 65 | N, F, Si, P, Cr, Mn |
| MACE-OMAT-0 | 57 | 67 | Ar |

The strongest homonuclear bond, N₂, is 9.8 eV, so a well deeper than 12 eV is a
curve that collapses at short range. OMat24 holds crystals, not molecules, so
these curves test the models far from their training data.

## Equation of state (`envtok-mace eos`)

**Protocol.** These are MLIP Arena's `eos_bulk` steps on its 1,000 WBM
structures. The 610 structures whose elements are all in the model's table were
run:
1. relax the positions (FIRE, fmax 0.1 eV/Å), then the cell as well
   (FrechetCellFilter, fmax 0.05 eV/Å);
2. scale the cell to 21 volumes within ±20 %, and relax the positions at each one;
3. fit a Birch–Murnaghan equation to get the bulk modulus.

**Results.** Smoothness is scored with the arena's metrics. On the 610
structures:

| Model | One well | No fit | Median \|ΔK\| against MACE-OMAT-0 |
|---|---|---|---|
| **Ours** | 597 | 1 | 3.7 GPa (606 structures) |
| Authors, EnvTok | 593 | 7 | 3.7 GPa (602 structures) |
| MACE-OMAT-0 | 598 | 3 | — |

The set has no DFT moduli, so the bulk modulus is compared with MACE-OMAT-0
rather than with DFT.

## NVE drift (`envtok-mace nve`)

**Protocol.**
- **Structures:** a fixed random sample of 20 structures from the WBM set above,
  each repeated to at least 64 atoms.
- **Velocities:** drawn at twice the target temperature, because about half of
  the kinetic energy goes into potential energy in the first steps.
- **MD:** the arena's velocity Verlet task, with 2 fs steps (0.5 fs with
  hydrogen), for 10 ps.
- **Runs:** starts at 300 and 1,000 K, in float32 and float64.
- **Drift:** the slope of a line through the total energy per atom.

**Results.** None of the 240 runs failed. The median |drift| is about 1e-4
meV/atom/ps for every model, start temperature and precision, near the
resolution of the fit, so the test cannot rank the models. Runs are reported at
their measured temperature, because some structures heat far above their start
in all three models. C27Rb27Ti81 goes from a nominal 300 K to 1,480–1,860 K, and
it has the largest drift, about 0.02 meV/atom/ps. Relaxing first would not help:
on the three structures checked, relaxation releases almost no energy.

## Phonons and thermal conductivity (`envtok-mace kappa`)

**Protocol.** This is Matbench Discovery's κ_SRME task on its 103 phononDB-PBE
binaries, with phono3py 4.1.0:
1. relax with FIRE and a FrechetCellFilter without tilt, keeping the symmetry,
   to 1e-4 eV/Å in at most 300 steps;
2. compute second- and third-order force constants from 0.01 Å displacements;
3. solve the Wigner transport equation at 300 K, on the reference's q mesh.

A structure that changes its space group or has imaginary modes gets no
conductivity and the maximum error of 2, as upstream. Forces run on a GPU
(`kappa_forces.pbs`), and the transport equation on CPU cores
(`kappa_conductivity.pbs`). The reference also holds the DFT frequencies, so the
same run gives each structure's highest frequency, and its heat capacity, free
energy and entropy at 300 K. The scoring rules are Matbench Discovery's,
implemented in `bench/kappa.py`.

**Validation.** Run through this pipeline, MACE-MPA-0 gives its published
numbers:

| Quantity | This pipeline | Published |
|---|---|---|
| κ_SRME | 0.4131 | 0.4123 |
| κ_SRE | 0.2048 | 0.2048 |
| Failure rate | 0 | 0 |

**Results.**

| Model | κ_SRME | κ_SRE | Scored 2 | ω_max MAE (THz) | C_V MAE (J/K/mol) | S MAE (J/K/mol) |
|---|---|---|---|---|---|---|
| **Ours** | 0.381 | 0.201 | 1 (PbS) | 0.62 | 0.12 | 0.64 |
| Authors, EnvTok | 0.405 | 0.222 | 0 | 0.68 | 0.15 | 0.81 |
| MACE-OMAT-0 | 0.248 | 0.127 | 0 | 0.31 | 0.066 | 0.30 |
| MACE-MPA-0 | 0.413 | 0.205 | 0 | 0.83 | 0.28 | 0.84 |

Our model's one failure is PbS, which has imaginary modes.

## WBM relaxations (`envtok-mace wbm`)

**Protocol.** This is Matbench Discovery's geometry-optimisation task:
1. **Set:** 10,000 structures, drawn with seed 0 from the 123,352 of 256,963 WBM
   structures whose elements are all in the model's table. They are written
   once from Matbench Discovery's initial and relaxed extxyz archives, with
   their checksums in `subset.json`.
2. **Relaxation:** FIRE on a FrechetCellFilter, from the initial geometry, to
   0.05 eV/Å in at most 500 steps, without symmetry constraints, in float64.
   Several workers share a GPU (`wbm_8gpu.pbs`), and finished structures are
   skipped on a rerun.
3. **Score:** pymatgen's StructureMatcher with stol 1 and no volume scaling
   compares the result with the DFT-relaxed structure. Its RMSD is normalised by
   (V/atom)^(1/3), and a pair that does not match, or a failed relaxation,
   counts as 1 in the mean.

The two archives list the atoms of about 64 % of structures in different
orders. So each record keeps its own atomic numbers, and the preparation step
checks only that the compositions agree.

**Validation.** MACE-MPA-0 reproduces its published RMSDs on the same
structures:

| Quantity | This pipeline | Published |
|---|---|---|
| Mean RMSD | 0.0850 | 0.0854 |
| No match | 688 | 690 |
| Median difference per structure, 9,309 matched in both | 4e-8 | — |

On a 200-structure pilot, float32 and float64 gave the same mean.

**Results.** The run used about 6 GPU·h.

| Model | Mean RMSD | No match | Median RMSD, matched | 90th percentile, matched | Not converged | Failed |
|---|---|---|---|---|---|---|
| **Ours** | 0.089 | 727 | 0.0068 | 0.039 | 10 | 0 |
| Authors, EnvTok | 0.092 | 745 | 0.0071 | 0.040 | 6 | 0 |
| MACE-OMAT-0 | 0.081 | 662 | 0.0052 | 0.032 | 3 | 0 |
| MACE-MPA-0 | 0.085 | 688 | 0.0062 | 0.037 | 3 | 0 |

**Caveats.**
- **The mean is mostly unmatched structures.** Over matched structures alone,
  the mean is 0.016–0.019. 496 structures match in no model.
- **Levels of theory.** WBM uses the Materials Project's DFT settings, which
  OMat24 does not, so for the three OMat24-trained models part of the RMSD
  comes from the level of theory.
- **Scope.** This is a subset with RMSD only. The F1 score for stability needs
  energies on the Materials Project footing, and is left out.

## Li-ion diffusion in solid electrolytes (`envtok-mace diffusion`)

**Protocol.**
- **Structures:** five electrolytes in the ordered structure the Materials
  Project computed: LGPS, Li7P3S11, β-Li3PS4, Li6PS5Cl and Li3InCl6. Each cell is
  repeated to at least 200 atoms, so 351–540 atoms. The cell is kept at its PBE
  volume, the same for every model, as in AIMD studies.
- **Not included:**
  - Li3YCl6, because its Y sites are partly occupied, so no database has it in
    the experimental structure;
  - LLZO, because it contains La, which is outside the model.
- **MD:** a Nosé–Hoover chain with 2 fs steps, in float32. 10 ps of
  equilibration, then 100 ps whose positions are saved every 50 fs.
- **Temperatures:** by default 600, 700, 800 and 900 K, plus 500 and 550 K for
  Li7P3S11 and 500, 550 and 650 K for β-Li3PS4, whose AIMD references reach down
  to them. That is 25 runs per model. `--temperatures` replaces the default for
  these structures. The lower temperatures were first run by hand, after the
  first 60 runs, and are now in the code.
- **Replicas:** `--seed` draws the initial velocities (default 0), so replicas of
  a run differ only in it. A replica gets its own label ending in `_s1`, `_s2`,
  and so on, which the analysis pools with the model. Seeds 1 and 2 were run for
  this work and the authors' EnvTok model in the five Materials Project cells at
  every temperature, and for all eight models in the AIMD cells at 498 and
  548 K.
- **AIMD cells:** `--aimd-cells TABLE --write FILE` writes copies of the
  structures at the cells of published AIMD runs
  (`results/diffusion/literature_aimd_D.csv`). A cell is written for every
  material and temperature with at least three AIMD runs in the table
  (`--min-runs`, default 3), which for β-Li3PS4 gives 498, 548, 598 and 648 K. The
  Materials Project cell is strained to the lattice parameters of those runs, the
  atoms moving with the cell. The copy is named `<material>_aimdcell` and runs at
  its own temperature only; for such structures `--temperatures` selects which of
  them run. The cell must be orthorhombic, and a change of a lattice parameter by
  more than 10 % is refused. For β-Li3PS4 these runs have 200 ps of production
  (`--production-ps 200`).
- **D:** the slope of the Li mean squared displacement for lags between 5 % and
  50 % of the production run (5 to 50 ps of a 100 ps run), averaged over time
  origins, after removing the drift of the framework's centre. The runner also
  gives its spread over four blocks of the run. The record of a run keeps the
  MSD at the end of the fit window and, since this version, its maximum over all
  lags (`msd_max_A2`).
- **Rescoring:** `envtok-mace diffusion --rescore --out RUN_DIR` scores finished
  runs again from their saved trajectories and rewrites their records, which adds
  `msd_max_A2` to records written before it existed. A record without a
  trajectory is left as it is. A record whose trajectory does not give back its
  diffusivity, its MSD and its two flags is also left as it is, and the command
  then ends with an error that names it. A record that names another model than
  its folder is an error as well.
- **Flags, fixed before the runs:**
  - a run is flagged rather than fitted when the Li MSD is below 3 Å² or the
    framework's MSD is above 1.5 Å²;
  - it stops as diverged if two atoms come within 0.6 Å or the temperature
    passes twice the target.

**Analysis (`envtok-mace transport`).** The runner writes one D per run with its
block error, and an unweighted Arrhenius fit (`diffusion_runs.csv`,
`diffusion_summary.json`). `envtok-mace transport` redoes the analysis from
`diffusion_runs.csv`, with an error on every number:
- **Error of a run:** the block error is too small, because it misses the
  correlation between blocks of one trajectory. He, Zhu, Epstein and Mo (npj
  Comput. Mater. 4, 18, 2018, Eqs. 8 and 9) relate the relative standard deviation
  of D to the total mean squared displacement: RSD = 3.43 / √N_eff + 0.04, with
  N_eff = max TMSD / a². TMSD is the number of Li ions times their MSD averaged
  over time origins, its maximum is taken over the whole curve against lag, and a
  is the distance between neighbouring sites of the mobile ion. Here a is 3 Å for
  every material (`--hop-A`), and the MSD is taken after removing the drift of the
  framework's centre.
- **Which TMSD the tables use:** the maximum (`msd_max_A2`) where every usable run
  of the table records it, and otherwise, for all runs alike, the value at the end
  of the fit window, a lag of 50 % of the run. The column `total_msd_from` of
  `transport_runs.csv` says which. In the stored tables it is the maximum: all
  364 runs were scored again from their trajectories. The value at the end of
  the fit window is smaller, so it would give larger errors.
  `transport_checks.json` measures by how much, combination by combination with
  the seeds pooled (the error from the maximum is 0.81 times the other, in the
  median), and gives the summed χ² of all fits. That is 88.8 on 133 degrees of
  freedom, so overall the errors still over-describe the scatter somewhat.
  Li6PS5Cl is the exception: its fits alone sum to 22.0 on 16 (first table of
  [RESULTS.md](RESULTS.md#li-ion-transport)).
- **Replicas:** the replicas of one model, structure and temperature give one D,
  their geometric mean. Its error is the larger of the estimate above for their
  summed TMSD and, from three replicas on, the standard error of their scatter.
  Two usable runs of one combination with the same seed are one run twice and are
  refused.
- **Fit:** ln D against 1/kT, weighted by those errors, over every usable
  temperature; at least three are needed. The errors are taken as real: the
  covariance is not rescaled, and the reduced χ² is reported. The covariance
  gives the error of Ea and of D at 300 K. Nernst–Einstein with an assumed Haven
  ratio of 1 then gives σ at 300 K with a one-sigma range. An unweighted fit of
  the same pooled diffusivities is kept next to it (`Ea_unweighted_eV`); the
  runner's fit of each single seed is in `diffusion_summary.json`.
- **Comparison with AIMD:** a fit is compared with an AIMD activation energy only
  over the temperatures inside the window of that AIMD study
  (`results/diffusion/literature_aimd.csv`). Where the study lists its
  diffusivities (`literature_aimd_D.csv`), these are compared directly at the same
  temperature. In the cell of the AIMD run the model's D is the one simulated
  there. In the Materials Project cell it is the model's weighted fit over the
  AIMD temperature range, read at that temperature. The AIMD runs at one
  temperature are pooled by their geometric mean, with the larger of their
  scatter and their stated errors.
- **Tables:** `transport_runs.csv`, `transport_fits.csv`, `transport_windows.csv`,
  `transport_vs_aimd_D.csv`, `transport_aimd_fits.csv` and
  `transport_checks.json`, in `results/diffusion/`. With `--rescored RUN_DIR` the
  measurement in `transport_checks.json` is made on the rescored records of that
  run directory. `envtok-mace transport-tables --write` then writes the tables of
  [RESULTS.md](RESULTS.md#li-ion-transport) from these files.

**Validation.** No published MLIP diffusion results for these models exist to
reproduce. The MSD analysis gives back the known D of random walks
(`tests/test_diffusion.py`), and the thermostat holds the mean temperature of
every run within 0.4 % of its target (`T_mean_K` of `diffusion_runs.csv`). The
weighted fit recovers a known line with its analytic errors, and its error at
300 K matches a Monte Carlo estimate (`tests/test_transport.py`). The AIMD diffusivities of β-Li3PS4, fitted by the
same code, give 0.474 ± 0.016 eV, where their paper reports 0.49 ± 0.02 eV
(`transport_aimd_fits.csv`).

**Results.** `diffusion_runs.csv` holds 364 runs: 29 per model with seed 0 (25
in the Materials Project cells and 4 in the AIMD cells), and the replicas named
above. None diverged, and in every one Li moved enough to be fitted. Six runs
are flagged for a moving framework, which leaves three combinations of model,
structure and temperature out of the fits. The tables are in
`results/diffusion/`, and [RESULTS.md](RESULTS.md#li-ion-transport) gives every
comparison.

**Caveats.**
- **Flagged runs:** the framework criterion flags six runs, all for a non-Li MSD
  above 1.5 Å² (`framework_msd_end_A2` of `diffusion_runs.csv`):
  - this work in Li7P3S11, at 800 K in the first seed (1.56 Å²) and at 900 K in
    all three seeds (2.43, 2.26 and 2.50 Å²), so its fit covers 500–800 K, with
    two seeds at 800 K;
  - DIRECT in Li7P3S11 at 900 K (1.64 Å²), so its fit covers 500–800 K;
  - random 4 in β-Li3PS4 at 900 K (1.59 Å²), so its fit covers 500–800 K.

  What moves in these runs is not analysed in any result file, for any of the
  three models, and no fit that keeps a flagged run is reported.
- **β-Li3PS4:** the AIMD reference covers 500–650 K. With only four temperatures
  in that window, the weighted fits there have errors of 0.027 to 0.054 eV
  (`transport_windows.csv`). Its AIMD runs are in the NPT cell of each
  temperature, 7 to 8 % larger in volume than the Materials Project cell, so
  only the runs in those cells are a like-for-like comparison; the fits in the
  Materials Project cell against that reference are context. In those cells the
  models ran in a supercell of 384 atoms at the lattice parameters of the AIMD
  runs, not in the supercell of the AIMD study, and no model was run at its own
  equilibrium volume: the static pressure of the starting structures
  (`pressure_GPa` of `transport_runs.csv`) is 0.4 to 1.4 GPa in the Materials
  Project cell and −1.8 to −3.5 GPa in the AIMD cells, depending on the model.
- **Li6PS5Cl:** the AIMD reference used a 52-atom cell with the lowest-energy Li
  ordering and no S/Cl site disorder, while the cell here is the 351-atom F-43m
  Materials Project cell, so they are not comparable.
- **Li3InCl6:** the AIMD references used a C2/m cell, while the Materials Project
  cell is C2, so they are not comparable.
- **Single runs:** each temperature is one run, except for the replicas named
  above (`n_replicas` of `transport_runs.csv`). Where a model has three seeds
  everywhere, its three single-seed activation energies span 0.002 to 0.12 eV,
  depending on the electrolyte (`diffusion_summary.json`), so a
  difference between two models with one run per temperature is one run against
  one run. In the Materials Project cells the errors of the two models with
  three seeds are smaller than those of the other six for that reason
  (`Ea_err_eV` of `transport_fits.csv`). The room-temperature conductivity is an
  extrapolation from the lowest fitted temperature, 500 or 600 K, down to 300 K.

## Problems found on the way

1. **phonopy / phonors mismatch.** phonopy 4.1.0 calls a function that phonors
   0.6 renamed. Every phonon calculation then fails, and matcalc records it as
   NaN without an error. phonors is pinned to 0.2.1, the authors' version.
2. **Element lookup.** The atomic-number lookup was only as long as the largest
   supported element (Z = 83). On a GPU, Z ≥ 84 indexed past its end, which is a
   device-side assertion that leaves the process unable to use CUDA. In
   Softening, whose structures cannot be filtered before they run, one actinide
   compound made every later structure on that worker fail. The table now covers
   every element, and out-of-table elements raise a normal error.
3. **cuEquivariance on a node's second GPU.** cuEquivariance launches its kernels
   on the current GPU, not on the GPU that holds the tensors. A rank that PBS
   placed on the second GPU of a node therefore failed with an illegal memory
   access at its first call.
   - It hit the MD rank and the two NEB ranks that shared a node with another
     rank. That was the ten MD runs of one rank and the 412 hops of eight
     workers. Every rank on a node's first GPU ran normally.
   - The affected runs were redone with the e3nn backend, which agrees with
     cuEquivariance to 1e-11.
   - The runners now stop a worker on a CUDA error instead of marking its
     remaining work as failed.
   - The cause was found later, in the Li diffusion runs, and earlier versions
     of this page blamed a float64 kernel fault. The calculator now makes its
     own GPU current (see the changelog).
4. **GPU memory.** A float64 e3nn worker can hold 20+ GB while relaxing phonon
   supercells. Eight, and even two, workers per 40 GB GPU ran out of memory, and
   matcalc again recorded NaN without an error. MatCalc now runs one worker per
   GPU with a retry after an out-of-memory error. Every calculator exception is
   written to a log, so no NaN is left without a cause.
5. **Wall-clock-dependent scoring.** The MD score rewards fast steps. Hence the
   speed-matched results above.
6. **κ force stage out of memory.** Four float64 workers sharing one A100 ran
   out of memory on 6–7 dense light-element cells per model, such as BN, BeO
   and AlN. The force stage now retries those records, and the run used one
   worker per GPU.
7. **Wyckoff letters depend on the setting.** In Pnma, 4a and 4b differ only by
   the choice of origin, so the letter spglib reports depends on how the cell is
   placed. An early comparison used the letters and called the β-Li3PS4 AIMD
   reference another Li ordering. The site symmetry (−1 against .m.) shows it
   is the same ordering.
