# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- **Paired statistics and the noise floor** (`envtok-mace paired`,
  `results/paired/`). Models are compared on the items all of them were scored
  on, with a paired bootstrap interval (fixed seed) and a Wilcoxon signed-rank
  test:
  - `neb.csv`, `neb_pairs.csv`, `neb_by_anion.csv`: Li barriers on the 552 hops
    without U and the 936 with U that all eight models converged. Hops of one
    host structure are not independent (243 and 546 hosts), so the intervals
    resample hosts and the tests run on per-host means;
  - `wbm_pairs.csv`, `kappa_pairs.csv`: this work against each other model;
  - `stability.json`: divergence counts over the runs that exist and over the runs
    that reached a verdict, with exact intervals; Fisher and McNemar tests; the
    heterogeneity of the four random models by Pearson's chi-square and, on the
    structures all four ran, Cochran's Q, both with exact permutation p-values;
    and exact rank tests of the selected subsets against the random draws, with
    models and with subsets as units;
  - `noise_floor.csv`, `summary.json`, `scoreboard.md`: every headline metric in
    units of the standard deviation of the four random subsets, tested with
    Student t on 3 degrees of freedom. One model against the mean of the four
    differs at the 5 % level beyond 3.56 SD, two single models beyond 4.50 SD. A
    difference between selections is called resolved where p < 0.05 and it is
    larger than the gap between the two trainings of the EnvTok subset. Every
    difference says which side is better, and `summary.json` counts the outcomes
    over sixteen summary metrics. The level is per metric.
- **Census of the six training subsets** (`envtok-mace subsets`,
  `results/subsets/`): structures, atoms, cell sizes, OMat24 sub-datasets,
  parents, prototypes, space groups, overlaps, force magnitudes, elements, and a
  proxy for the cost of relabelling in three regimes. The DIRECT and random
  subsets are extracted from OMat24 by `scripts/nscc/extract_subsets.pbs`.
- **Li transport with errors** (`envtok-mace transport`,
  `results/diffusion/transport_*.csv`, `transport_checks.json`). Each diffusivity
  gets the error of He et al. (2018, Eqs. 8 and 9) from its total mean squared
  displacement, the Arrhenius fits are weighted, and the conductivity at 300 K
  gets a one-sigma range.
  - Runs: 364 in `diffusion_runs.csv`, none diverged. All eight models (this
    work, the authors' EnvTok, DIRECT and four random-subset models, and
    MACE-OMAT-0) ran in every structure at every temperature, and in the AIMD
    cells of β-Li3PS4. Two further velocity seeds were run for this work and the
    authors' EnvTok model in the Materials Project cells, and for every model at
    498 and 548 K in the AIMD cells.
  - He et al. take the maximum of the total mean squared displacement over the
    whole curve against lag. The tables use it where every usable run records it,
    and otherwise the value at the end of the fit window, which gives larger
    errors; `total_msd_from` says which, and `transport_checks.json` measures the
    difference and gives the summed χ² of all fits. Every run was scored again
    from its trajectory, so the stored tables use the maximum.
  - Replicas with other initial velocities are pooled: the error is the larger of
    that estimate for their summed displacement and, from three replicas on, the
    standard error of their scatter. Replicas with the same seed, or of
    different cells, are refused.
  - Fits are compared with AIMD over the temperatures of each AIMD study. For
    β-Li3PS4 the diffusivities are compared with the AIMD runs of Žguns and Yildiz
    (2022, `literature_aimd_D.csv`), in the Materials Project cell and in the
    cells of their runs.
  - `envtok-mace transport-tables --write` writes the tables of the Li-transport
    section of `docs/RESULTS.md` from those files, `diffusion_runs.csv` and the
    two literature tables, and a test fails when the section is older than the
    files. The runs left out of the fits are counted run by run and per
    combination of model, structure and temperature, and the first table gives
    the summed χ² of the fits per structure as well.
- **Data scaling** (`envtok-mace scaling`, `results/matcalc/data_scaling*.csv`):
  the MatCalc-Bench metrics of the authors' random subsets of 0.92, 1.8 and 6.5
  million atoms, four draws each, next to the selected subsets.
- **Level of theory of MatPES** (`envtok-mace theory-level`,
  `results/accuracy/matpes/element_offsets*`): errors on MatPES bulk against
  held-out OMat24, for three models. Every number on MatPES bulk has the same
  number on held-out OMat24 next to it: the energy and force MAE of each test set,
  the force MAE of held-out OMat24 with the elements in the proportions of MatPES
  bulk, per-element errors and their ratios, and the correlation of the
  per-element energy MAE between models on both sets.
- **Figures** `subsets`, `variance`, `redundancy` and `li_transport`.
- **Diffusion runner:** `--seed` for replicas with other initial velocities; the
  lower temperatures of Li7P3S11 and β-Li3PS4 are part of the default
  temperatures; `--aimd-cells` writes the structures strained to the cells of
  published AIMD runs, for the temperatures with at least `--min-runs` AIMD runs
  (default 3), and such a structure runs at its own temperature only. The record
  of a run keeps the maximum of the mean squared displacement over all lags.
  `--rescore` scores finished runs again from their saved trajectories, and
  refuses a record whose trajectory does not give back its scores.
- **Public API:** `envtok_mace.load_model` and `envtok_mace.load_calculator`.
  They leave torch's default dtype as it was ([docs/USAGE.md](docs/USAGE.md)).
- **Documentation:** [docs/RESULTS.md](docs/RESULTS.md) (every benchmark in
  full), [docs/SUBSETS.md](docs/SUBSETS.md),
  [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md),
  [docs/REPRODUCE.md](docs/REPRODUCE.md) (the command and the files behind each
  figure and table) and [docs/USAGE.md](docs/USAGE.md).
- `CITATION.cff` lists the further works the repository uses: DIRECT, MatPES,
  MatCalc, pymatgen, Matbench Discovery, phono3py, LiTraj, He et al. (2018) and
  Žguns and Yildiz (2022).

### Changed

- **Documentation split.** The README is a short page: question, findings,
  scoreboard, use and reproduction. The tables, figures and captions it held are
  in `docs/RESULTS.md` and `docs/IMPLEMENTATION.md`.
- **The `overview` figure is redrawn.** Panel d shows the median absolute
  shear-modulus error, and panel f the barrier MAE on the hops all models
  converged. Panels e and f carry 95 % intervals, those of the barriers from a
  bootstrap over host structures. A grey band marks the 95 % prediction band for
  one more random draw, the mean ± 3.56 standard deviations of the four.
- A mace-torch model with a setting this implementation does not have is refused
  by name when it is loaded, and so is a learned parameter without a counterpart
  here. Before, such weights could load and give other energies.
- The ASE calculator raises ASE's `PropertyNotImplementedError`, with the reason,
  when the stress of a cell that is not periodic in three directions is asked
  for.

### Removed

- **Figure `gap_id_ood`.** It set a pooled mean on held-out OMat24 against
  per-structure medians on MatPES. With pooled means on all three sets, the force
  error of this work is 1.29, 1.13 and 1.16 times that of MACE-OMAT-0, so the
  ratio does not rise with the distance from the training data.
- **Figure `li_diffusion`.** `li_transport` replaces it: it draws the error of
  each diffusivity, except for the four random draws, and compares with AIMD at
  the temperatures and at the lattice parameters of the AIMD runs.

### Fixed

Corrections of statements in earlier versions of the README and of `docs/`.

- **Training time:** 21.7 h and 173 GPU-hours, the sum of `epoch_seconds`, not
  22 h and 176.
- **Last archived checkpoint:** the force MAE is 110.8 meV/Å on the validation
  set and 108.9 on the held-out test sample. The two had been exchanged.
- The statement that re-scored checkpoints reproduce the logged validation
  metrics to 1e-8 had no file behind it and is removed.
- **Node layout:** "7 nodes" is recorded for the pilot scaling run. The node
  layout of the main run was not recorded.
- **Training throughput:** 94 % of mace-torch is with the cuEquivariance kernels.
  With the e3nn backend it is 213 against 311 structures/s.
- **Wording:** the code is written without importing mace-torch and follows its
  conventions so that its weights load. It was described as independent of it.
- **MatPES rerun check:** the stored quantity is a median relative difference of
  the per-atom force-error norm of 6.9e-6, with 472 of 3,011,678 atoms differing
  by more than 1e-3 eV/Å. The "1.5e-6 eV/Å" of earlier versions was in no file.
- **MatPES level of theory:** MatPES is PBE without Hubbard U, and OMat24 has U on
  the oxides and fluorides of eight metals. Energies on MatPES carry that offset;
  `docs/MATPES.md` and `docs/RESULTS.md` now say so.
- **MatCalc pipeline check:** stated as stored: 40 structures per task, moduli,
  heat capacity and softening to 2e-10 relative, formation energy to a median of
  2e-4.
- **MD stability:** the published DIRECT runs do not differ from the paper, whose
  text gives 11 %, which is 9 of 80. The counts now carry exact intervals and
  tests, and MACE-OMAT-0's count is said to exclude its 9 out-of-memory runs. One
  run of the fourth random-subset model is missing from the published files, so
  the pooled random count is 85 of 319 runs, not of 320.
- **MD stability, speed-matched scoring:** scoring the authors' runs at the EnvTok
  step speed leaves their divergence counts unchanged, not their completion.
- **Li barriers:** each model's MAE on its own converged hops no longer ranks the
  models. The models are compared on the hops all of them converged.
- **Latent distance:** "at equal distance the three sets have similar errors" is
  withdrawn. The median force errors agree only in the two nearest deciles.
- **WBM:** "496 structures match in no model" refers to four models, MACE-MPA-0
  included. κ_SRME and the WBM RMSD now carry paired intervals.
- **Li transport:** block errors of the diffusivities were too small, the fits
  were unweighted, and a fit over 500 to 900 K was set against an AIMD value for
  500 to 650 K. The model card now gives the weighted fits over the window of
  each AIMD study. The activation energies of v1.1.0 came from one velocity
  seed per temperature: for this work in LGPS, three seeds give 0.193, 0.128
  and 0.150 eV one by one (`diffusion_summary.json`) and 0.159 ± 0.019 eV
  pooled, where v1.1.0 gave 0.193 eV. The AIMD runs of β-Li3PS4 are in cells 7
  to 8 % larger than the Materials Project cell, and the documents now say that
  only the runs in those cells are a like-for-like comparison. The remark that
  the PS4 and P2S7 units of Li7P3S11 rotate in the flagged runs of this work
  had no file behind it and is removed; the six flagged runs of three models
  are now listed alike.
- **Numbers that had no file:** the share of MatPES atoms with a DFT force below
  1e-6 eV/Å, and the share of held-out atoms above 5 eV/Å, are replaced by
  numbers from `results/accuracy/` and `results/subsets/`.
- **Rounding:** the mean held-out energy MAE of the random subsets is 26.68
  meV/atom (was 26.69), the pooled non-bulk force MAE of this work 320.7 meV/Å
  (was 320.8), the median heat-capacity error of the authors' EnvTok model
  +0.51 % (was +0.52 %), and the median softening of DIRECT 3.90 % (was 3.91 % in
  `docs/BENCHMARKS.md`). `docs/MATPES.md` gave the non-bulk median of the authors'
  EnvTok model as about 0.1 eV/Å; it is 252 meV/Å.
- **Inference speed:** with the e3nn backend the largest float32 system that ran
  has 4,000 atoms, and 8,788 ran out of memory; 16,384 was not run. The CPU cost
  is 6.6 to 8.8 ms per atom in float32 and 11.0 to 14.0 in float64.
- `docs/BENCHMARKS.md` says which models each benchmark covers, and describes the
  current Li-diffusion protocol and its error model.
- `docs/NSCC.md` had a stale local path, and did not say that the multi-GPU jobs
  start their processes with `pbsdsh` and not with `mpiexec`. It now covers the
  validation split, the pilot, training and evaluation.
- `results/stability/speed_vs_authors.json` put the ten e3nn runs down to a
  cuEquivariance kernel fault. The cause was that the calculator did not make
  its own GPU current.
- A misspelt backend name selected cuEquivariance without a word; it is now
  refused.

## [1.1.0] - 2026-11-05

### Added

- **Per-structure predictions.** `eval --save-predictions DIR` and
  `matpes --save-predictions` write every structure's predicted and DFT energy,
  forces and stress to an HDF5 file per model (`eval/predictions.py`). The
  reported metrics do not change.
- **`envtok-mace accuracy`** reduces those files to small tables for
  `results/accuracy/`: parity histograms, error quantiles, and errors per
  element, per OMat24 sub-dataset and against the DFT force magnitude.
  `scripts/nscc/accuracy.pbs` runs the whole chain on the cluster.
- **Accuracy against DFT.** Tables and six figures for the held-out OMat24 frames
  and MatPES, for this work, the authors' EnvTok model and MACE-OMAT-0: parity
  plots of energy, forces and stress, force error per element on a periodic table,
  errors per OMat24 sub-dataset next to its share of the training set, and force
  error against the size of the force. The totals reproduce the published tables
  to better than 1e-7 on OMat24 and 2e-5 on MatPES; no earlier number changes.
- `envtok-mace learning-curves` reduces the trainer's step log to a per-epoch
  training loss. It also collects the evaluations of the checkpoints archived
  every 25 epochs on fixed training and held-out subsets, so the training figure
  can show train against validation loss, and train/validation/test errors
  against epoch.
- **Diatomic curves** (`envtok-mace diatomics`, `results/diatomics/`, figure
  `diatomics`). MLIP Arena's homonuclear task covers all 68 elements, for this
  work, the authors' EnvTok model and MACE-OMAT-0. Curves are referenced to two
  isolated atoms. The arena's smoothness metrics are reported per element, with
  counts of single-well curves and of wells deeper than any homonuclear bond.
- **Equation of state** (`envtok-mace eos`, `results/eos/`, figure `eos`). MLIP
  Arena's EOS steps on its WBM set, for this work, the authors' EnvTok model and
  MACE-OMAT-0: the 610 of 1,000 structures with every element in the model's table.
  The arena's smoothness metrics are reported per structure. The Birch-Murnaghan
  bulk modulus is compared with MACE-OMAT-0, because the set has no DFT moduli.
- **NVE drift** (`envtok-mace nve`, `results/nve/`, figure `nve_drift`). The
  total-energy drift over 10 ps on 20 WBM supercells, in float32 and float64, for
  the same three models. Runs start at a nominal 300 and 1000 K and are shown at
  their measured temperature, because some structures heat up well above their
  start in all three models.
- **Phonons and thermal conductivity** (`envtok-mace kappa`,
  `scripts/nscc/kappa_forces.pbs` and `kappa_conductivity.pbs`, `results/kappa/`,
  figure `kappa`). Matbench Discovery's κ_SRME protocol on its 103 phononDB-PBE
  binaries with phono3py 4.1.0, for this work, the authors' EnvTok model,
  MACE-OMAT-0 and MACE-MPA-0. Forces run on a GPU and the Wigner transport
  equation on CPU cores. Each structure also gets ω_max and the heat capacity,
  free energy and entropy at 300 K against the DFT phonons. MACE-MPA-0 reproduces
  its published κ_SRME (0.4131 against 0.4123), κ_SRE (0.2048) and failure rate (0).
- **WBM relaxations** (`envtok-mace wbm`, `scripts/nscc/wbm_8gpu.pbs`,
  `results/wbm/`, figure `wbm`). Matbench Discovery's geometry-optimisation
  protocol on 10,000 WBM structures, drawn with a fixed seed from those whose
  elements are all in the model's table:
  - Relaxation: FIRE on a FrechetCellFilter to 0.05 eV/Å, for at most 500 steps,
    in float64, for this work, the authors' EnvTok model, MACE-OMAT-0 and
    MACE-MPA-0.
  - Scoring: the normalised RMSD to the DFT-relaxed structure, from
    StructureMatcher. A pair that does not match counts as 1 in the mean.
  - MACE-MPA-0 reproduces its published RMSD on the same structures: 0.0850
    against 0.0854, with a median per-structure difference of 4e-8.
  - Mean RMSD: 0.089 (this work), 0.092 (authors) and 0.081 (MACE-OMAT-0).
    Most of each mean comes from the 7 % of structures that do not match, and
    496 of those match in no model.
  - Only the RMSD is reported. The F1 score for stability is out of scope.
  - The OMat24-trained models are compared with DFT that uses the Materials
    Project's settings, so part of the gap is the difference between the two
    levels of theory.
- **Li-ion diffusion in solid electrolytes** (`envtok-mace diffusion`,
  `scripts/nscc/diffusion_8gpu.pbs`, `results/diffusion/`, figure `li_diffusion`).
  Five electrolytes (LGPS, Li7P3S11, β-Li3PS4, Li6PS5Cl, Li3InCl6) were run
  for this work, the authors' EnvTok model and MACE-OMAT-0:
  - Setup: the ordered Materials Project structures, as 351 to 540 atoms, at
    fixed cell. NVT MD at 600, 700, 800 and 900 K, with 10 ps equilibration and
    100 ps production.
  - Added after those runs: 500 and 550 K for Li7P3S11, so that this work has
    three usable temperatures, and 500, 550 and 650 K for β-Li3PS4, to cover the
    AIMD window.
  - Analysis: D comes from the Li mean squared displacement, and Ea from an
    Arrhenius fit over every usable temperature. σ at 300 K is extrapolated with
    Nernst–Einstein, taking a Haven ratio of 1.
  - All 75 runs finished without divergence.
  - Three electrolytes have AIMD values for the same structure; DOIs are in
    `literature_aimd.csv`. For LGPS the fitted Ea is 0.193 eV (this work),
    0.162 eV (authors) and 0.149 eV (MACE-OMAT-0), against 0.21 ± 0.04 eV. For
    Li7P3S11 it is 0.166, 0.174 and 0.171 eV, against 0.187 eV.
  - For β-Li3PS4, AIMD gives 0.49 ± 0.02 eV from 500 to 650 K. Fitted over the
    same temperatures, the models give 0.257, 0.220 and 0.391 eV, and over 500
    to 900 K, 0.266, 0.214 and 0.286 eV.
  - This work's Li7P3S11 fit leaves out 800 and 900 K. There its PS4 and P2S7
    units rotate, while P stays on its sites with four S. The framework
    criterion, fixed before the runs (non-Li MSD above 1.5 Å²), counts this as
    flow.
  - The Li3InCl6 references used a C2/m cell, and the Materials Project cell is
    C2, so they are not comparable.
- **`envtok-mace export-mace`** writes a model as a mace-torch file, which works
  with `MACECalculator` and compiles for LAMMPS without this package. In float64
  it agrees with this package to 1e-13 eV/Å once the rounding of the ZBL exponents
  in a float32-trained model is removed, and to 7e-7 eV/Å with it.
- **Inference speed** (`bench-speed --mode infer`, `scripts/nscc/bench_infer.pbs`,
  `results/benchmarks/inference_*.jsonl`, figure `inference_speed`): the time and
  memory of one calculator call from 4 to 23,328 atoms, on an A100 with either
  backend and on 16 CPU cores, in float32 and float64.
- **Model card** (`docs/MODEL_CARD.md`): training data, level of theory, intended
  use, limits, accuracy and speed.
- **Physics tests:** extensivity under supercells, forces summing to zero,
  locality beyond the cutoff, and smoothness as a pair crosses the cutoff.

### Changed

- The training figure has five panels: loss, force, energy and stress MAE, and
  the learning rate. Each panel shows the training, validation and held-out
  test sets: the training loss comes from the step log, and the training- and
  test-set errors from the 27 archived checkpoints
  (`results/runs/envtok_8gpu/train_loss.csv`, `checkpoints.csv`). The
  validation loss and stress MAE were logged before but not drawn.

- The README and the test skip message say how to enable the tests that are
  skipped by default: the authors' models from Zenodo and the `bench` extra.
- The README states the single-GPU training throughput against mace-torch, and
  `docs/BENCHMARKS.md` names the file behind the MD speed-ups.
- `results/eval/val10_ours_epoch510_vs_authors.json` is now
  `results/eval/val10_authors_envtok.json`. It keeps only the authors' model,
  which is the reference line in the training figure. The entry for a
  mid-training checkpoint of ours is dropped; the training curve has every epoch.
- The ID/OOD table and the figures read the benchmark summaries through one
  loader (`analysis/results_io.py`) that maps the models' names in the different
  files to one set. The table and every figure are byte-identical to before.
- MatCalc, nebDFT2k and MD stability share their rank placement, wall-clock
  timeout, failure handling and worker spawning (`bench/_runner.py`). Sharding
  and scoring are unchanged.

### Fixed

- `results/matpes/tables/matpes_tables.json` labelled its values meV although
  they are in eV; the labels now say eV. The values and the meV CSV tables are
  unchanged.
- `docs/NSCC.md` gave CUDA builds that `setup_env.sh` no longer offers.
- With the cuEquivariance backend, the ASE calculator failed with an illegal
  memory access on any GPU but the first, because the kernels launch on the
  current GPU. It now makes its own GPU current around loading and every call.
  A benchmark worker that hits a device fault stops without writing a result, so
  no earlier number is affected. Its message now includes the CUDA error.
  - This was also the fault that v1.0.0 hit in one MD rank and two NEB ranks,
    which `docs/BENCHMARKS.md` had put down to a float64 kernel fault. In v1.0.0
    those runs were redone with e3nn, so its numbers stand.
- `envtok_mace.__version__` said 0.1.0; it now follows the release version.

### Removed

- Empty-directory placeholders (`.gitkeep`) from folders that now hold files.

## [1.0.0] - 2026-10-24

Public release with the trained weights.

### Added

- **Weights.** Trained weights attached to the release as `mace-envtok-1.0.0.pt`
  (CC BY 4.0), in the e3nn format that needs only the base dependencies.
  `load_model(path, backend="cueq")` converts them for the GPU kernels.
- **`envtok-mace export-weights`**, which writes a training checkpoint as such a
  portable file, with its provenance.

### Fixed

- A checkpoint written on a GPU node now loads on a machine without
  cuEquivariance's GPU kernels.
  - The kernels change which derived constants cuEquivariance registers, and
    loading was strict about them.
  - These constants are no longer read from checkpoints at all. A saved copy
    carries the float32 precision it was built in, which put errors of up to
    2e-7 relative into float64 runs. The float64 MD-stability and NEB runs made
    on the cluster with the cuEquivariance backend carry these errors, which are
    below the precision of every reported number.
- Every font in the SVG figures now falls back to a sans-serif face, so viewers
  without Arial do not see a serif fallback.

### Removed

- The working plan (`docs/PLAN.md`) from the repository; the README and `docs/`
  describe the project as built.

## [0.9.0] - 2026-10-24

First complete state: the model is implemented, trained and evaluated on every
benchmark of the reproduced paper. Kept private until the 1.0.0 release.

### Added

- **Model.** MACE written from scratch in PyTorch with e3nn and cuEquivariance
  backends: Agnesi-transformed Bessel radial basis, density-normalised
  interactions, symmetric contraction over generalised Clebsch–Gordan
  tensors, ZBL repulsion, forces and stress by autograd. Matches mace-torch
  0.3.14 to 1e-13 in float64 with the authors' released weights
  ([docs/PARITY.md](docs/PARITY.md)).
- **Data.** OMat24 subset extraction by structure id, neighbour lists, flat
  HDF5 storage and load-balanced batching.
- **Training.** Multi-node DDP with loss normalisation across ranks and
  micro-batches. The global batch is independent of GPU count, and resume is
  exact, including on a different number of GPUs. Also EMA, AMSGrad,
  ReduceLROnPlateau, early stopping, walltime and NaN guards.
- **Cluster.** NSCC ASPIRE 2A job scripts for single GPUs scattered over
  several nodes ([docs/NSCC.md](docs/NSCC.md)).
- **Results.** Training run on 8 A100 GPUs, 22 h, early stop at epoch 696.
  Evaluation on held-out OMat24 validation data, MatPES, MatCalc-Bench, MD
  stability and nebDFT2k, each validated first against the authors' published
  results ([docs/MATPES.md](docs/MATPES.md),
  [docs/BENCHMARKS.md](docs/BENCHMARKS.md)).
- **Analysis.** An ID / dataset-shift / OOD summary table, and force error
  against latent-space distance from the training data.
- **Figures.** Eight figures drawn from `results/` by `envtok-mace figures`,
  with an automatic layout check.
- **Repository.** CI for tests and lint, pre-commit hooks (ruff),
  `CITATION.cff` and this changelog.

### Fixed

- The element lookup overran its table for Z ≥ 84, a device-side assertion on
  GPU that left the process unable to use CUDA.
- Benchmark workers now stop on a CUDA device error instead of marking all
  their remaining work as failed.
- MatCalc phonon results: pinned phonors 0.2.1 (0.6 makes every phonon
  calculation NaN with phonopy 4.1.0), one worker per GPU against
  out-of-memory failures, and every calculator exception is logged.

[Unreleased]: https://github.com/E1582271-dotcom/MACE-Envtok/compare/v1.1.0...HEAD
[1.1.0]: https://github.com/E1582271-dotcom/MACE-Envtok/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/E1582271-dotcom/MACE-Envtok/releases/tag/v1.0.0
[0.9.0]: https://github.com/E1582271-dotcom/MACE-Envtok/releases/tag/v0.9.0
