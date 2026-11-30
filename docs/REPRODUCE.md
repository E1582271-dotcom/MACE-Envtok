# Reproducing the numbers and figures

Every reported number is in a small file under [results/](../results), and every
figure is drawn from those files. This page maps each figure and each table of
the README and of [RESULTS.md](RESULTS.md) to the command that makes it and the
files it reads, and then gives the whole pipeline in order.

- [From the repository alone](#from-the-repository-alone)
- [Figures](#figures)
- [Tables](#tables)
- [Inputs that are not in the repository](#inputs-that-are-not-in-the-repository)
- [The full pipeline, in order](#the-full-pipeline-in-order)

## From the repository alone

```bash
uv sync                           # Python 3.12, torch 2.7.1, e3nn 0.4.4 (+ mace-torch for the tests)
uv run pytest                     # unit, parity, distributed, analysis and figure tests
uv run envtok-mace transport      # Li transport with errors: results/diffusion/transport_*.csv, transport_checks.json
uv run envtok-mace transport-tables --write   # the Li-transport tables of docs/RESULTS.md, from those files
uv run envtok-mace paired         # paired statistics and the noise floor: results/paired/
uv run envtok-mace theory-level   # per-element errors, MatPES against OMat24: results/accuracy/matpes/element_offsets*
uv run envtok-mace id-ood         # results/tables/id_ood_summary.csv and .md
uv run envtok-mace figures        # every figure: results/figures/
uv run envtok-mace train --config configs/train/debug_cpu.yaml   # tiny end-to-end training run on CPU
```

- **These six analysis commands read only `results/`.** Run as above, they
  rewrite the stored tables and figures, and the tables of one section of
  RESULTS.md. The tables come out byte for byte the same. The bootstrap intervals
  of `paired` use a fixed seed (0,
  [results/paired/settings.json](../results/paired/settings.json)); its
  permutation and rank tests are exact and use no random numbers.
- **Order.** `transport` comes before `transport-tables`, which writes the tables
  of the Li-transport section of [RESULTS.md](RESULTS.md#li-ion-transport) from
  the five `transport_*.csv` files, `transport_checks.json`, `diffusion_runs.csv`
  and the two literature tables; a test fails when that section is older than
  the files. `paired` comes before `figures`: the
  `overview` figure reads `paired/neb.csv` and `paired/stability.json`, and the
  `variance` figure `paired/noise_floor.csv`. `paired` does not read the transport
  tables.
- **Tests that need inputs.** A test whose input is absent is skipped, and
  `pytest` prints the reason. The inputs are the authors' models and id lists
  from Zenodo, the `bench` extra, the released weights, and the authors' MatCalc
  outputs:

```bash
bash scripts/data/download_zenodo.sh local/zenodo subsets.zip models.zip   # the authors' id lists and models (358 MB)
uv sync --extra bench                                                      # the benchmark libraries, pinned to the authors' versions
gh release download v1.0.0 -p '*.pt' -D local/release/v1.0.0               # the released weights, 35 MB
```

The GPU kernels are the `cueq` extra (Linux with CUDA 12).

## Figures

Every figure is drawn by `envtok-mace figures`, or one at a time by
`envtok-mace figures --only NAME`, into `results/figures/NAME.svg`, `.pdf` and
`.png`. The files it reads are all under `results/`.

| Figure | Shown in | Files read |
|---|---|---|
| `overview` | README, RESULTS.md | `eval/val90_heldout_all.json`, `eval/val90_heldout_omat0.json`, `matpes/tables/matpes_tables.json`, `matcalc/matcalc_summary.json`, `stability/stability_summary.json`, `nebdft2k/nebdft2k_summary.json`, `paired/neb.csv`, `paired/stability.json` |
| `variance` | README, RESULTS.md | `paired/noise_floor.csv` |
| `subsets` | README, SUBSETS.md | `subsets/census.csv`, `cells.csv`, `sources.csv`, `relabel_cost.csv` |
| `redundancy` | README, SUBSETS.md | `subsets/redundancy_by_source.csv`, `matcalc/data_scaling.csv` |
| `li_transport` | README, RESULTS.md | `diffusion/transport_runs.csv`, `transport_vs_aimd_D.csv`, `literature_aimd_D.csv` |
| `parity`, `parity_matpes_bulk`, `parity_matpes_non_bulk` | RESULTS.md | `accuracy/omat24_val90/parity.json`, `summary.json`; `accuracy/matpes/parity.json`, `summary.json` |
| `element_errors` | RESULTS.md | `accuracy/omat24_val90/per_element.csv` |
| `error_by_source` | RESULTS.md | `accuracy/omat24_val90/per_source.csv`, `training_sources.csv` |
| `error_vs_force` | RESULTS.md | `accuracy/omat24_val90/force_magnitude.csv`, `accuracy/matpes/force_magnitude.csv` |
| `matpes_tail` | RESULTS.md | `matpes/tables/f_mae_comp_exceedance.csv` |
| `md_divergence` | RESULTS.md | `stability/stability_runs.csv` |
| `neb_parity` | RESULTS.md | `nebdft2k/nebdft2k_hops.csv`, `nebdft2k_summary.json` |
| `latent_distance` | RESULTS.md | `latent/latent_ours.json`, `latent_authors_envtok.json` |
| `diatomics` | RESULTS.md | `diatomics/diatomics_curves.json`, `diatomics_summary.json` |
| `eos` | RESULTS.md (linked) | `eos/eos_structures.csv`, `eos_summary.json` |
| `nve_drift` | RESULTS.md (linked) | `nve/nve_runs.csv` |
| `kappa` | RESULTS.md | `kappa/kappa_structures.csv`, `kappa_summary.json` |
| `wbm` | RESULTS.md | `wbm/wbm_structures.csv`, `wbm_summary.json` |
| `training` | IMPLEMENTATION.md | `runs/envtok_8gpu/epochs.csv`, `train_loss.csv`, `checkpoints.csv`, `eval/val10_authors_envtok.json` |
| `scaling` | IMPLEMENTATION.md | `benchmarks/pilot_8gpu_scattered.json` |
| `inference_speed` | IMPLEMENTATION.md, MODEL_CARD.md (linked) | `benchmarks/inference_a100.jsonl`, `inference_cpu16.jsonl` |

## Tables

The first two tables are those of the README. The others are those of
[RESULTS.md](RESULTS.md), in its order. "From `results/`" means that the command
needs nothing else. The job scripts are in `scripts/nscc/`.

| Table | File in `results/` | Command that writes it | It reads |
|---|---|---|---|
| Noise-floor scoreboard and its counts (README, RESULTS.md) | `paired/scoreboard.md`, `paired/noise_floor.csv`, `paired/summary.json` | `envtok-mace paired` | from `results/`: `eval/`, `matpes/tables/`, `matcalc/matcalc_summary.json`, `stability/stability_runs.csv`, `stability_summary.json`, `nebdft2k/`, `diatomics/`, `kappa/`, `wbm/` |
| What the subsets are (README, SUBSETS.md) | `subsets/census.csv`, `sources.csv`, `overlap.csv`, `cells.csv`, `forces.csv`, `elements.csv`, `relabel_cost.csv`, `redundancy_by_source.csv` | `envtok-mace subsets --frames ...` | the authors' six id lists; the structures from `extract.pbs` and `extract_subsets.pbs`; `accuracy/omat24_val90/` |
| Data scaling (SUBSETS.md) | `matcalc/data_scaling.csv`, `data_scaling_summary.csv` | `envtok-mace scaling --archive DIR` | the authors' MatCalc outputs (`benchmarks_matcalc.zip`); `matcalc/matcalc_summary.json` |
| Held-out OMat24 | `eval/val90_heldout_all.json`, `val90_heldout_omat0.json` | `envtok-mace eval` (`eval.pbs`) | the models; the 90 % held-out frames |
| MatPES force errors | `matpes/tables/*.csv`, `matpes_tables.json` | `envtok-mace matpes`, then `matpes --tables` (`matpes.pbs`) | the models; the MatPES test set; the authors' per-structure files |
| MatPES rerun check | `matpes/rerun_check.json` | recorded from `envtok-mace matpes --compare` | the rerun of the authors' EnvTok model; their per-atom file |
| Level of theory | `accuracy/matpes/element_offsets.csv`, `element_offsets_summary.json` | `envtok-mace theory-level` | from `results/`: `accuracy/matpes/per_element.csv`, `accuracy/omat24_val90/per_element.csv`, and the `summary.json` of both folders |
| Accuracy per element, sub-dataset and force size | `accuracy/omat24_val90/`, `accuracy/matpes/` | `envtok-mace eval --save-predictions`, `matpes --save-predictions`, then `envtok-mace accuracy` (`accuracy.pbs`) | three models; the held-out frames; the MatPES test set |
| MatCalc-Bench | `matcalc/matcalc_summary.json` | `envtok-mace matcalc`, `--merge`, `--summary` (`matcalc_8gpu.pbs`) | the model; MatCalc's four benchmark files; the authors' CSVs |
| MatCalc pipeline check | `matcalc/rerun_check.json` | recorded from the 40-structure rerun in `matcalc_8gpu.pbs` | the authors' EnvTok model; their CSVs |
| MD stability | `stability/stability_summary.json`, `stability_runs.csv` | `envtok-mace stability`, `--aggregate`, `--summary --speed-ref authors_envtok` (`stability_8gpu.pbs`) | the model; MLIP Arena's `random-mixture.db`; the authors' runs |
| MD stability, intervals and tests | `paired/stability.json` | `envtok-mace paired` | from `results/`: `stability/stability_runs.csv` |
| Li barriers, each model on its own hops | `nebdft2k/nebdft2k_summary.json`, `nebdft2k_hops.csv` | `envtok-mace nebdft2k`, `--summary` (`nebdft2k_8gpu.pbs`) | the model; LiTraj's nebDFT2k; the authors' runs |
| Li barriers on common hops, paired by host structure | `paired/neb.csv`, `neb_pairs.csv`, `neb_by_anion.csv` | `envtok-mace paired` | from `results/`: `nebdft2k/nebdft2k_hops.csv` |
| Error against latent distance | `latent/latent_ours.json`, `latent_authors_envtok.json` | `envtok-mace latent --extract`, then `--analyze` (`latent.pbs`) | two models; training, held-out and MatPES frames |
| ID / shift / OOD summary | `tables/id_ood_summary.csv`, `.md` | `envtok-mace id-ood` | from `results/` |
| Diatomic curves | `diatomics/` | `envtok-mace diatomics`, `--summary` | three models |
| Equation of state | `eos/` | `envtok-mace eos`, `--summary` (`eos.pbs`) | three models; MLIP Arena's `wbm_subset.db` |
| NVE drift | `nve/` | `envtok-mace nve`, `--summary` (`nve.pbs`) | three models; `wbm_subset.db` |
| Thermal conductivity | `kappa/` | `envtok-mace kappa --stage forces`, `--stage conductivity`, `--summary` (`kappa_forces.pbs`, `kappa_conductivity.pbs`) | four models; Matbench Discovery's phononDB-PBE structures and reference |
| Thermal conductivity, paired | `paired/kappa_pairs.csv` | `envtok-mace paired` | from `results/`: `kappa/kappa_structures.csv` |
| WBM relaxations | `wbm/` | `envtok-mace wbm --prepare`, run, `--summary` (`wbm_8gpu.pbs`) | four models; Matbench Discovery's WBM archives; MACE-MPA-0's published RMSDs |
| WBM relaxations, paired | `paired/wbm_pairs.csv` | `envtok-mace paired` | from `results/`: `wbm/wbm_structures.csv` |
| Li transport, runs | `diffusion/diffusion_runs.csv`, `diffusion_summary.json` | `envtok-mace diffusion`, `--summary` (`diffusion_8gpu.pbs`) | the models; the five Materials Project structures; `literature_aimd_D.csv` for the AIMD cells |
| Li transport, every table of RESULTS.md | `diffusion/transport_runs.csv`, `transport_fits.csv`, `transport_windows.csv`, `transport_vs_aimd_D.csv`, `transport_aimd_fits.csv`, `transport_checks.json` | `envtok-mace transport`, then `envtok-mace transport-tables --write` | from `results/`: `diffusion_runs.csv`, `literature_aimd.csv`, `literature_aimd_D.csv`; with `--rescored`, the rescored records of a run directory |
| Training run (IMPLEMENTATION.md) | `runs/envtok_8gpu/` | `envtok-mace train`; `envtok-mace eval` on the archived checkpoints, then `envtok-mace learning-curves` | the EnvTok training set; the 10 % validation subset |
| Training speed and scaling (IMPLEMENTATION.md) | `benchmarks/speed_a100_val_r300s.jsonl`, `pilot_8gpu_scattered.json` | `envtok-mace bench-speed` (`bench_speed.pbs`); `pilot_8gpu.pbs` | OMat24 frames; the EnvTok training set |
| Inference speed (IMPLEMENTATION.md, MODEL_CARD.md) | `benchmarks/inference_a100.jsonl`, `inference_cpu16.jsonl` | `envtok-mace bench-speed --mode infer` (`bench_infer.pbs`) | the released weights |

Four files are records written by hand from the output of a run, not by a
command: `matpes/rerun_check.json`, `matcalc/rerun_check.json`,
`stability/speed_vs_authors.json` and `benchmarks/pilot_8gpu_scattered.json`.
The two literature tables, `diffusion/literature_aimd.csv` and
`literature_aimd_D.csv`, were compiled from the papers they cite.

## Inputs that are not in the repository

Training data are not redistributed, and neither are the authors' files or the
benchmark datasets. Compute nodes of the cluster have no internet access, so
everything is downloaded on a login node.

| Input | Where it comes from | Needed for |
|---|---|---|
| OMat24, training and validation splits (about 198 GB compressed, CC BY 4.0) | [OMat24](https://huggingface.co/datasets/facebook/OMAT24); `bash scripts/data/download_omat24.sh DIR both 4` | `extract.pbs`, `extract_subsets.pbs` |
| The authors' archive: `subsets.zip` (the six id lists), `models.zip` (their models), `benchmarks_matpes.zip`, `benchmarks_matcalc.zip`, `benchmarks_md-stability.zip`, `benchmarks_nebdft2k.zip` (their per-structure outputs) | [Zenodo 10.5281/zenodo.23137852](https://doi.org/10.5281/zenodo.23137852); `bash scripts/data/download_zenodo.sh DIR FILE...` | the training set, the comparison models, every pipeline check, `subsets`, `scaling` |
| MatPES PBE 2025.2 (2.36 GB) | [MatPES](https://huggingface.co/datasets/materialyze/matpes); `bash scripts/data/download_matpes.sh` | `matpes`, `accuracy`, `latent` |
| MatCalc-Bench data (four files) | `matcalc.benchmark.get_benchmark_data`; the call is in the header of `matcalc.pbs` | `matcalc` |
| MLIP Arena: `stability/random-mixture.db`, `wbm_subset.db` | the Hugging Face dataset `atomind/mlip-arena`; the calls are in the headers of `stability_8gpu.pbs` and `eos.pbs` | `stability`, `eos`, `nve` |
| LiTraj nebDFT2k | `envtok-mace nebdft2k --prefetch --cache DIR` | `nebdft2k` |
| Matbench Discovery: the phononDB-PBE structures and reference conductivities; the WBM initial and relaxed structure archives | [Matbench Discovery](https://github.com/janosh/matbench-discovery) | `kappa`, `wbm` |
| The five electrolyte structures | the Materials Project API: `envtok-mace diffusion --fetch FILE`, with `MP_API_KEY` set | `diffusion` |
| MACE-OMAT-0 medium and MACE-MPA-0, as mace-torch model files | the public releases of the [MACE foundation models](https://github.com/ACEsuit/mace-foundations) | the reference rows of every table |
| The released weights of this work, `mace-envtok-1.0.0.pt` | the [v1.0.0 release](https://github.com/E1582271-dotcom/MACE-Envtok/releases/tag/v1.0.0) | using the model without training it |

## The full pipeline, in order

The pipeline ran on NSCC ASPIRE 2A. The environment, the queues and the launcher
are described in [NSCC.md](NSCC.md), and the protocol of each benchmark in
[BENCHMARKS.md](BENCHMARKS.md) and [MATPES.md](MATPES.md). Each job script names
its `qsub` line and its variables in its header. The scripts write their tables
to a run directory on scratch; the small tables are then copied to `results/`.

1. **Environment and downloads** (login node).
   ```bash
   TORCH_CUDA=cu126 bash scripts/nscc/setup_env.sh
   . scripts/nscc/env.sh                      # loads .env: ENVTOK_DATA, ENVTOK_SCRATCH
   bash scripts/data/download_zenodo.sh local/zenodo subsets.zip models.zip
   bash scripts/data/download_zenodo.sh "$ENVTOK_SCRATCH/zenodo" benchmarks_matpes.zip \
       benchmarks_matcalc.zip benchmarks_md-stability.zip benchmarks_nebdft2k.zip
   bash scripts/data/download_omat24.sh "$ENVTOK_SCRATCH/raw/omat24" both 4
   bash scripts/data/download_matpes.sh
   ```
   The benchmark datasets of the table above are staged in the same way; each job
   script says how in its header.
2. **Training and validation sets.** `qsub scripts/nscc/extract.pbs` runs
   `extract` and `preprocess`. It fails unless all 795,721 EnvTok ids are found,
   the validation set has 657,756 frames, and the average neighbour count is
   40.5113, as in the authors' log.
3. **Validation split.** A fixed stratified 10 % of the validation set selects
   the epoch (65,775 frames), and the other 90 % is held out (591,981 frames):
   ```bash
   envtok-mace subset --src "$ENVTOK_DATA/omat24_val.h5" --dst "$ENVTOK_DATA/omat24_val_10pct.h5" --fraction 0.1
   envtok-mace subset --src "$ENVTOK_DATA/omat24_val.h5" --dst "$ENVTOK_DATA/omat24_val_90pct_heldout.h5" --fraction 0.1 --complement
   ```
4. **Pilot** (optional). `qsub scripts/nscc/pilot_8gpu.pbs` checks the two
   backends against each other on a GPU, measures the all-reduce bandwidth and
   the scaling from 1 to 8 GPUs, and tests that 8 GPUs equal one GPU with
   accumulation and that a run resumes on 4 GPUs. `bench_speed.pbs` compares the
   training step with mace-torch.
5. **Training.** `bash scripts/nscc/chain.sh N configs/train/envtok_8gpu.yaml`
   submits `train_8gpu.pbs` and N − 1 restarts, each resuming from `last.pt`. The
   run directory then holds `best.pt`, the checkpoints archived every 25 epochs,
   `epochs.csv`, `steps.csv` and `config.json`. `envtok-mace export-weights`
   writes `best.pt` as the portable weights file of the release.
6. **Learning curves.** `envtok-mace eval` scores every archived checkpoint on a
   fixed random sample of 65,775 frames of the training set, and of the held-out
   set; its `--n` option draws such a sample. `envtok-mace learning-curves`
   reduces `steps.csv` and those evaluations to `train_loss.csv` and
   `checkpoints.csv`.
7. **The paper's benchmarks.** `eval.pbs` (held-out OMat24), `matpes.pbs`,
   `matcalc_8gpu.pbs` or `matcalc.pbs`, `stability_8gpu.pbs`, `nebdft2k_8gpu.pbs`
   and `latent.pbs`. Each scores this work next to the authors' published
   outputs, and the MatPES and MatCalc jobs also rerun the authors' EnvTok model
   as a check of the pipeline.
8. **Further benchmarks.** `accuracy.pbs`, `envtok-mace diatomics`, `eos.pbs`,
   `nve.pbs`, `kappa_forces.pbs` and then `kappa_conductivity.pbs`,
   `wbm_8gpu.pbs`, `diffusion_8gpu.pbs` and `bench_infer.pbs`. For Li transport:
   ```bash
   envtok-mace diffusion --fetch structures.extxyz                      # needs MP_API_KEY
   envtok-mace diffusion --structures structures.extxyz \
       --aimd-cells results/diffusion/literature_aimd_D.csv --write aimd_cells.extxyz
   qsub -P "$NSCC_PROJECT" -v MODELS="...",LABELS="...",STRUCTURES=structures.extxyz scripts/nscc/diffusion_8gpu.pbs
   ```
   `--aimd-cells` writes a cell for each temperature with at least three AIMD
   runs (`--min-runs`, default 3). The same job with
   `STRUCTURES=aimd_cells.extxyz` and `EXTRA_ARGS="--production-ps 200"` runs the
   AIMD cells, each at its own temperature. A replica is the same job with
   `EXTRA_ARGS="--seed 1"` and labels ending in `_s1`; two replicas with the same
   seed are refused by `transport`. The stored tables hold seeds 1 and 2 for
   this work and the authors' EnvTok model in the Materials Project cells, and
   for all eight models at 498 and 548 K in the AIMD cells
   (`--temperatures 498 548`).

   **Rescoring.** The error of a diffusivity after He et al. needs the maximum of
   the mean squared displacement over the whole curve, which records written
   before this version lack. Once every trajectory (`.npz`) lies next to its
   record in the run directory:
   ```bash
   envtok-mace diffusion --rescore --out RUN_DIR      # must print "0 without a trajectory" and "0 refused"
   envtok-mace diffusion --summary --labels ours authors_envtok mace_omat0 direct rdm1 rdm2 rdm3 rdm4 \
       --out RUN_DIR --tables results/diffusion       # add the replica labels
   envtok-mace transport
   envtok-mace transport-tables --write
   envtok-mace figures --only li_transport
   ```
   `--rescore` leaves a record untouched and ends with an error when its
   trajectory does not give back its scores. As long as one usable run lacks the
   maximum, every error of the table stays on the value at the end of the fit
   window (`total_msd_from` in `transport_runs.csv`). The stored tables were
   made this way from all 364 runs, and rest on the maximum. To measure what the maximum
   changes on a part of the runs only, without changing the tables:
   `envtok-mace transport --rescored RUN_DIR`, which writes that measurement to
   `transport_checks.json`.
9. **The six subsets.** `qsub scripts/nscc/extract_subsets.pbs` pulls the DIRECT
   and random subsets out of OMat24 in one scan. Then:
   ```bash
   envtok-mace subsets --frames "$ENVTOK_DATA/envtok_train_frames.h5" \
       --frames "$ENVTOK_SCRATCH/subsets/baseline_frames.h5"
   ```
   Without `--frames` the command writes only the tables that need the id lists,
   and `census.csv` and `sources.csv` then lack their atom columns. Give it
   another `--out` in that case.
10. **Analyses from `results/`.**
    ```bash
    envtok-mace scaling --archive <authors' archive>/benchmarks_matcalc/benchmarks/matcalc
    envtok-mace theory-level
    envtok-mace id-ood
    envtok-mace transport
    envtok-mace transport-tables --write
    envtok-mace paired
    envtok-mace figures
    ```
