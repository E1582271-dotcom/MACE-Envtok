# Running on NSCC ASPIRE 2A

Account-specific values (PBS project, paths) live in `.env`, which is git-ignored.
Compute nodes have no internet access, so every download happens on a login node.

## 0. Get the code onto the cluster

Either clone the GitHub repository, or copy it from your laptop:

```bash
rsync -av --exclude local --exclude .venv --exclude .git <repo>/ <nscc-host>:~/MACE-Envtok/
```

Then on the login node:

```bash
cd ~/MACE-Envtok
cp .env.example .env    # fill in NSCC_PROJECT, ENVTOK_DATA (under $HOME), ENVTOK_SCRATCH (under scratch)
```

`ENVTOK_DATA` holds the processed HDF5 files (~15 GB) and must be outside scratch,
which is purged after 30 days without access.

## 1. Python environment (login node)

```bash
TORCH_CUDA=cu126 bash scripts/nscc/setup_env.sh
```

`cu126` is the default and `cu128` the alternative. The cuEquivariance kernels need
CUDA 12.5 or newer, so check the driver version the probe in step 2 reports and pick
the newest build it supports.

## 2. Probe the cluster (15 min, 1 GPU)

```bash
. scripts/nscc/env.sh                      # loads .env into the shell
qstat -Q                                   # queue names and limits
qsub -P "$NSCC_PROJECT" scripts/nscc/probe_gpu.pbs
```

The job log reports the GPU driver version, which MPI launcher `mpiexec` is and
which rank variables it sets, the network interfaces (expect `hsn0`), and
whether an OFI plugin for NCCL is installed.

The multi-GPU jobs do not start their processes with `mpiexec`. Processes started
by Cray PALS `mpiexec` run outside the job's cgroup and see every GPU of a node.
So `run_ranks` (`scripts/nscc/ranks_env.sh`) starts `scripts/nscc/launch_ranks.sh`
once per node with `pbsdsh`, PBS's task manager, and that script starts one
process per GPU the job owns on the node, with `RANK`, `LOCAL_RANK` and
`WORLD_SIZE` set. NCCL uses TCP sockets over the `hsn*` interfaces
(`NCCL_IB_DISABLE=1`), because the RoCE NICs do not connect across nodes.

## 3. Download data (login node, resumable)

```bash
. scripts/nscc/env.sh
bash scripts/data/download_zenodo.sh local/zenodo subsets.zip models.zip
nohup bash scripts/data/download_omat24.sh "$ENVTOK_SCRATCH/raw/omat24" both 4 > omat24_download.log 2>&1 &
```

OMat24 is ~198 GB compressed (train 196 GB, val 2 GB). Each archive is unpacked
into its own folder and deleted once unpacked; rerun the command to resume.

## 4. Build the training and validation sets (CPU job)

```bash
qsub -P "$NSCC_PROJECT" scripts/nscc/extract.pbs
```

The job fails loudly unless:

- all 795,721 EnvTok IDs are found;
- the validation set has exactly 657,756 frames after removing rare earths;
- the training set's average neighbour count is 40.5113, as in the authors' log.

The raw OMat24 download can be deleted after this job succeeds, unless the
DIRECT and random subsets are also wanted: `scripts/nscc/extract_subsets.pbs`
pulls them out of the same download for the subset census
([SUBSETS.md](SUBSETS.md)).

## 5. Split the validation set (login node or CPU job)

A fixed stratified 10 % of the validation set selects the epoch during training
(65,775 frames). The other 90 % is held out and scored only at the end (591,981
frames).

```bash
. scripts/nscc/env.sh
envtok-mace subset --src "$ENVTOK_DATA/omat24_val.h5" --dst "$ENVTOK_DATA/omat24_val_10pct.h5" --fraction 0.1
envtok-mace subset --src "$ENVTOK_DATA/omat24_val.h5" --dst "$ENVTOK_DATA/omat24_val_90pct_heldout.h5" --fraction 0.1 --complement
```

## 6. Pilot on 8 GPUs (optional, 2 h)

```bash
qsub -P "$NSCC_PROJECT" scripts/nscc/pilot_8gpu.pbs
```

The pilot checks the cuEquivariance backend against e3nn on a GPU, measures the
all-reduce bandwidth between ranks and the throughput on 1, 2, 4 and 8 GPUs, and
tests that 8 GPUs give the same parameters as one GPU with 8-step accumulation and
that a run started on 8 GPUs resumes on 4. Its numbers are in
`results/benchmarks/pilot_8gpu_scattered.json`.

## 7. Train

```bash
bash scripts/nscc/chain.sh 1 configs/train/envtok_8gpu.yaml -l walltime=48:00:00   # one long job
bash scripts/nscc/chain.sh 6 configs/train/envtok_8gpu.yaml                        # or a chain of short ones
```

`chain.sh N CONFIG [qsub arguments]` submits `train_8gpu.pbs` and then N − 1
dependent restarts. Each job asks for eight one-GPU chunks placed freely. The
script's own walltime, 2:00:01, routes a job to `g4`. The job of the main run had
a walltime of 48 h (`walltime_seconds` in
`results/runs/envtok_8gpu/config.json`), which routes it to `glong`, and took
21.7 h ([IMPLEMENTATION.md](IMPLEMENTATION.md)).

The trainer saves `last.pt` shortly before the walltime, and the next job of a
chain resumes from it; a finished run exits at once. With `global_batch` in the
config, a job on fewer GPUs makes up the batch by gradient accumulation, so the
run stays the same.

The run directory, `$ENVTOK_SCRATCH/runs/envtok_8gpu`, holds `best.pt`, `last.pt`,
a checkpoint archived every 25 epochs, `epochs.csv`, `steps.csv` and
`config.json`. `scripts/nscc/status.sh` shows the state of the run. Scratch is
purged, so copy `best.pt` and the tables to a persistent directory.

## 8. Evaluate

Every benchmark has a job script in `scripts/nscc/`, whose header gives its
`qsub` line, its variables and the data to stage on the login node first.

| Step | Job script |
|---|---|
| Held-out OMat24 | `eval.pbs` |
| MatPES | `matpes.pbs` |
| MatCalc-Bench | `matcalc_8gpu.pbs`, or `matcalc.pbs` on one GPU |
| MD stability | `stability_8gpu.pbs` |
| nebDFT2k | `nebdft2k_8gpu.pbs` |
| Latent-space distance | `latent.pbs` |
| Per-structure predictions and accuracy tables | `accuracy.pbs` |
| Equation of state, NVE drift | `eos.pbs`, `nve.pbs` |
| Phonons and thermal conductivity | `kappa_forces.pbs`, then `kappa_conductivity.pbs` |
| WBM relaxations | `wbm_8gpu.pbs` |
| Li diffusion | `diffusion_8gpu.pbs` |
| Training and inference speed | `bench_speed.pbs`, `bench_infer.pbs` |
| The DIRECT and random subsets, for the census | `extract_subsets.pbs` |

The order of the steps, the commands that turn the outputs into the tables of
`results/`, and the inputs each one needs are in [REPRODUCE.md](REPRODUCE.md).
The protocols are in [BENCHMARKS.md](BENCHMARKS.md) and [MATPES.md](MATPES.md).

## Queues (ASPIRE 2A, checked 2026-10-22)

Jobs go to the routing queue `normal`, which picks the execution queue from the
requested GPUs and walltime:

| Queue | GPUs | Walltime | Notes |
|---|---|---|---|
| `gdev` | 1-4 | ≤ 2 h | at most 16 GPUs running in the whole queue, so waits can be long |
| `g1` | 1 | 2:00:01-24 h | one running job per user |
| `g2` | 2-3 | 2:00:01-24 h | one running job per user |
| `g3` | 4 | 2:00:01-24 h | one running job per user |
| `g4` | ≥ 5 | 2:00:01-24 h | the 8-GPU pilot; one running job per user |
| `glong` | 1-64 | 24:00:01-120 h | the main training run; one running job per user |

A short single-GPU job usually starts sooner with `-l walltime=02:00:01` (g1)
than in `gdev`.

Hardware and software seen by the probe job: A100-SXM4-40GB, driver 570.124.06
(CUDA 12.8), Cray PALS `mpiexec` (sets `PMI_RANK`, `PMI_SIZE`,
`PALS_LOCAL_RANKID`), Slingshot interfaces `hsn0`/`hsn1`, no NCCL OFI plugin
(NCCL uses sockets over `hsn*`).
