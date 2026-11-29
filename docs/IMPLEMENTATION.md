# Implementation and training

The model, the data pipeline and the trainer are written without importing
mace-torch. The code follows mace-torch's conventions (the path ordering of the
coupling tensors, the cuEquivariance O(3) adapter, the parameter layout) so that
its weights load. With the authors' released weights the two implementations
agree to 1e-13 in float64: [PARITY.md](PARITY.md).

- To use the released weights from your own code: [USAGE.md](USAGE.md).
- Intended use, limits, accuracy and speed of the weights:
  [MODEL_CARD.md](MODEL_CARD.md).
- The cluster setup and the job scripts: [NSCC.md](NSCC.md).

## Contents

- [Training](#training)
- [Trained model](#trained-model)
  - [Using the model in mace-torch and LAMMPS](#using-the-model-in-mace-torch-and-lammps)
  - [Inference speed](#inference-speed)
- [What is implemented](#what-is-implemented)

## Training

The model is a MACE-OMAT-0 medium architecture trained from random
initialisation with the paper's settings:

- loss: Huber loss on energy, forces and stress with weights 1 / 10 / 10;
- optimiser: AMSGrad, lr 1e-3, EMA 0.999;
- global batch: 1,024 structures;
- early stopping: patience 40.

The run took 21.7 h on 8 A100 GPUs, which is 173 GPU-hours, and stopped early at
epoch 696. These are the sum of `epoch_seconds` in
[results/runs/envtok_8gpu/epochs.csv](../results/runs/envtok_8gpu/epochs.csv). The
best epoch on the validation set is 656. The full configuration is in
[config.json](../results/runs/envtok_8gpu/config.json).

The cluster's whole 4-GPU nodes were rarely free. So the job asks for eight
single-GPU allocations anywhere on the machine and starts one process per GPU
with PBS's task manager. NCCL runs over TCP on the Slingshot interfaces
([NSCC.md](NSCC.md)).

- **Node layout.** The main run asked for eight one-GPU chunks placed freely
  (`scripts/nscc/train_8gpu.pbs`), and its node layout was not recorded. "7 nodes"
  is recorded for the pilot scaling run, which made the same request
  ([results/benchmarks/pilot_8gpu_scattered.json](../results/benchmarks/pilot_8gpu_scattered.json)).
- **Same updates on any number of GPUs.** Losses are normalised across all ranks,
  so 8 GPUs give the same updates as one GPU with 8-step gradient accumulation.
  After 20 steps at a global batch of 1,024, the parameters of the two runs differ
  by 1.5e-8 relative (same file).
- **Resume on another number of GPUs.** A run of 10 steps on 8 GPUs, resumed for
  10 more on 4 GPUs, gives the same validation loss as 20 steps on 8 GPUs, and
  parameters within 1.7e-8 relative (same file).

<p align="center">
  <img src="../results/figures/training.svg" width="100%" alt="Validation loss, force, energy and stress MAE, and learning rate against epoch">
</p>

*Learning curves. The validation set is the 10 % OMat24 validation subset used
for early stopping; it is scored every epoch. The training loss is the mean of
the logged optimiser steps, smoothed over 9 epochs. Training- and test-set
errors come from the checkpoints archived every 25 epochs, each scored on
65,775 frames: a fixed random sample of the training set, and of the 90 %
held-out set
([epochs.csv](../results/runs/envtok_8gpu/epochs.csv),
[train_loss.csv](../results/runs/envtok_8gpu/train_loss.csv),
[checkpoints.csv](../results/runs/envtok_8gpu/checkpoints.csv)).*

*Validation and test agree throughout: at the last archived checkpoint, epoch 674,
the force MAE is 110.8 meV Å⁻¹ on the validation set and 108.9 on the held-out
test sample. So selecting the epoch on validation did not overfit to it. The
training set is not drawn like the other two. The EnvTok selection holds
smaller cells (8.3 atoms against 18.3) with larger forces (11 % of atoms above
5 eV Å⁻¹, against 7.5 % in a random subset of OMat24,
[results/subsets/forces.csv](../results/subsets/forces.csv)). Its per-atom energy
and stress errors are therefore higher than validation even though the model was
fitted to it. Only its force error and loss are lower, and the gap in the loss
widens after the learning rate starts to drop. Our model passes the authors'
EnvTok model on the validation frames at epoch 346 (forces) and 496 (energies).*

<p align="center">
  <img src="../results/figures/scaling.svg" width="49%" alt="Training throughput against number of GPUs, with linear scaling for reference">
</p>

*Throughput from 1 to 8 GPUs, each a separate allocation (7 nodes at 8 GPUs);
the efficiency relative to linear scaling is printed at each point. This is the
pilot run: 1,420 structures/s on one GPU and 8,300 on eight, 73 % of linear
scaling.*

On one A100 with the same cuEquivariance kernels, a training step of this
implementation reaches 94 % of the throughput of mace-torch: 1,389 against
1,470 structures/s at 128 structures per step. With the e3nn backend on both
sides it is 213 against 311 structures/s
([results/benchmarks/speed_a100_val_r300s.jsonl](../results/benchmarks/speed_a100_val_r300s.jsonl)).

## Trained model

The weights are attached to the
[v1.0.0 release](https://github.com/E1582271-dotcom/MACE-Envtok/releases/tag/v1.0.0)
as `mace-envtok-1.0.0.pt` (35 MB). They are the best epoch (656) of the run
above, the weights every reported number was computed with. The file uses the
e3nn backend, which needs only the base dependencies and runs on CPU:

```python
import envtok_mace

atoms.calc = envtok_mace.load_calculator("mace-envtok-1.0.0.pt")  # any ASE Atoms; CPU, float64
# on a GPU with the cueq extra installed: device="cuda", backend="cueq" for the fused kernels
```

`envtok_mace.load_model` returns the model itself. Both loaders, MatCalc, the
elements and the choice of precision are covered in [USAGE.md](USAGE.md).

It covers the 68 elements left in OMat24 after removing the lanthanides and
actinides (Z = 1–56, 72–83). Its energies are on the OMat24 PBE(+U) footing,
like those of MACE-OMAT-0. The weights have not changed since v1.0.0. The
[model card](MODEL_CARD.md) gives the intended use, limits, accuracy and
speed.

### Using the model in mace-torch and LAMMPS

`envtok-mace export-mace` writes the weights as a mace-torch model file, which
works with `MACECalculator`, and with mace-torch's LAMMPS export, without this
package:

```bash
envtok-mace export-mace --src mace-envtok-1.0.0.pt --dst mace-envtok.model
python -m mace.cli.create_lammps_model mace-envtok.model   # TorchScript for LAMMPS
```

On 40 OMat24 frames, the file and this package agree to 5e-5 eV/Å in float32 and
7e-7 eV/Å in float64. The float64 difference comes from the ZBL exponents, which a
float32-trained model holds rounded to float32; with them exact, the difference is
1e-13 eV/Å. The compiled TorchScript model gives the same differences, but it has
not been run inside LAMMPS itself
([tests/test_export_mace.py](../tests/test_export_mace.py)).

### Inference speed

<p align="center">
  <img src="../results/figures/inference_speed.svg" width="80%" alt="Time and peak memory of one calculator call against the number of atoms, on an A100 with two backends and on 16 CPU cores">
</p>

*One ASE calculator call with energy, forces, stress and the neighbour list, on fcc
copper. Copper has 78 edges per atom, about twice as many as a typical OMat24 frame,
so these times are on the slow side. With cuEquivariance, an A100 takes 0.095 s
for 1,372 atoms and handles 23,328 atoms in float32. Without it, the largest
float32 system that ran has 4,000 atoms, and the next size tried, 8,788, ran out of
memory
([inference_a100.jsonl](../results/benchmarks/inference_a100.jsonl),
[inference_cpu16.jsonl](../results/benchmarks/inference_cpu16.jsonl)).*

## What is implemented

| Part | Where | Checked by |
|---|---|---|
| Radial basis, Agnesi transform, cutoff, ZBL repulsion | `model/radial.py` | parity with mace-torch |
| Generalised Clebsch–Gordan coupling tensors | `model/cg.py` | equal to mace-torch's (difference 0) |
| Symmetric contraction, density-normalised interactions | `model/blocks.py` | parity, symmetry tests |
| Model, forces and stress by autograd | `model/mace.py` | finite differences, rotations |
| cuEquivariance backend (fused kernels) | `model/backends.py` | equal to the e3nn backend |
| OMat24 extraction, neighbour lists, batching | `data/` | comparison with ASE and mace-torch |
| Loss, optimiser groups, EMA | `train/loss.py`, `train/optim.py` | equal to mace-torch's loss and groups |
| DDP, load-balanced batches, gradient accumulation, exact resume | `train/` | multi-process equivalence and resume tests |
| ASE calculator; MatPES, MatCalc, MD-stability and NEB runners | `eval/`, `bench/` | rerun of the authors' models |
| Diatomic, EOS, NVE, phonon and κ, WBM and Li-diffusion runners | `bench/` | MACE-MPA-0's published κ_SRME and WBM RMSD |
| Per-structure predictions and their reduction to tables | `eval/predictions.py`, `analysis/accuracy.py` | totals equal to the reported metrics |
| Export to a mace-torch model file | `model/mace_compat.py` | float64 parity with this package |
| Loaders for use from other programs | `api.py` | `tests/test_api.py` |
| Paired statistics and the noise floor | `analysis/paired.py` | `tests/test_paired.py` |
| Census of the six subsets and the relabelling proxy | `analysis/subsets.py` | `tests/test_subsets.py` |
| Li transport with errors, weighted fits, AIMD comparisons, and the tables of RESULTS.md | `analysis/transport.py`, `analysis/transport_tables.py` | `tests/test_transport.py`, `tests/test_transport_tables.py` |
| Data scaling; per-element errors across levels of theory | `analysis/scaling.py`, `analysis/theory_level.py` | `tests/test_scaling_theory.py` |
| Figures and their layout check | `plots/` | every figure is checked before it is saved |

All paths are under `src/envtok_mace/`. Spherical harmonics, Wigner 3j symbols
and the basic equivariant layers come from [e3nn](https://github.com/e3nn/e3nn).
The fused GPU kernels come from
[cuEquivariance](https://github.com/NVIDIA/cuEquivariance).

mace-torch is the reference in the parity tests and the baseline of the speed
comparison. Three things in the package need it installed: reading a mace-torch
`.model` file such as the authors' released models, writing one with
`export-mace`, and `bench-speed`. The model, the data pipeline and the trainer do
not import it.
