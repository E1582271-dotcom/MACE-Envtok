# Trainings on the other subsets: what is run and how it will be read

Written on 30 November 2026, before any of these trainings was submitted. It fixes
the runs, the metrics and the reading of each outcome, so that none of them is
chosen after the numbers are known. Results will be added to
[RESULTS.md](RESULTS.md); this page will not be edited afterwards except to record
deviations, each with its date and reason.

## Why

Until now this repository trained one model, on the EnvTok subset. The DIRECT and
random models it compares with are the authors'. Two questions were left open
([README](../README.md#what-this-does-not-show)):

- This work's EnvTok model is 2.73 meV/Å better on held-out forces than the
  authors' model of the same subset (109.37 against 112.10), 58 % of the gain of
  EnvTok over the authors' random subsets (112.10 against 116.79 ± 0.72). It is
  better on 14 of 16 summary metrics. If that shift comes from the training
  protocol, it applies to every subset and leaves the gain as it is. If it does
  not, the gain depends on who trains.
- The noise scale is the spread of the authors' four random models, which mixes
  the draw of the subset with the randomness of training.

## The runs

| Run | Training set | Changed against `configs/train/envtok_8gpu.yaml` |
|---|---|---|
| `rdm1_8gpu` … `rdm4_8gpu` | the authors' four random subsets | training file, output directory, run name |
| `direct_8gpu` | the authors' DIRECT subset | training file, output directory, run name |
| `envtok_seed2_8gpu` | the EnvTok subset | `seed: 2`, output directory, run name |

- **Protocol.** Everything else is the EnvTok run: model, loss, optimiser, global
  batch of 1,024 structures, the 10 % validation subset, patience 40, at most
  1,000 epochs, float32, seed 1. The model evaluated is the best epoch on that
  validation subset.
- **Number of GPUs.** A run uses 8 or 4 GPUs, as the queues allow. With the global
  batch fixed, the updates are the same ([IMPLEMENTATION.md](IMPLEMENTATION.md#training)).
  If a batch does not fit in memory, 64 structures per GPU with twice the gradient
  accumulation are used, which again leaves the updates unchanged.
- **Seed.** The seed sets the initial weights and the order of the batches. The five
  subset runs share seed 1 with the EnvTok run.
- **The DIRECT subset** is the one the authors built (single stage, structures taken
  by distance from the cluster centre, [SUBSETS.md](SUBSETS.md#the-direct-subset)).
  Training on it here tests whether their DIRECT result reproduces. It says nothing
  about DIRECT in another configuration.
- **No selection of runs.** No training is repeated because of its result. A run
  that stops for a technical reason resumes from its last checkpoint. If the compute
  budget ends first, the fourth random subset is the one left out, and the levels
  below change as stated.

## The benchmarks

Each new model is scored as the existing ones were: held-out OMat24 (591,981
frames), MatPES, MatCalc-Bench, MD stability, nebDFT2k, and Li diffusion in
β-Li<sub>3</sub>PS<sub>4</sub> in the cells of the AIMD runs (three velocity seeds
at 498 and 548 K, one at 598 and 648 K). The sixteen summary metrics are those of
[results/paired/noise_floor.csv](../results/paired/noise_floor.csv) with
`summary = True`. The primary metric is the force MAE on held-out OMat24.

## How the outcomes will be read

Levels are those already used ([RESULTS.md](RESULTS.md#how-to-read-the-comparisons)):
Student's t with three degrees of freedom, so one model differs from the mean of
four random models beyond 3.56 standard deviations (SD) of the four, and two single
models beyond 4.50 SD. With three random models they are 4.97 and 6.09 SD. The SD is
now that of this work's own random models. No correction is made for the number of
metrics.

1. **Does the gain of EnvTok over random hold under a second protocol?** This
   work's EnvTok model against this work's random models, per metric. It is
   replicated where EnvTok is better beyond the level. For the first random model
   alone, before the others finish, three readings of its held-out force MAE:
   about 114.6 meV/Å (the authors' 117.35 less the 2.73 of EnvTok) means the shift
   is common to both subsets and the gain is about what the authors found; about
   117.3 means the shift belongs to the EnvTok training and the gain here is about
   8; below 112 means the random subset gains more from this protocol and the gain
   shrinks. No significance is claimed from one model.
2. **Is the shift between the two protocols common to the subsets?** Each random
   subset now has two models, the authors' and this work's. Their four differences
   give a mean and an SD per metric. The EnvTok shift is called common where it lies
   within 3.56 SD of that mean, and specific to EnvTok beyond it. The same is stated
   for DIRECT.
3. **Does the DIRECT result reproduce?** With the authors' models DIRECT is behind
   the random subsets in held-out energy (11.6 SD) and ahead on the MatPES non-bulk
   median (5.7 SD). Each is reproduced where this work's DIRECT model differs from
   this work's random models in the same direction beyond the level.
4. **How large is the noise?** The SD of this work's four random models is reported
   next to the authors' for every metric. With three degrees of freedom on each side
   the two cannot be told apart unless they differ by a factor of about four, so the
   ratio is reported without a test.
5. **What does a second seed move?** The two EnvTok trainings of this work differ
   in seed only. Their difference is given per metric in SD of this work's random
   models. If one of the two is the better on 13 or more of the 16 metrics, the two
   trainings differ as a whole and not metric by metric; the metrics are correlated,
   so that count is a description and not a test.
6. **MD stability.** Divergences in 80 runs for each model. The paper's finding is
   reproduced if every random model of this work diverges more often than this
   work's EnvTok and DIRECT models.
7. **β-Li<sub>3</sub>PS<sub>4</sub> at 498 K.** With the existing models the 1 %
   models form two groups, at 1.80 to 2.15 and at 6.95 to 8.58 times the AIMD
   diffusivity. A model is called slow below 3.9 times (the geometric mean of 2.15
   and 6.95) and fast above. The authors' random models 1 and 4 are slow and 2 and 3
   fast. If this work's four random models fall in the same groups, the subset
   decides the group (the chance of four matches is 1 in 16 if it does not). If two
   or fewer match, the training decides. For the second EnvTok seed: slow, like the
   first, means the group follows the protocol or the subset; fast means it changes
   between two trainings that differ in seed only. Every single velocity seed is
   reported, and a model whose seeds straddle 3.9 is called neither.

## What this will not show

Each subset is still trained once per protocol, except EnvTok here. The two
protocols differ in code, early-stopping set and seed together, and these runs do
not separate those three. Nothing is relabelled.
