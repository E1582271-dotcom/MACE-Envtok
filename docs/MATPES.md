# MatPES benchmark

The paper's out-of-distribution force test: MatPES PBE 2025.2, a separate DFT
dataset sampled from 300 K MD (DIRECT sampling), never seen in training.

## Test set

| Step | Command | Check |
|---|---|---|
| Download the release (2.36 GB JSONL) | `bash scripts/data/download_matpes.sh` | SHA-256 from Hugging Face |
| Take the authors' sids | `envtok-mace matpes --dump-sids <authors>/EnvTok/per_structure.npz --out sids.txt` | |
| Convert | `envtok-mace matpes-build --src MatPES-PBE-2025.2.jsonl --sids sids.txt --expect --dst f.h5` | 323,096 structures, 3,011,678 atoms |
| Neighbour lists | `envtok-mace preprocess --src f.h5 --dst matpes_test.h5` | r_max 6 Å |

The release has 433,189 structures. Dropping every structure that contains an
element outside the model's table ({1..56} ∪ {72..83}) gives the paper's 323,096.
The authors' published sid list is used as well, so the set and its order are
exactly theirs. Atom order is checked against their per-atom file, atom by atom,
by `--compare`.

## Units and conventions

Energies are in eV and forces in eV/Å. The release does not document its
stress, so it was measured. The authors' EnvTok model was scored against all
four readings of the 6-vector, on 121 structures from the release:

| Reading of the 6-vector | Stress MAE (meV/Å³) |
|---|---|
| **kbar, sign flipped, Voigt order xx yy zz yz xz xy** | **6.4** |
| kbar, sign flipped, VASP order XX YY ZZ XY YZ ZX | 20.0 |
| kbar, sign kept, VASP order | 44.3 |
| kbar, sign kept, Voigt order | 51.9 |

The first reading is the one used. On the full bulk domain the authors report a
pooled stress MAE of 7.4 meV/Å³ for the same model, which agrees with it.
`envtok-mace matpes --calibrate-stress` repeats the measurement.

## Quantities and estimators

Per structure, as in the authors' `per_structure.npz`:

- `f_mae_comp`: mean of |ΔF| over the 3N components. This is MACE's MAE_F.
- `f_rmse_comp`: RMSE over the same components.
- `f_max_norm`: the largest per-atom ‖ΔF_i‖.
- `abs_d_energy_per_atom`: |ΔE| / N.
- `s_mae_voigt6`: mean of |Δσ| over the six Voigt components.
- `s_err_norm`: Frobenius norm of the 3×3 stress error.

Force quantities are pooled with N as the weight, so the pooled mean over a
domain is the mean over its atoms.

On a domain, every model is summarised by the estimators below. They are the
authors' definitions, reimplemented:

| Estimator | Definition |
|---|---|
| median, q75, q90 | weighted quantiles |
| winsor_mean | weighted mean after clipping at one cap for every model: the 0.99 quantile of all models' values pooled |
| trimmed_mean* | weighted mean after dropping the worst 5 % of the weight; not comparable across models |
| geometric_mean | weighted, floor 1e-9 |
| pooled_mean_MAE | weighted mean |

Robust estimators are needed because the non-bulk domain contains structures
where a subset model's force error runs to thousands of meV/Å. The authors'
EnvTok model has a non-bulk pooled force MAE of 3,904 meV/Å, against a median
of 252 meV/Å. A plain mean there is a statement about a handful of
structures.

## Domains

The labels come from the geometric descriptors in the authors' published
per-structure file. They depend only on the reference geometry, never on a
model's errors.

The stored `domain` column is not what the paper's tables use. It comes from the
detector run at evaluation time, which counts a structure as non-bulk if its
dimensionality is below 3 or it has more than one fragment. That gives
239,201 / 83,884 / 11. The published tables were built after a relabelling by
dimensionality alone; overcompressed cells keep their stored label. That moves
3,118 structures to bulk and gives 242,319 / 80,766 / 11. `paper_domains`
applies the same rule (`--domain-rule paper`, the default).

Applied to the authors' own EnvTok file, this reproduces their published table
to every digit:

- bulk: 242,319 structures and 2,234,968 atoms;
- bulk pooled force MAE: 148.5957 meV/Å;
- bulk median per-structure force MAE: 112.61548 meV/Å.

## Level of theory

MatPES and OMat24 are not computed at the same level of theory, although the
paper describes MatPES as "computed at the same PBE/PBE+U level as OMat24".

| | MatPES PBE | OMat24 |
|---|---|---|
| Hubbard U | none | on the oxides and fluorides of Co, Cr, Fe, Mn, Mo, Ni, V and W |
| Pseudopotentials | PBE_64 | PBE_54 |
| Plane-wave cutoff | 680 eV | 520 eV |
| Input set | pymatgen's `MatPESStaticSet` | the Materials Project settings |

Energies of an OMat24-trained model on MatPES therefore carry an offset between
the two levels of theory, which has nothing to do with the model. Forces are what
the paper and this repository compare.

`envtok-mace theory-level` sets the errors on MatPES bulk against those on
held-out OMat24, where the level of theory is that of the training data, for the
three models with stored predictions
(`results/accuracy/matpes/element_offsets.csv`, `element_offsets_summary.json`).
In the summary every number on MatPES bulk has the same number on held-out OMat24
next to it. The per-element numbers cover the 63 elements with at least 1,000
atoms on MatPES bulk.

| Model | Median energy MAE on MatPES bulk (meV/atom): metals with U | O and F | Other elements | Median force ratio, MatPES over OMat24: metals with U, O and F | Other elements | Mann–Whitney p |
|---|---|---|---|---|---|---|
| Ours | 209 | 315 | 69 | 1.06 | 0.87 | 0.0012 |
| Authors, EnvTok | 210 | 316 | 71 | 1.04 | 0.86 | 0.0021 |
| MACE-OMAT-0 | 199 | 302 | 59 | 1.23 | 0.81 | 2.6e-5 |

- **Energies.** The evidence for an offset is the magnitude. Over all structures
  the energy MAE is 128.5, 130.3 and 118.0 meV/atom on MatPES bulk for the three
  models, against 24.6, 25.5 and 17.5 on held-out OMat24. The excess, 103.9, 104.8
  and 100.6 meV/atom, is not reduced by training on all of OMat24. The per-element
  energy MAE is higher on MatPES bulk for all 63 elements in all three models.
- **Not the correlation.** The per-element energy MAE of any two of the three
  models correlates above 0.998 on MatPES bulk. Between the same models it is
  0.951 to 0.996 on held-out OMat24, where there is no offset, so the correlation
  is not by itself evidence of a common offset.
- **Forces.** Over all atoms the force MAE is 1.31, 1.33 and 1.50 times higher on
  MatPES bulk, but for most elements it is lower there (median per-element ratio
  0.89, 0.88 and 0.84). With the elements of held-out OMat24 in the proportions of
  MatPES bulk, the force MAE of the two EnvTok models is the same on both sets
  (143.8 against 143.3 meV/Å, 148.0 against 148.6), and that of MACE-OMAT-0 is
  19 % higher on MatPES bulk (126.4 against 106.1). The per-element ratio is
  higher for the metals with U, O and F than for the other elements, in all three
  models. This is suggestive, not conclusive.
- **What it does not show.** The comparison uses absolute errors, so it does not
  show a signed, constant shift, and it cannot assign the excess to the Hubbard U
  among the settings that differ. [RESULTS.md](RESULTS.md#level-of-theory) has
  the full tables.
- **Caveats, as recorded in the summary file.**
  - The energy error of an element is taken over every structure that contains
    it, so these tables cannot separate the oxides and fluorides, where U
    applies, from other compounds of the same metals.
  - U is not the only setting that differs: the two datasets use different
    pseudopotential releases (for Ba and Xe different potentials), cutoffs,
    k-point densities and smearing.
  - The two test sets hold different structures, so a ratio of errors mixes the
    level of theory with how hard the structures are. Weighting the force MAE of
    held-out OMat24 by the atoms of MatPES bulk takes the proportions of the
    elements out of that, and nothing else.
  - A high correlation of the per-element energy MAE between models is not by
    itself evidence of an offset: models also agree on which elements are hard on
    held-out OMat24, where there is none.

## Validation before scoring our model

1. Score the authors' EnvTok model with this pipeline. Then check it atom by
   atom against their per-atom file:
   `envtok-mace matpes --compare <ours>/authors_envtok_rerun <authors>/EnvTok`.
2. Reproduce their bulk numbers for that model:
   - pooled force MAE 148.60 meV/Å (component convention);
   - median per-structure force MAE 112.6 meV/Å.

The reference numbers for the other models are in the paper tables. Bulk pooled
force MAE: MACE-OMAT-0 126.40 meV/Å, DIRECT 151.20 meV/Å, random seeds
149.72–151.68 meV/Å.

The whole run is `scripts/nscc/matpes.pbs`.

## Outcome

The run took 10 minutes on one A100: about 20 s to convert and build the graphs,
and about 4 minutes to score each model.

The rerun of the authors' EnvTok model (`results/matpes/rerun_check.json`)
matches their published file:

- same 3,011,678 atoms in the same order, and identical reference forces;
- a median relative difference of the per-atom force-error norm of 6.9e-6;
- 472 of the 3,011,678 atoms differ by more than 1e-3 eV/Å, and 134 of them by
  more than 1e-2 eV/Å. All 134 are in non-bulk structures where the model's own
  error is about 5,700 eV/Å; float32 rounding does not survive there;
- table values equal to the published ones at the printed precision.

The tables for all models are in `results/matpes/tables/`, one CSV per quantity
and domain. The `winsor_mean` cap is pooled over all models in a table, so adding
models moves it slightly; the published numbers use the paper's seven models.
