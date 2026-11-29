# Using the model from your own code

The released weights load into an ASE calculator, so MatCalc, phonopy and any other
ASE-based tool can drive the model. Every snippet below was run on a CPU with
`mace-envtok-1.0.0.pt` from the
[v1.0.0 release](https://github.com/E1582271-dotcom/MACE-Envtok/releases/tag/v1.0.0); the
comments give what it returned. The loader unpickles the file, so check its SHA-256 against
the [model card](MODEL_CARD.md) first. The package pins torch 2.7.1 and e3nn 0.4.4, the
versions of its parity tests; the mace-torch file below needs only mace-torch.

## An ASE calculator

```python
import envtok_mace
from pymatgen.core import Lattice, Structure

calc = envtok_mace.load_calculator("mace-envtok-1.0.0.pt")  # CPU, float64
li2s = Structure.from_spacegroup(  # antifluorite Li2S, 12 atoms
    "Fm-3m", Lattice.cubic(5.72), ["Li", "S"], [[0.25, 0.25, 0.25], [0, 0, 0]]
)
atoms = li2s.to_ase_atoms()
atoms.calc = calc
atoms.get_potential_energy()  # -47.8813 eV
atoms.get_stress()[:3]  # 0.00375 eV/A^3 each, 0.60 GPa: Voigt order, positive under tension
```

- `envtok_mace.load_model(path)` returns the model itself, a `torch.nn.Module`. Both
  functions also read this package's training checkpoints and mace-torch `.model` files.
- Neither changes `torch.get_default_dtype()`, and a calculator gives the same numbers
  under either default, so it can share a session with float32 models.
- Stress is given for cells periodic in all three directions. A slab or a molecule gets
  energy and forces, and `get_stress()` raises ASE's `PropertyNotImplementedError`.

## MatCalc

MatCalc's property calculators take an ASE calculator in place of a model name, and
`matcalc.load_fp(calc)` returns it unchanged (matcalc 0.5.1):

```python
from matcalc import ElasticityCalc, RelaxCalc

relaxed = RelaxCalc(calc, fmax=0.01).calc(li2s)
relaxed["a"], relaxed["energy"]  # 5.690 A, -47.8875 eV
elastic = ElasticityCalc(
    calc, fmax=0.01, relax_structure=False, relax_deformed_structures=True, units_GPa=True
).calc(relaxed)
elastic["bulk_modulus_vrh"], elastic["shear_modulus_vrh"]  # 35.5, 31.7 GPa
```

C11, C12 and C44 are 74.4, 16.1 and 33.5 GPa. MatCalc-Bench's PBE values for this compound
(mp-1153) are 40.5 and 33.9 GPa for the two moduli. `EOSCalc` and `PhononCalc` run the same
way: 36.9 GPa from the Birch-Murnaghan fit, a highest phonon frequency of 14.6 THz and no
imaginary mode (768-atom supercells, 20 s). `ElasticityCalc` warns here that the mean R² of
its fits, 0.33, is below 0.95: on a cubic crystal that mean runs over 36 pairs of a strain
and a stress component, and 24 of them have no linear response by symmetry. The other 12
have R² above 0.999.

## mace-torch and LAMMPS

`envtok-mace export-mace --src mace-envtok-1.0.0.pt --dst mace-envtok.model` writes the
weights as a mace-torch file. It needs mace-torch but not this package, and mace-torch
compiles it for LAMMPS (see the README).

```python
from mace.calculators import MACECalculator

atoms.rattle(0.05, seed=0)  # so that the forces are not zero by symmetry
energy, forces = atoms.get_potential_energy(), atoms.get_forces()
atoms.calc = MACECalculator(model_paths="mace-envtok.model", device="cpu", default_dtype="float64")
abs(atoms.get_potential_energy() - energy)  # 1e-14 eV
abs(atoms.get_forces() - forces).max()  # 1e-15 eV/A
```

Over 40 OMat24 frames the largest float64 difference is 7e-7 eV/Å, from the ZBL exponents
(see the model card). `MACECalculator` sets torch's default dtype to its `default_dtype`
for the rest of the session; mace-torch's forward pass needs that.

## Elements

The model has 68 elements, Z = 1–56 and 72–83: no lanthanides, and nothing from polonium
on (`calc.model.config.z_table`). A structure with any other element, lanthanum for one,
raises `ValueError: structure contains an element outside the model's element table`
before the network is evaluated.

## float32, float64 and GPUs

The model was trained in float32. The benchmarks that drive it through ASE ran in float64,
except Li diffusion (float32) and NVE drift (both); see [BENCHMARKS.md](BENCHMARKS.md).
float64 is the default of both loaders here, and `dtype="float32"` gives the other.
On a rattled 96-atom Li2S cell the two differ by 0.7 µeV/atom in the energy, at most
9e-6 eV/Å in the forces and 5e-8 eV/Å³ in the stress, and a call took 0.23 s against 0.31 s
on 8 threads of a laptop CPU. Use float64 where forces must be finer than that: MatCalc's
`PhononCalc`, for one, relaxes to 1e-5 eV/Å by default.

`device="cuda"` moves the same model to a GPU, and `backend="cueq"` converts the weights to
cuEquivariance's fused kernels, which need the `cueq` extra (Linux with CUDA 12). The model
card has the timings of the benchmark runs: on an A100 in float32, one call for 1,372 atoms
takes 0.095 s with cuEquivariance, 0.25 s with e3nn, and 9.1 s on 16 CPU cores. No GPU was
at hand for this page: `backend="cueq"` was run only on a CPU, where cuEquivariance falls
back to plain PyTorch and gives the energy and forces of e3nn to 2e-15 eV/Å.
