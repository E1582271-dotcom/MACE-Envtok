"""The public loaders, called as from another program: with any default dtype, and through MatCalc."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import envtok_mace
from envtok_mace.data.batch import collate
from envtok_mace.eval.export import export_weights
from envtok_mace.model.mace import MACE, MACEConfig
from envtok_mace.train.checkpoint import save_checkpoint

RELEASED = Path(__file__).resolve().parents[1] / "local" / "release" / "v1.0.0" / "mace-envtok-1.0.0.pt"
DTYPES = (torch.float32, torch.float64)
GPA = 160.21766208  # eV/A^3 -> GPa


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """A small random model in the three kinds of file the loaders read: a training
    checkpoint, the weights file exported from it, and that one written for mace-torch."""
    folder = tmp_path_factory.mktemp("api")
    paths = {kind: folder / name for kind, name in (("checkpoint", "best.pt"), ("weights", "weights.pt"))}
    old = torch.get_default_dtype()
    try:  # the export uses the command line's loader, which leaves the default dtype set
        torch.set_default_dtype(torch.float64)
        torch.manual_seed(0)
        model = MACE(MACEConfig(num_channels=8, radial_mlp=(8, 8)))
        model.scale.fill_(10.0)  # so the forces are not tiny
        save_checkpoint(
            paths["checkpoint"], {"model_config": model.config.to_dict(), "model": model.state_dict()}
        )
        export_weights(str(paths["checkpoint"]), str(paths["weights"]))
        try:
            from envtok_mace.eval.export_mace import export_mace

            export_mace(str(paths["weights"]), str(folder / "exported.model"))
            paths["mace"] = folder / "exported.model"
        except ImportError:  # mace-torch is a development dependency
            pass
    finally:
        torch.set_default_dtype(old)
    return paths


def _file(files, kind):
    if kind not in files:
        pytest.skip("mace-torch is not installed")
    return files[kind]


def _results(calc, atoms):
    atoms = atoms.copy()
    atoms.calc = calc
    return atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress()


@pytest.mark.parametrize("default", DTYPES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", ["checkpoint", "weights", "mace"])
def test_loading_leaves_the_default_dtype_as_it_was(files, kind, dtype, default):
    path = _file(files, kind)
    torch.set_default_dtype(default)
    model = envtok_mace.load_model(path, dtype=dtype)
    assert torch.get_default_dtype() == default
    assert {p.dtype for p in model.parameters()} == {dtype} and not model.training
    calc = envtok_mace.load_calculator(path, dtype=str(dtype).removeprefix("torch."))
    assert torch.get_default_dtype() == default
    assert calc.dtype == dtype


def test_a_failed_load_also_puts_the_default_dtype_back(tmp_path):
    torch.set_default_dtype(torch.float32)
    for load in (envtok_mace.load_model, envtok_mace.load_calculator):
        with pytest.raises(FileNotFoundError):
            load(tmp_path / "missing.pt", dtype="float64")
        assert torch.get_default_dtype() == torch.float32


def test_a_float64_calculator_gives_the_same_results_under_either_default(files, val40):
    """The case of a session at torch's own default, float32, that loads the model in float64."""
    got = {}
    for default in DTYPES:
        torch.set_default_dtype(default)
        calc = envtok_mace.load_calculator(files["weights"], dtype="float64")
        got[default] = _results(calc, val40.to_atoms(3))
        assert torch.get_default_dtype() == default
    (e32, f32, s32), (e64, f64, s64) = got[torch.float32], got[torch.float64]
    assert e32 == pytest.approx(e64, rel=0, abs=1e-12)
    assert np.abs(f32 - f64).max() < 1e-12 and np.abs(s32 - s64).max() < 1e-12
    assert np.abs(f64).max() > 0.1  # a real comparison, not one of zeros


@pytest.mark.parametrize("default", DTYPES)
def test_a_float32_calculator_computes_in_float32_under_either_default(files, val40, default):
    """No tensor of a call takes the session's dtype: mace-torch, for one, returns a float64
    energy from a float32 model when the default is float64."""
    torch.set_default_dtype(default)
    calc = envtok_mace.load_calculator(files["weights"], dtype="float32")
    out = calc.model(calc._batch(val40.to_atoms(3)), compute_force=True, compute_stress=True)
    assert {out[key].dtype for key in ("energy", "node_energy", "forces", "stress")} == {torch.float32}
    energy, forces, stress = _results(calc, val40.to_atoms(3))
    assert np.isfinite(energy) and forces.dtype == stress.dtype == np.float64  # as ASE expects


def test_the_calculator_agrees_with_the_batched_pipeline(files, val40):
    torch.set_default_dtype(torch.float32)  # a session that is not ours
    model = envtok_mace.load_model(files["checkpoint"])
    calc = envtok_mace.load_calculator(files["checkpoint"])
    idx = np.arange(6)
    batch = collate(val40, idx).to(dtype=torch.float64)
    ref = model(batch, compute_force=True, compute_stress=True, training=False)
    start = 0
    for g, i in enumerate(idx):
        atoms = val40.to_atoms(int(i))
        energy, forces, stress = _results(calc, atoms)
        n = len(atoms)
        assert energy == pytest.approx(ref["energy"][g].item(), rel=1e-12)
        assert np.allclose(forces, ref["forces"][start : start + n].detach().numpy(), rtol=1e-10, atol=1e-12)
        s = ref["stress"][g].detach().numpy()
        voigt = np.array([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]])
        assert np.allclose(stress, voigt, rtol=1e-10, atol=1e-13)
        start += n


def test_a_mace_torch_file_gives_the_model_it_was_written_from(files, val40):
    ours = envtok_mace.load_calculator(files["weights"])
    back = envtok_mace.load_calculator(_file(files, "mace"))
    for i in (0, 5):
        (e, f, s), (e2, f2, s2) = _results(ours, val40.to_atoms(i)), _results(back, val40.to_atoms(i))
        assert e2 == pytest.approx(e, rel=0, abs=1e-11)
        assert np.abs(f2 - f).max() < 1e-12 and np.abs(s2 - s).max() < 1e-12


@pytest.mark.parametrize("name", ["weights.pt", "published.model"])
def test_a_misspelt_backend_or_dtype_is_refused_before_the_file_is_read(tmp_path, name):
    with pytest.raises(ValueError, match="unknown backend 'cuda'"):
        envtok_mace.load_model(tmp_path / name, backend="cuda")
    with pytest.raises(ValueError, match="float32 or float64"):
        envtok_mace.load_calculator(tmp_path / name, dtype="float16")


def test_the_loaders_are_imported_only_when_asked_for():
    """The command line imports the package on every call; e3nn and ASE come with the loaders."""
    code = (
        "import sys, envtok_mace\n"
        "print([m for m in ('ase', 'e3nn', 'envtok_mace.api') if m in sys.modules])\n"
        "from envtok_mace import load_calculator, load_model\n"
        "print('envtok_mace.api' in sys.modules, load_model.__module__)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.splitlines() == ["[]", "True envtok_mace.api"]
    assert {"load_calculator", "load_model"} <= set(dir(envtok_mace)) & set(envtok_mace.__all__)
    misspelt = "load_calc"
    with pytest.raises(AttributeError, match="no attribute 'load_calc'"):
        getattr(envtok_mace, misspelt)


# ---------------------------------------------------------------------- MatCalc
def _moduli(calc, structure, **kwargs):
    matcalc = pytest.importorskip("matcalc")
    result = matcalc.ElasticityCalc(calc, units_GPa=True, r2_min=-1, **kwargs).calc(structure)
    return result, np.asarray(result["elastic_tensor"].voigt)


def test_matcalc_relaxes_and_strains_a_crystal_with_the_calculator(files):
    """A random model has no physics, but its forces and stress are still the derivatives
    of its energy, which is what MatCalc's relaxation and stress-strain fit rely on."""
    matcalc = pytest.importorskip("matcalc")
    from ase.build import bulk

    torch.set_default_dtype(torch.float32)
    calc = envtok_mace.load_calculator(files["checkpoint"])
    assert matcalc.load_fp(calc) is calc  # an ASE calculator is taken as it is
    silicon = bulk("Si", "diamond", a=5.43)
    start = _results(calc, silicon)[0]

    relaxed = matcalc.RelaxCalc(calc, fmax=0.05).calc(silicon)
    assert relaxed["energy"] < start - 0.1  # downhill: with the stress sign reversed it would climb
    final = relaxed["final_structure"].to_ase_atoms()
    final.calc = calc
    assert relaxed["energy"] == pytest.approx(final.get_potential_energy(), rel=1e-12)
    assert np.allclose(relaxed["stress"], final.get_stress(voigt=False), rtol=1e-10, atol=1e-13)

    _, c = _moduli(calc, silicon, relax_structure=False)
    # a cubic crystal: C22 = C33 = C11, C13 = C23 = C12, C55 = C66 = C44
    assert np.allclose(c[[1, 2, 0, 1, 4, 5], [1, 2, 2, 2, 4, 5]], c[[0, 0, 0, 0, 3, 3], [0, 0, 1, 1, 3, 3]])
    # C11 and C12 again, as the slope of the calculator's own stress against a strain along x
    strains = np.array([-0.01, -0.005, 0.005, 0.01])
    stress = []
    for strain in strains:
        strained = silicon.copy()
        strained.set_cell(strained.cell[:] * [1 + strain, 1, 1], scale_atoms=True)
        stress.append(_results(calc, strained)[2] * GPA)
    c11, c12 = (np.polyfit(strains, np.array(stress)[:, k], 1)[0] for k in (0, 1))
    assert abs(c11) > 1 and abs(c12) > 1
    assert (c[0, 0], c[0, 1]) == pytest.approx((c11, c12), rel=1e-2)
    assert torch.get_default_dtype() == torch.float32


@pytest.mark.skipif(not RELEASED.exists(), reason="the released weights are not in local/")
def test_matcalc_with_the_released_weights_gives_the_values_in_the_usage_page():
    """The Li2S example of docs/USAGE.md. MatCalc-Bench's PBE values for it (mp-1153) are a
    bulk modulus of 40.5 GPa and a shear modulus of 33.9 GPa."""
    matcalc = pytest.importorskip("matcalc")
    from pymatgen.core import Lattice, Structure

    torch.set_default_dtype(torch.float32)
    calc = envtok_mace.load_calculator(RELEASED)
    li2s = Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(5.72), ["Li", "S"], [[0.25, 0.25, 0.25], [0, 0, 0]]
    )
    relaxed = matcalc.RelaxCalc(calc, fmax=0.01).calc(li2s)
    assert relaxed["is_converged"]
    assert relaxed["a"] == pytest.approx(5.690, abs=0.005)
    assert relaxed["energy"] / len(li2s) == pytest.approx(-3.9906, abs=1e-3)
    elastic, c = _moduli(calc, relaxed, fmax=0.01, relax_structure=False, relax_deformed_structures=True)
    assert elastic["bulk_modulus_vrh"] == pytest.approx(35.5, rel=0.02)
    assert elastic["shear_modulus_vrh"] == pytest.approx(31.7, rel=0.02)
    assert (c[0, 0], c[0, 1], c[3, 3]) == pytest.approx((74.4, 16.1, 33.5), rel=0.03)
    assert torch.get_default_dtype() == torch.float32
