"""The ASE calculator must agree with the batched pipeline and with finite differences."""

import numpy as np
import pytest
import torch

from envtok_mace.data.batch import collate
from envtok_mace.eval.ase_calc import EnvTokCalculator


@pytest.fixture(scope="module")
def calc(envtok_model_path):
    return EnvTokCalculator(envtok_model_path, device="cpu", dtype=torch.float64)


def test_matches_the_batched_pipeline(val40, calc):
    """Same edges, same energies, forces and Voigt stress as training-time batching."""
    idx = np.arange(6)
    batch = collate(val40, idx).to(dtype=torch.float64)
    ref = calc.model(batch, compute_force=True, compute_stress=True, training=False)
    a0 = 0
    for g, i in enumerate(idx):
        atoms = val40.to_atoms(int(i))
        atoms.calc = calc
        n = len(atoms)
        assert atoms.get_potential_energy() == pytest.approx(ref["energy"][g].item(), rel=1e-12)
        assert np.allclose(
            atoms.get_forces(), ref["forces"][a0 : a0 + n].detach().numpy(), rtol=1e-10, atol=1e-12
        )
        s = ref["stress"][g].detach().numpy()
        voigt = np.array([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]])
        assert np.allclose(atoms.get_stress(), voigt, rtol=1e-10, atol=1e-13)
        a0 += n


def test_forces_and_stress_are_derivatives_of_the_energy(val40, calc):
    """Finite differences fix the sign and the Voigt order independently of our code."""
    from ase.calculators.fd import calculate_numerical_forces, calculate_numerical_stress

    atoms = val40.to_atoms(3)
    atoms.calc = calc
    assert np.allclose(atoms.get_forces(), calculate_numerical_forces(atoms, eps=1e-5), atol=1e-6)
    assert np.allclose(atoms.get_stress(), calculate_numerical_stress(atoms, eps=1e-6), atol=1e-7)


def test_rebuilds_the_graph_after_a_move(val40, calc):
    atoms = val40.to_atoms(0)
    atoms.calc = calc
    e0 = atoms.get_potential_energy()
    atoms.positions[0] += 0.05
    assert atoms.get_potential_energy() != pytest.approx(e0, rel=1e-9)
    atoms.set_cell(atoms.cell * 1.02, scale_atoms=True)
    assert np.isfinite(atoms.get_stress()).all()


def test_without_stress_and_with_unwrapped_positions_nothing_else_changes(val40, envtok_model_path):
    """MD at a fixed cell skips the stress, and its atoms may leave the cell."""
    plain = EnvTokCalculator(envtok_model_path, device="cpu", dtype=torch.float64, stress=False)
    full = EnvTokCalculator(envtok_model_path, device="cpu", dtype=torch.float64)
    atoms = val40.to_atoms(2)
    atoms.calc = full
    e, f = atoms.get_potential_energy(), atoms.get_forces()
    moved = atoms.copy()
    moved.positions[0] += moved.cell[0] - 2 * moved.cell[2]  # the same crystal
    moved.calc = plain
    assert moved.get_potential_energy() == pytest.approx(e, rel=1e-12)
    assert np.allclose(moved.get_forces(), f, rtol=1e-10, atol=1e-12)
    assert "stress" not in plain.results


def test_a_cell_that_is_not_periodic_in_three_directions_has_no_stress():
    """It raises the error ASE defines for a property a calculator cannot give, with the
    reason; a small random model is enough to show it."""
    from ase.build import bulk, fcc111, molecule
    from ase.calculators.calculator import PropertyNotImplementedError

    from envtok_mace.model.mace import MACE, MACEConfig

    torch.set_default_dtype(torch.float64)
    calc = EnvTokCalculator(MACE(MACEConfig(num_channels=8, radial_mlp=(8, 8))), dtype=torch.float64)
    for atoms in (fcc111("Cu", size=(1, 1, 3), vacuum=6.0), molecule("H2O", vacuum=6.0)):
        atoms.calc = calc
        energy, forces = atoms.get_potential_energy(), atoms.get_forces()
        assert np.isfinite(energy) and np.isfinite(forces).all()
        with pytest.raises(PropertyNotImplementedError, match="not periodic in all three directions"):
            atoms.get_stress()
        assert calc.results["energy"] == energy  # what was computed is kept
    crystal = bulk("Cu")
    crystal.calc = calc
    assert crystal.get_stress().shape == (6,)
    calc.stress = False
    calc.reset()
    with pytest.raises(PropertyNotImplementedError, match="stress=False"):
        crystal.get_stress()
