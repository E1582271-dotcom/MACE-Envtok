"""A model written as a mace-torch file gives the same results through mace-torch's own tools,
and the bridge refuses what it cannot carry over."""

import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from envtok_mace.data.batch import collate
from envtok_mace.eval.ase_calc import EnvTokCalculator
from envtok_mace.eval.run_eval import load_model
from envtok_mace.model.mace import MACE, MACEConfig

mace_compat = pytest.importorskip("envtok_mace.model.mace_compat")
pytest.importorskip("mace")
export_mace = pytest.importorskip("envtok_mace.eval.export_mace").export_mace

KEYS = ("energy", "forces", "stress")
RELEASED = Path(__file__).resolve().parents[1] / "local" / "release" / "v1.0.0" / "mace-envtok-1.0.0.pt"


def _compare(ours, ref, batch, dtype):
    out = ours(batch.to(dtype=dtype), compute_force=True, compute_stress=True)
    exp = ref(mace_compat.mace_input_dict(batch, ref), compute_force=True, compute_stress=True)
    return {k: (out[k].detach() - exp[k].detach()).abs().max().item() for k in KEYS}


@pytest.fixture
def weights(tmp_path):
    """A randomly initialised model as a weights file."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    model = MACE(MACEConfig())
    path = tmp_path / "weights.pt"
    torch.save({"model_config": model.config.to_dict(), "model": model.state_dict()}, path)
    return path


def test_to_mace_gives_the_same_results(val40, weights):
    model = load_model(weights, torch.device("cpu"), torch.float64, "e3nn")
    ref = mace_compat.to_mace(model)
    assert sum(p.numel() for p in ref.parameters()) == sum(p.numel() for p in model.parameters())
    diff = _compare(model, ref, collate(val40, np.arange(8)), torch.float64)
    assert max(diff.values()) < 1e-12, diff


def test_to_mace_needs_the_e3nn_backend():
    cueq = SimpleNamespace(config=SimpleNamespace(backend="cueq"))
    with pytest.raises(ValueError, match="e3nn"):
        mace_compat.to_mace(cueq)


def test_the_file_works_with_mace_calculator(val40, weights, tmp_path):
    from mace.calculators import MACECalculator

    dst = tmp_path / "exported.model"
    report = export_mace(weights, dst)
    assert report["bytes"] == dst.stat().st_size
    theirs = MACECalculator(model_paths=str(dst), device="cpu", default_dtype="float64")
    ours = EnvTokCalculator(weights, device="cpu", dtype="float64", backend="e3nn")
    for i in range(4):
        atoms = val40.to_atoms(i)
        atoms.calc = ours
        energy, forces, stress = atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress()
        atoms.calc = theirs
        assert atoms.get_potential_energy() == pytest.approx(energy, abs=1e-12)
        assert np.abs(atoms.get_forces() - forces).max() < 1e-12
        assert np.abs(atoms.get_stress() - stress).max() < 1e-12


def test_the_file_compiles_for_lammps(val40, weights, tmp_path, monkeypatch):
    """mace-torch's TorchScript for LAMMPS, run without LAMMPS on every atom as a local one."""
    from mace.cli import create_lammps_model

    dst = tmp_path / "exported.model"
    export_mace(weights, dst)
    monkeypatch.setattr(sys, "argv", ["create_lammps_model", str(dst)])
    create_lammps_model.main()
    compiled = torch.jit.load(f"{dst}-lammps.pt", map_location="cpu")

    model = load_model(weights, torch.device("cpu"), torch.float64, "e3nn")
    ref = mace_compat.to_mace(model)
    batch = collate(val40, np.arange(1))
    out = model(batch.to(dtype=torch.float64), compute_force=True, compute_stress=False)
    data = mace_compat.mace_input_dict(batch, ref)
    natoms = data["positions"].shape[0]
    result = compiled(data, torch.ones(natoms, dtype=torch.float64), compute_virials=False)
    assert result["total_energy_local"].item() == pytest.approx(out["energy"].item(), abs=1e-10)
    assert (result["forces"].detach() - out["forces"].detach()).abs().max().item() < 1e-10


@pytest.mark.skipif(not RELEASED.exists(), reason="the released weights are not in local/")
def test_released_weights_differ_only_by_the_rounding_of_zbl_exponents(val40):
    batch = collate(val40, np.arange(len(val40)))
    model = load_model(RELEASED, torch.device("cpu"), torch.float64, "e3nn")
    ref = mace_compat.to_mace(model)
    as_released = _compare(model, ref, batch, torch.float64)
    assert as_released["forces"] < 1e-6 and as_released["energy"] < 1e-6, as_released

    exact = MACE(MACEConfig.from_dict(model.config.to_dict())).to(torch.float64).zbl.b
    model.zbl.b.copy_(exact)
    aligned = _compare(model, ref, batch, torch.float64)
    assert max(aligned.values()) < 1e-12, aligned


@pytest.mark.skipif(not RELEASED.exists(), reason="the released weights are not in local/")
def test_released_weights_agree_in_float32(val40):
    """The precision of training and of the OMat24 and MatPES errors: only summation order differs."""
    batch = collate(val40, np.arange(len(val40)))
    model = load_model(RELEASED, torch.device("cpu"), torch.float32, "e3nn")
    ref = mace_compat.to_mace(model)
    diff = _compare(model, ref, batch, torch.float32)
    assert diff["forces"] < 2e-4 and diff["stress"] < 1e-6, diff
    assert diff["energy"] / batch.natoms.min().item() < 1e-5, diff


# ----------------------------------------------------- what the bridge refuses
SMALL = MACEConfig(num_channels=4, radial_mlp=(4,), z_table=(1, 8, 14), e0s={1: -1.0, 8: -2.0, 14: -3.0})


def _cueq_config(modules):
    pytest.importorskip("cuequivariance_torch")
    return modules.wrapper_ops.CuEquivarianceConfig(
        enabled=True, layout="mul_ir", group="O3_e3nn", optimize_all=True
    )


def _reduced_cg(modules):
    pytest.importorskip("cuequivariance_torch")  # without it mace-torch builds the full basis
    return True


# (the part of the error that names the setting, the ScaleShiftMACE arguments that select it)
UNSUPPORTED = [
    ("apply_cutoff=False", lambda m: {"apply_cutoff": False}),
    (
        "2 heads",
        lambda m: {
            "heads": ["a", "b"],
            "atomic_energies": np.zeros((2, 3)),
            "atomic_inter_scale": [1.0, 1.0],
            "atomic_inter_shift": [0.0, 0.0],
        },
    ),
    (
        "interaction blocks RealAgnosticInteractionBlock",
        lambda m: {"interaction_cls_first": m.interaction_classes["RealAgnosticInteractionBlock"]},
    ),
    (
        "RealAgnosticDensityInteractionBlock, RealAgnosticResidualInteractionBlock",
        lambda m: {"interaction_cls": m.interaction_classes["RealAgnosticResidualInteractionBlock"]},
    ),
    ("use_reduced_cg=True", lambda m: {"use_reduced_cg": _reduced_cg(m)}),
    ("a gate other than silu", lambda m: {"gate": torch.tanh}),
    ("a gate other than silu", lambda m: {"gate": None}),
    ("readout NonLinearBiasReadoutBlock", lambda m: {"readout_cls": m.blocks.NonLinearBiasReadoutBlock}),
    (
        "embedding_specs",
        lambda m: {
            "embedding_specs": {
                "charge": {"type": "continuous", "per": "graph", "in_dim": 1, "emb_dim": 4, "use_bias": True}
            }
        },
    ),
    ("radial basis GaussianBasis", lambda m: {"radial_type": "gaussian"}),
    ("distance transform SoftTransform", lambda m: {"distance_transform": "Soft"}),
    ("use_last_readout_only=True", lambda m: {"use_last_readout_only": True}),
    ("cuEquivariance modules (cueq_config)", lambda m: {"cueq_config": _cueq_config(m)}),
]


@pytest.mark.parametrize(
    ("named", "arguments"), UNSUPPORTED, ids=[f"{i}-{n[:24]}" for i, (n, _) in enumerate(UNSUPPORTED)]
)
def test_a_mace_torch_setting_we_do_not_have_is_refused_by_name(named, arguments):
    """With the cutoff, the gate, the biased readout and the extra embeddings the weights
    fit our model all the same, and it used to load and give other energies."""
    from mace import modules

    torch.set_default_dtype(torch.float64)
    ref = mace_compat.build_reference_mace(SMALL, **arguments(modules))
    with pytest.raises(ValueError, match="not implemented here: .*" + re.escape(named)):
        mace_compat.config_from_mace(ref)
    with pytest.raises(ValueError, match="not implemented here"):
        mace_compat.from_mace(ref)


def test_settings_we_do_have_are_not_refused():
    torch.set_default_dtype(torch.float64)
    variants = (
        {},
        {"distance_transform": "None", "pair_repulsion": False},
        {"correlation": 2, "num_interactions": 3},
    )
    for arguments in variants:
        ref = mace_compat.build_reference_mace(SMALL, **arguments)
        assert mace_compat.unsupported_settings(ref) == []
        ours = mace_compat.from_mace(ref)
        assert sum(p.numel() for p in ours.parameters()) == sum(p.numel() for p in ref.parameters())
    # a model built where cuEquivariance is not installed carries the flag and the full basis
    ref.use_reduced_cg = True
    assert mace_compat.unsupported_settings(ref) == []


def test_a_learned_part_without_a_counterpart_is_refused():
    """The net under the named settings: nothing learned in the reference may be left out."""
    torch.set_default_dtype(torch.float64)
    ref = mace_compat.build_reference_mace(SMALL)
    ref.extra = torch.nn.Linear(2, 2)
    with pytest.raises(KeyError, match="without a counterpart here.*extra.bias"):
        mace_compat.from_mace(ref)


@pytest.mark.parametrize("z", [57, 84, 118])
def test_an_element_outside_the_reference_table_raises_cleanly(z):
    """As in MACE.species_index: Z >= 84 used to index past the end of the lookup table,
    which on a GPU is a device assertion that ends the use of CUDA in the process."""
    torch.set_default_dtype(torch.float64)
    ref = mace_compat.build_reference_mace(MACEConfig(num_channels=4, radial_mlp=(4,)))
    batch = SimpleNamespace(positions=torch.zeros(2, 3), numbers=torch.tensor([14, z]))
    with pytest.raises(ValueError, match="outside the model's element table"):
        mace_compat.mace_input_dict(batch, ref)


def test_the_reference_evaluation_puts_the_default_dtype_back(val40, weights, tmp_path):
    from envtok_mace.eval.reference import predict_with_mace

    dst = tmp_path / "exported.model"
    export_mace(weights, dst)
    idx = np.arange(3)
    model = load_model(weights, torch.device("cpu"), torch.float64, "e3nn")
    out = model(collate(val40, idx).to(dtype=torch.float64), compute_force=True, compute_stress=True)
    torch.set_default_dtype(torch.float32)
    pred = predict_with_mace(str(dst), val40, idx, dtype=torch.float64)
    assert torch.get_default_dtype() == torch.float32
    assert np.abs(pred["energy"] - out["energy"].detach().numpy()).max() < 1e-11
    assert np.abs(pred["forces"] - out["forces"].detach().numpy()).max() < 1e-12
