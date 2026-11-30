"""Load a model, or an ASE calculator around it, from another program.

    import envtok_mace

    atoms.calc = envtok_mace.load_calculator("mace-envtok-1.0.0.pt")  # CPU, float64

A file is one of this package's weights files or training checkpoints, or a mace-torch
model file (``.model``). Building a model reads torch's default dtype. The loaders that
the command line and the benchmark runners use (``eval.run_eval.load_model``, and
``EnvTokCalculator`` given a path) therefore set it and leave it set for their process.
The two functions here call those same loaders and then put the default back, so a
session that loads a model keeps the dtype it had.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import torch

from .eval import run_eval
from .eval.ase_calc import EnvTokCalculator
from .model.mace import MACE

_DTYPES = {"float32": torch.float32, "float64": torch.float64}


def _dtype(dtype: torch.dtype | str) -> torch.dtype:
    dtype = _DTYPES.get(dtype, dtype) if isinstance(dtype, str) else dtype
    if dtype not in _DTYPES.values():
        raise ValueError(f"dtype must be float32 or float64, not {dtype!r}")
    return dtype


@contextlib.contextmanager
def _default_dtype_restored():
    """Put torch's default dtype back to what it was, whatever the block does to it."""
    old = torch.get_default_dtype()
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def load_model(
    path: str | Path,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | str = "float64",
    backend: str | None = None,
) -> MACE:
    """The model in ``path``, in evaluation mode, on ``device`` and in ``dtype``.

    ``backend``: None keeps the one the file was written with, which is "e3nn" for the
    released weights and for mace-torch files; "cueq" converts the weights to the
    cuEquivariance kernels (the ``cueq`` extra, for a GPU). A training checkpoint gives its
    EMA weights. Torch's default dtype is the same after the call as before it.
    """
    with _default_dtype_restored():
        return run_eval.load_model(str(path), torch.device(device), _dtype(dtype), backend)


def load_calculator(
    path: str | Path,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | str = "float64",
    backend: str | None = None,
    **kwargs,
) -> EnvTokCalculator:
    """An ASE calculator for the model in ``path``: energy, forces, and stress for cells
    periodic in all three directions.

    ``device``, ``dtype`` and ``backend`` are those of ``load_model``. ``kwargs`` go to
    ``EnvTokCalculator``, e.g. ``stress=False`` for MD at a fixed cell. Torch's default
    dtype is the same after the call as before it, and no later call of the calculator
    depends on it.
    """
    with _default_dtype_restored():
        return EnvTokCalculator(
            str(path), device=torch.device(device), dtype=_dtype(dtype), backend=backend, **kwargs
        )
