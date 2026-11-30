"""From-scratch MACE interatomic potential and distributed training stack."""

from typing import TYPE_CHECKING

import torch as _torch

# e3nn 0.4.4 (pinned by mace-torch) loads a constants file that contains Python
# `slice` objects; torch >= 2.6 only unpickles allow-listed types by default.
_torch.serialization.add_safe_globals([slice])

__version__ = "1.1.0"
__all__ = ["__version__", "load_calculator", "load_model"]

if TYPE_CHECKING:
    from .api import load_calculator, load_model


def __getattr__(name: str):
    """``load_model`` and ``load_calculator``, from ``envtok_mace.api``. That module is
    imported at their first use: it brings in e3nn and ASE, which a plain
    ``import envtok_mace`` does not need."""
    if name in ("load_calculator", "load_model"):
        from . import api

        return getattr(api, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals(), "load_calculator", "load_model"])
