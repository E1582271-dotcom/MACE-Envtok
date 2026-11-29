"""What the per-element tables show of the level-of-theory gap between MatPES and OMat24.

MatPES is PBE without a Hubbard U (pymatgen's MatPESStaticSet: PBE_64 pseudopotentials,
680 eV cutoff). OMat24, the training data, follows the Materials Project settings: PBE
with U on the oxides and fluorides of Co, Cr, Fe, Mn, Mo, Ni, V and W, PBE_54
pseudopotentials, 520 eV. Energies of an OMat24-trained model on MatPES therefore carry
an offset that has nothing to do with the model. This module sets the errors on MatPES
bulk against those on held-out OMat24, where the level of theory is that of the
training data, for every model in ``results/accuracy``.

Two outputs in ``results/accuracy/matpes``: ``element_offsets.csv``, one row per
element, and ``element_offsets_summary.json``. In the summary every number on MatPES
bulk has the same number on held-out OMat24 next to it. It gives the energy MAE and the
force MAE over the whole of each test set; the force MAE that held-out OMat24 would have
with the elements in the proportions of MatPES bulk; the median per-element energy MAE
of each group of elements; the per-element ratio of the error on MatPES bulk to that on
held-out OMat24, for energies and for forces; and the correlation of the per-element
energy MAE between models. What can speak for an offset is how much larger the energy
error is on MatPES bulk than on held-out OMat24, in every model and for every element,
set against the change of the force error at matched proportions of the elements. The
correlation between models cannot by itself: models agree on which elements are hard on
held-out OMat24 too.
"""

from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

from .results_io import read_csv, read_json

U_METALS = ("Co", "Cr", "Fe", "Mn", "Mo", "Ni", "V", "W")  # U in their oxides and fluorides
ANIONS = ("O", "F")
GROUPS = ("u_metal", "o_f", "other")
TEST_SETS = {"matpes_bulk": "matpes", "heldout_omat24": "omat24"}  # summary key: tag in the columns
MIN_ATOMS = 1000  # elements with fewer atoms on MatPES bulk are left out of the statistics
CAVEATS = (
    "The energy error of an element is taken over every structure that contains it, so these "
    "tables cannot separate the oxides and fluorides, where U applies, from other compounds of "
    "the same metals.",
    "U is not the only setting that differs: the two datasets use different pseudopotential "
    "releases (for Ba and Xe different potentials), cutoffs, k-point densities and smearing.",
    "The two test sets hold different structures, so a ratio of errors mixes the level of "
    "theory with how hard the structures are. Weighting the force MAE of held-out OMat24 by "
    "the atoms of MatPES bulk takes the proportions of the elements out of that, and nothing else.",
    "A high correlation of the per-element energy MAE between models is not by itself evidence "
    "of an offset: models also agree on which elements are hard on held-out OMat24, where there "
    "is none, and that correlation is given next to the one on MatPES bulk.",
)


def group(symbol: str) -> str:
    return "u_metal" if symbol in U_METALS else "o_f" if symbol in ANIONS else "other"


def element_rows(matpes: list[dict], omat: list[dict]) -> tuple[list[dict], list[str]]:
    """One row per element present in both tables: errors on MatPES bulk and on held-out
    OMat24 for each model, and their ratios."""
    models = list(dict.fromkeys(r["model"] for r in matpes))
    bulk = {(r["model"], r["symbol"]): r for r in matpes if r["domain"] == "bulk"}
    held = {(r["model"], r["symbol"]): r for r in omat if r["domain"] == "all"}
    rows = []
    for symbol in dict.fromkeys(s for _, s in bulk):
        if any((m, symbol) not in bulk or (m, symbol) not in held for m in models):
            continue
        first = bulk[models[0], symbol]
        row = {
            "Z": int(first["Z"]),
            "symbol": symbol,
            "group": group(symbol),
            "n_atoms_matpes_bulk": int(first["n_atoms"]),
            "n_atoms_omat24": int(held[models[0], symbol]["n_atoms"]),
        }
        for m in models:
            for quantity, key in (("energy", "energy_mae_meV_per_atom"), ("force", "force_mae_meV_per_A")):
                a, b = float(bulk[m, symbol][key]), float(held[m, symbol][key])
                row[f"{quantity}_mae_matpes_{m}"] = a
                row[f"{quantity}_mae_omat24_{m}"] = b
                row[f"{quantity}_ratio_{m}"] = a / b
        rows.append(row)
    return sorted(rows, key=lambda r: r["Z"]), models


def pooled_mae(matpes: dict, omat: dict, models: list[str], key: str) -> dict:
    """An error over the whole of MatPES bulk and of held-out OMat24 (``key`` of the two
    ``summary.json`` of ``results/accuracy``), with the difference and the ratio."""
    out = {}
    for m in models:
        a = matpes["models"][m]["domains"]["bulk"][key]
        b = omat["models"][m]["domains"]["all"][key]
        out[m] = {
            "matpes_bulk": a,
            "heldout_omat24": b,
            "matpes_bulk_minus_heldout_omat24": a - b,
            "matpes_bulk_over_heldout_omat24": a / b,
        }
    return out


def force_mae_at_matpes_bulk_composition(rows: list[dict], models: list[str]) -> dict:
    """The force MAE held-out OMat24 would have with the elements in the proportions of
    MatPES bulk: the per-element force MAE on held-out OMat24, averaged with the atoms of
    MatPES bulk as weights. The force MAE of a test set is the same average with its own
    atoms, so this takes the composition out of the comparison of the two test sets."""
    atoms = [r["n_atoms_matpes_bulk"] for r in rows]
    return {m: float(np.average([r[f"force_mae_omat24_{m}"] for r in rows], weights=atoms)) for m in models}


def _ratio_statistics(kept: list[dict], column: str) -> dict:
    """How the per-element ratio of an error on MatPES bulk to that on held-out OMat24 is
    spread, and whether it is higher for the elements U applies to than for the others."""
    ratio = np.array([r[column] for r in kept])
    affected = np.array([r["group"] != "other" for r in kept])
    a, b = ratio[affected], ratio[~affected]
    return {
        "n_elements_above_1": int((ratio > 1).sum()),
        "min": float(ratio.min()),
        "median": float(np.median(ratio)),
        "max": float(ratio.max()),
        "median_u_metals_o_f": float(np.median(a)),
        "median_other": float(np.median(b)),
        "mann_whitney_p": float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue),
    }


def summarise(rows: list[dict], models: list[str], min_atoms: int = MIN_ATOMS) -> dict:
    """The per-element statistics, over the elements with at least ``min_atoms`` atoms on
    MatPES bulk; the same elements enter on both test sets."""
    kept = [r for r in rows if r["n_atoms_matpes_bulk"] >= min_atoms]

    def column(name: str, only_group: str | None = None) -> list[float]:
        return [r[name] for r in kept if only_group is None or r["group"] == only_group]

    return {
        "min_atoms_on_matpes_bulk": min_atoms,
        "n_elements": len(kept),
        "n_elements_by_group": {g: sum(r["group"] == g for r in kept) for g in GROUPS},
        "median_per_element_energy_mae_meV_per_atom": {
            m: {
                name: {g: float(np.median(column(f"energy_mae_{tag}_{m}", g))) for g in GROUPS}
                for name, tag in TEST_SETS.items()
            }
            for m in models
        },
        **{
            f"per_element_{quantity}_mae_ratio_matpes_bulk_over_heldout_omat24": {
                m: _ratio_statistics(kept, f"{quantity}_ratio_{m}") for m in models
            }
            for quantity in ("energy", "force")
        },
        "per_element_energy_mae_pearson_r_between_models": {
            f"{a} vs {b}": {
                name: float(
                    np.corrcoef(column(f"energy_mae_{tag}_{a}"), column(f"energy_mae_{tag}_{b}"))[0, 1]
                )
                for name, tag in TEST_SETS.items()
            }
            for a, b in combinations(models, 2)
        },
        "caveats": list(CAVEATS),
    }


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--results", default="results")
    p.add_argument("--min-atoms", type=int, default=MIN_ATOMS)


def run(args: argparse.Namespace) -> None:
    acc = Path(args.results) / "accuracy"
    rows, models = element_rows(
        read_csv(acc / "matpes/per_element.csv"), read_csv(acc / "omat24_val90/per_element.csv")
    )
    with (acc / "matpes/element_offsets.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    whole = read_json(acc / "matpes/summary.json"), read_json(acc / "omat24_val90/summary.json")
    pooled = pooled_mae(*whole, models, "energy_mae_meV_per_atom")
    summary = {
        "pooled_energy_mae_meV_per_atom": pooled,
        "pooled_force_mae_meV_per_A": pooled_mae(*whole, models, "force_mae_meV_per_A"),
        "heldout_omat24_force_mae_at_matpes_bulk_composition_meV_per_A": (
            force_mae_at_matpes_bulk_composition(rows, models)
        ),
        **summarise(rows, models, args.min_atoms),
    }
    (acc / "matpes/element_offsets_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    for m, v in pooled.items():
        print(
            f"{m}: energy MAE {v['matpes_bulk']:.1f} meV/atom on MatPES bulk, "
            f"{v['heldout_omat24']:.1f} on held-out OMat24"
        )
    for pair, r in summary["per_element_energy_mae_pearson_r_between_models"].items():
        print(
            f"{pair}: per-element energy MAE, Pearson r {r['matpes_bulk']:.4f} on MatPES bulk, "
            f"{r['heldout_omat24']:.4f} on held-out OMat24"
        )
