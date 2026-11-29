"""A census of the six training subsets, and a proxy for what each would cost to relabel.

The paper matches its subsets (EnvTok, DIRECT and four random draws) by the number of
atoms, about 6.5 million each. This module asks what that leaves unequal. From the
published id lists alone it counts structures, parent materials, prototypes and space
groups, the OMat24 sub-datasets each subset draws from, and how far the lists overlap.
From the structures themselves (``--frames``, the Frames files that ``extract`` writes)
it adds atoms, cell sizes, force magnitudes, elements, and a cost proxy.

The cost proxy is not a prediction of core-hours. For every structure it takes the
k-point mesh that VASP generates at a fixed ``KSPACING`` (0.22 1/A, the MatPES setting),
n_i = max(1, ceil(|b_i| / KSPACING)) along each reciprocal vector, before any symmetry
reduction. With k the number of k-points and N the number of atoms, the work of a
plane-wave code per k-point grows as N^2 where applying the Hamiltonian dominates
(bands times grid points) and as N^3 where orthogonalisation does, and exact exchange
couples pairs of k-points; so the proxy sums k N^2, k N^3 and k^2 N^3 over a subset.
It leaves out symmetry, the number of electrons per atom, the number of SCF steps and
vacuum, so only ratios between subsets mean anything, and the spread between the three
says how far the answer depends on the regime.

Outputs, in ``--out``: ``census.csv``, ``sources.csv``, ``overlap.csv`` and
``redundancy_by_source.csv``; with ``--frames`` also ``cells.csv``, ``forces.csv``,
``elements.csv`` and ``relabel_cost.csv``.
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from ..data.extract_subset import read_ids
from .results_io import SEEDS, read_csv

SOURCES = (
    "aimd-from-PBE-1000-npt",
    "aimd-from-PBE-1000-nvt",
    "aimd-from-PBE-3000-npt",
    "aimd-from-PBE-3000-nvt",
    "rattled-1000",
    "rattled-1000-subsampled",
    "rattled-300",
    "rattled-300-subsampled",
    "rattled-500",
    "rattled-500-subsampled",
    "rattled-relax",
)
GROUPS = {"aimd-3000": SOURCES[2:4], "aimd-1000": SOURCES[:2]}
LISTS = {  # label -> file name in the authors' subsets archive
    "envtok": "best_subset_coarsened_v14andAdeep_T100_R0full_asymfloor_designa_supmaterials"
    "_ncov1_alpha1_uw0_topup.txt",
    "direct": "direct_subset_mat_ids_460k.txt",
    **{s: f"random_subset_mat_ids_{s}_356k.txt" for s in SEEDS},
}
LISTS_DIR = Path("local/zenodo/subsets/subsets")
# OMat24 training frames left after the authors' element filter: the pool every subset
# was drawn from (stage 04 of their pipeline description)
POPULATION = 64_648_643
BATCH = 1024  # structures per optimiser step in the paper's and this training
KSPACING = 0.22  # 1/A, MatPESStaticSet
CELL_BINS = (*range(1, 21), 30, 50, 100)  # upper edges of the atoms-per-structure bins
FORCE_ABOVE = (0.1, 1.0, 5.0, 10.0, 50.0)  # eV/A
# cost regimes of a plane-wave calculation as (name, power of k, power of N): Hamiltonian
# application, orthogonalisation, and exact exchange for hybrid functionals
REGIMES = (("k_N2", 1, 2), ("k_N3", 1, 3), ("k2_N3", 2, 3))
_SPACEGROUP = re.compile(r"spg\d+")


# -------------------------------------------------------------------------- ids
def parse(sid: str) -> tuple[str, str, str, str]:
    """Parent material, anonymous formula, space group and OMat24 sub-dataset of an id
    such as ``agm002493213_ABC3_0_spg221_0_aimd-from-PBE-1000-nvt_k4hb18_23``. The
    sub-dataset is not at a fixed position (rattled ids carry one more counter)."""
    tokens = sid.split("_")
    source = [t for t in tokens if t in SOURCES]
    spacegroup = [t for t in tokens if _SPACEGROUP.fullmatch(t)]
    if len(tokens) < 6 or len(source) != 1 or len(spacegroup) != 1 or not tokens[0].startswith("agm"):
        raise ValueError(f"not an OMat24 structure id: {sid!r}")
    return tokens[0], tokens[1], spacegroup[0], source[0]


def effective_number(counts) -> float:
    """exp of the Shannon entropy: the number of equally used classes that would be as diverse."""
    p = np.asarray(list(counts), dtype=float)
    p = p[p > 0] / p.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def census(ids: dict[str, list[str]]) -> list[dict]:
    """One row per subset, from its ids."""
    random_mean = np.mean([len(ids[s]) for s in SEEDS if s in ids]) if any(s in ids for s in SEEDS) else None
    rows = []
    for label, sids in ids.items():
        parents, formulas, spacegroups, _ = zip(*map(parse, sids))
        per_parent = np.array(list(Counter(parents).values()))
        rows.append(
            {
                "subset": label,
                "structures": len(sids),
                "labels_relative_to_random": None if random_mean is None else len(sids) / random_mean,
                "steps_per_epoch": len(sids) // BATCH,
                "parents": len(per_parent),
                "frames_per_parent_mean": float(per_parent.mean()),
                "parents_with_one_frame_share": float((per_parent == 1).mean()),
                "frames_per_parent_max": int(per_parent.max()),
                "anonymous_formulas": len(set(formulas)),
                "anonymous_formulas_effective": effective_number(Counter(formulas).values()),
                "space_groups": len(set(spacegroups)),
                "space_groups_effective": effective_number(Counter(spacegroups).values()),
            }
        )
    return rows


def sources(ids: dict[str, list[str]], atoms: dict[str, dict[str, int]] | None = None) -> list[dict]:
    """Share of each OMat24 sub-dataset in each subset, in structures and, when the
    structures are at hand, in atoms."""
    rows = []
    for label, sids in ids.items():
        n = Counter(parse(s)[3] for s in sids)
        for name, members in (*((s, (s,)) for s in SOURCES), *GROUPS.items()):
            row = {
                "subset": label,
                "source": name,
                "structures": sum(n[m] for m in members),
                "structure_share": sum(n[m] for m in members) / len(sids),
            }
            if atoms is not None and label in atoms:
                row["atoms"] = sum(atoms[label].get(m, 0) for m in members)
                row["atom_share"] = row["atoms"] / sum(atoms[label].values())
            rows.append(row)
    return rows


def overlap(ids: dict[str, list[str]], population: int) -> list[dict]:
    """Structures shared by each pair of subsets, against the number expected if both
    were drawn at random from ``population``. Ids that all the random subsets share
    were placed there by construction, so they are kept out of the draw for those pairs."""
    sets = {k: set(v) for k, v in ids.items()}
    seeds = [s for s in SEEDS if s in sets]
    reserved = set.intersection(*(sets[s] for s in seeds)) if len(seeds) > 1 else set()
    rows = []
    for a, b in combinations(sets, 2):
        r = len(reserved) if a in seeds and b in seeds else 0
        expected = r + (len(sets[a]) - r) * (len(sets[b]) - r) / (population - r)
        shared = len(sets[a] & sets[b])
        rows.append(
            {
                "first": a,
                "second": b,
                "shared": shared,
                "shared_by_construction": r,
                "expected_by_chance": expected,
                "ratio": shared / expected,
                # standard deviations of a Poisson count above the chance level
                "excess_sd": (shared - expected) / np.sqrt(expected - r) if expected > r else None,
            }
        )
    return rows


def redundancy_by_source(results: Path) -> list[dict]:
    """Per OMat24 sub-dataset: its share of the training atoms and of the held-out atoms,
    and the force error of each model on it. A sub-dataset that is rare in training and
    common in the held-out set, yet predicted no worse than the others, is redundant."""
    train = {r["source"]: r for r in read_csv(results / "accuracy/omat24_val90/training_sources.csv")}
    held = [r for r in read_csv(results / "accuracy/omat24_val90/per_source.csv") if r["domain"] == "all"]
    models = list(dict.fromkeys(r["model"] for r in held))
    one = [r for r in held if r["model"] == models[0]]
    total = {
        "train_atoms": sum(int(r["n_atoms"]) for r in train.values()),
        "train_structures": sum(int(r["n_structures"]) for r in train.values()),
        "held_atoms": sum(int(r["n_atoms"]) for r in one),
        "held_structures": sum(int(r["n_structures"]) for r in one),
    }
    rows = []
    for r in one:
        source = r["source"]
        mae = {
            m: float(
                next(x for x in held if x["model"] == m and x["source"] == source)["force_mae_meV_per_A"]
            )
            for m in models
        }
        row = {
            "source": source,
            "train_atom_share": int(train[source]["n_atoms"]) / total["train_atoms"],
            "train_structure_share": int(train[source]["n_structures"]) / total["train_structures"],
            "heldout_atom_share": int(r["n_atoms"]) / total["held_atoms"],
            "heldout_structure_share": int(r["n_structures"]) / total["held_structures"],
        }
        row["heldout_over_train_atom_share"] = row["heldout_atom_share"] / row["train_atom_share"]
        row.update({f"force_mae_meV_per_A_{m}": v for m, v in mae.items()})
        if "mace_omat0" in mae:
            row.update({f"force_mae_over_mace_omat0_{m}": v / mae["mace_omat0"] for m, v in mae.items()})
        rows.append(row)
    return rows


# ------------------------------------------------------------------- structures
def read_frames(paths: list[str]) -> dict:
    """The arrays of the Frames files that the census needs (positions are not read)."""
    import h5py

    parts = {"sid": [], "source": [], "natoms": [], "numbers": [], "force_norm": [], "cell": []}
    for path in paths:
        with h5py.File(path, "r") as h:
            parts["sid"].append(h["sid"].asstr()[:])
            parts["source"].append(h["source"].asstr()[:])
            parts["natoms"].append(np.diff(h["atom_ptr"][:]))
            parts["numbers"].append(h["numbers"][:])
            parts["force_norm"].append(np.linalg.norm(h["forces"][:], axis=1))
            parts["cell"].append(h["cell"][:])
    return {k: np.concatenate(v) for k, v in parts.items()}


def kpoints(cells: np.ndarray, kspacing: float = KSPACING) -> np.ndarray:
    """k-points of the mesh VASP generates for each cell at ``kspacing``, before symmetry.
    The rows of a cell are its lattice vectors, so the columns of 2 pi times its inverse
    are the reciprocal vectors."""
    b = 2.0 * np.pi * np.linalg.norm(np.linalg.inv(cells), axis=1)
    return np.prod(np.maximum(1, np.ceil(b / kspacing - 1e-9)), axis=1).astype(np.int64)


def structure_tables(frames: dict, ids: dict[str, list[str]], kspacing: float) -> dict[str, list[dict]]:
    """Per subset: atoms, cell sizes, force magnitudes, elements and the relabelling proxy."""
    from ase.data import chemical_symbols

    index = {s: i for i, s in enumerate(frames["sid"])}
    k_all = kpoints(frames["cell"], kspacing)
    atoms, cells, forces, elements, cost, by_source = [], [], [], [], [], {}
    for label, sids in ids.items():
        missing = [s for s in sids if s not in index]
        if missing:
            if len(missing) < len(sids):
                raise ValueError(f"{label}: {len(missing):,} of its structures are not in the frames")
            continue  # this subset's structures were not given
        rows = np.fromiter((index[s] for s in sids), dtype=np.int64, count=len(sids))
        n, k = frames["natoms"][rows], k_all[rows]
        mine = np.zeros(len(frames["natoms"]), dtype=bool)
        mine[rows] = True
        of_atoms = np.repeat(mine, frames["natoms"])
        norm = frames["force_norm"][of_atoms]
        by_source[label] = {s: int(n[frames["source"][rows] == s].sum()) for s in SOURCES}
        atoms.append(
            {
                "subset": label,
                "structures": len(rows),
                "atoms": int(n.sum()),
                "atoms_per_structure_mean": float(n.mean()),
                "atoms_per_structure_median": float(np.median(n)),
                "atoms_per_structure_p90": float(np.percentile(n, 90)),
            }
        )
        low = 0
        for high in (*CELL_BINS, None):
            sel = (n > low) & (n <= high) if high is not None else n > low
            cells.append(
                {
                    "subset": label,
                    "atoms_from": low + 1,
                    "atoms_to": high,
                    "structure_share": float(sel.mean()),
                    "atom_share": float(n[sel].sum() / n.sum()),
                }
            )
            low = high if high is not None else low
        forces.append(
            {
                "subset": label,
                "force_norm_mean_eV_per_A": float(norm.mean()),
                "force_norm_median_eV_per_A": float(np.median(norm)),
                **{f"share_above_{t:g}_eV_per_A": float((norm > t).mean()) for t in FORCE_ABOVE},
            }
        )
        z = np.bincount(frames["numbers"][of_atoms], minlength=len(chemical_symbols))
        elements += [
            {
                "subset": label,
                "element": chemical_symbols[i],
                "Z": i,
                "atoms": int(c),
                "atom_share": c / n.sum(),
            }
            for i, c in enumerate(z)
            if c
        ]
        cost.append(
            {
                "subset": label,
                "calculations": len(rows),
                "kpoints": int(k.sum()),
                "kpoints_per_structure_mean": float(k.mean()),
                **{
                    name: float((k.astype(float) ** a * n.astype(float) ** b).sum()) for name, a, b in REGIMES
                },
            }
        )
    seeds = [c for c in cost if c["subset"] in SEEDS]
    if seeds:
        for c in cost:
            for key in ("calculations", "kpoints", *(name for name, _, _ in REGIMES)):
                c[f"{key}_relative_to_random"] = c[key] / np.mean([s[key] for s in seeds])
        for a in atoms:
            a["force_labels_relative_to_random"] = a["atoms"] / np.mean(
                [x["atoms"] for x in atoms if x["subset"] in SEEDS]
            )
    return {
        "atoms": atoms,
        "cells": cells,
        "forces": forces,
        "elements": elements,
        "relabel_cost": cost,
        "atoms_by_source": by_source,
    }


# ------------------------------------------------------------------------ output
def _write_csv(rows: list[dict], path: Path) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--ids",
        action="append",
        metavar="LABEL=PATH",
        help=f"an id list; default: the six lists of the authors' archive in {LISTS_DIR}",
    )
    p.add_argument("--frames", action="append", default=[], help="Frames file(s) holding the structures")
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="results/subsets")
    p.add_argument("--population", type=int, default=POPULATION, help="frames the subsets were drawn from")
    p.add_argument("--kspacing", type=float, default=KSPACING, help="1/A, for the k-point meshes")


def run(args: argparse.Namespace) -> None:
    given = (
        dict(x.split("=", 1) for x in args.ids) if args.ids else {k: LISTS_DIR / v for k, v in LISTS.items()}
    )
    ids = {label: read_ids(path) for label, path in given.items()}
    for label, sids in ids.items():
        if len(set(sids)) != len(sids):
            raise ValueError(f"{label}: duplicate ids")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = census(ids)
    tables = structure_tables(read_frames(args.frames), ids, args.kspacing) if args.frames else {}
    for row in rows:
        row.update(next((a for a in tables.get("atoms", []) if a["subset"] == row["subset"]), {}))
    _write_csv(rows, out / "census.csv")
    _write_csv(sources(ids, tables.get("atoms_by_source")), out / "sources.csv")
    _write_csv(overlap(ids, args.population), out / "overlap.csv")
    _write_csv(redundancy_by_source(Path(args.results)), out / "redundancy_by_source.csv")
    for name in ("cells", "forces", "elements", "relabel_cost"):
        if tables.get(name):
            _write_csv(tables[name], out / f"{name}.csv")
    for row in rows:
        print(
            f"{row['subset']}: {row['structures']:,} structures"
            + (f", {row['atoms']:,} atoms" if "atoms" in row else "")
            + f", {row['parents']:,} parents, {row['steps_per_epoch']} steps per epoch"
        )
