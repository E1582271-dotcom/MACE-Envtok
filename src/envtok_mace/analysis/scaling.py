"""How the MatCalc-Bench metrics change with the amount of randomly chosen training data.

Besides the 6.5-million-atom subsets, the paper's authors trained MACE on smaller
random subsets of OMat24 (about 0.92 and 1.8 million atoms, four seeds each) and
published the MatCalc-Bench outputs of every model. Scored here with the functions
of ``bench/matcalc.py``, so that every metric is defined as in
``results/matcalc/matcalc_summary.json``, they give a curve from 0.92 to 6.5 million
random atoms, next to which the EnvTok and DIRECT subsets, this work and the
full-data MACE-OMAT-0 can be placed. The sizes are the authors' rounded figures.

Outputs: ``data_scaling.csv`` (one row per model) and ``data_scaling_summary.csv``
(mean and standard deviation over the four seeds at each random size).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from ..bench.matcalc import summary
from .results_io import SEEDS, read_json

# folder under the archive -> (structures, atoms) of each random subset, as the authors give them
RANDOM_SIZES = {
    "degradation/rdm_50k": (50_000, 920_000),
    "degradation/rdm_101k": (101_000, 1_800_000),
    "6.5M-atoms/rdm": (356_000, 6_500_000),
}
SELECTED = {  # folder -> (selection, structures, atoms)
    "6.5M-atoms/EnvTok": ("envtok", 795_721, 6_566_253),
    "6.5M-atoms/DIRECT": ("direct", 458_754, 6_532_238),
    "6.5M-atoms/MACE-OMAT-0": ("full", None, None),
}
LABELS = {
    "envtok": "authors_envtok",
    "direct": "authors_direct",
    "full": "mace_omat0",
}  # as in the other tables
# metric -> (quantity of bench.matcalc, statistic, factor)
METRICS = {
    "eform_mae_meV_per_atom": ("eform", "mean", 1e3),
    "kvrh_median_signed_pct": ("kvrh", "median", 1.0),
    "gvrh_median_signed_pct": ("gvrh", "median", 1.0),
    "kvrh_median_abs_pct": ("kvrh_abs", "median", 1.0),
    "gvrh_median_abs_pct": ("gvrh_abs", "median", 1.0),
    "cv_median_abs_pct": ("cv_abs", "median", 1.0),
    "softening_median_pct": ("softening", "median", 1.0),
}


def _metrics(quantities: dict, label: str) -> dict:
    row = {name: scale * quantities[q]["models"][label][stat] for name, (q, stat, scale) in METRICS.items()}
    row["n_eform"] = quantities["eform"]["models"][label]["n"]
    return row


def rows_from_archive(archive: Path, results: Path) -> list[dict]:
    """One row per model: the random subsets of three sizes, the two selected subsets, the
    full-data model, and this work (from the summary in ``results/``)."""
    rows = []
    for folder, (structures, atoms) in RANDOM_SIZES.items():
        q = summary([str(archive / folder / f"seed_{i}") for i in range(1, 5)], list(SEEDS))["quantities"]
        for seed in SEEDS:
            rows.append(
                {
                    "label": f"{seed}_{atoms / 1e6:g}M",
                    "selection": "random",
                    "training_structures": structures,
                    "training_atoms": atoms,
                    "seed": seed,
                    **_metrics(q, seed),
                }
            )
    for folder, (selection, structures, atoms) in SELECTED.items():
        q = summary([str(archive / folder)], [selection])["quantities"]
        rows.append(
            {
                "label": LABELS[selection],
                "selection": selection,
                "training_structures": structures,
                "training_atoms": atoms,
                "seed": None,
                **_metrics(q, selection),
            }
        )
    ours = read_json(results / "matcalc/matcalc_summary.json")["quantities"]
    rows.append(
        {
            "label": "ours",
            "selection": "envtok_this_work",
            "training_structures": 795_721,
            "training_atoms": 6_566_253,
            "seed": None,
            **_metrics(ours, "ours"),
        }
    )
    return rows


def seed_statistics(rows: list[dict]) -> list[dict]:
    """Mean and standard deviation over the seeds at each random size, and whether a
    smaller size already lies within one standard deviation of the largest."""
    sizes = sorted({r["training_atoms"] for r in rows if r["selection"] == "random"})
    out = []
    for metric in METRICS:
        per = {
            a: [r[metric] for r in rows if r["selection"] == "random" and r["training_atoms"] == a]
            for a in sizes
        }
        top_mean, top_sd = np.mean(per[sizes[-1]]), np.std(per[sizes[-1]], ddof=1)
        for a in sizes:
            mean, sd = float(np.mean(per[a])), float(np.std(per[a], ddof=1))
            out.append(
                {
                    "metric": metric,
                    "training_atoms": a,
                    "n_seeds": len(per[a]),
                    "mean": mean,
                    "sd": sd,
                    "difference_from_largest": mean - float(top_mean),
                    "within_one_sd_of_largest": abs(mean - top_mean) <= max(sd, top_sd),
                }
            )
    return out


def _write_csv(rows: list[dict], path: Path) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--archive", required=True, help="the authors' benchmarks/matcalc folder (6.5M-atoms and degradation)"
    )
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="results/matcalc")


def run(args: argparse.Namespace) -> None:
    rows = rows_from_archive(Path(args.archive), Path(args.results))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(rows, out / "data_scaling.csv")
    stats = seed_statistics(rows)
    _write_csv(stats, out / "data_scaling_summary.csv")
    for s in stats:
        if s["metric"] == "eform_mae_meV_per_atom":
            size = f"{s['training_atoms'] / 1e6:g}M"
            print(f"random, {size} atoms: formation-energy MAE {s['mean']:.1f} +/- {s['sd']:.1f} meV/atom")
