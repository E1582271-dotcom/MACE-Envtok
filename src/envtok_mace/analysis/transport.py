"""Li-ion transport from the diffusion runs, with an error on every number.

``bench/diffusion.py`` writes one diffusivity per run, with an error from four blocks
of the trajectory, and fits an unweighted Arrhenius line per run label and structure
(``diffusion_summary.json``; a replica has its own label, so its own line). This
module redoes the analysis from ``results/diffusion/diffusion_runs.csv``:

- Error of a run. The block error is too small: it misses the correlation between
  blocks of one trajectory. He, Zhu, Epstein and Mo (npj Comput. Mater. 4, 18, 2018,
  Eqs. 8 and 9) relate the relative standard deviation of D to the total mean squared
  displacement, RSD = 3.43 / sqrt(N_eff) + 0.04 with N_eff = max TMSD / a^2: TMSD is
  the number of mobile ions times their MSD averaged over time origins, its maximum
  is taken over the whole curve against lag, and a is the distance between
  neighbouring sites of the mobile ion. A record written before the runner kept that
  maximum (``msd_max_A2``) has only the MSD at the end of the fit window, a lag of
  half the run. Unless every usable run of the table has the maximum, the value at
  the end of the fit window stands in for it in all of them, which makes N_eff
  smaller and the errors larger than those of He et al.; ``total_msd_from`` says
  which of the two a table rests on.
- Replicas. Runs with other initial velocities (labels ending ``_s1``, ``_s2``, ...)
  are pooled: D is their geometric mean, and its error the larger of the estimate
  above for their summed TMSD and, from three replicas on, the standard error of
  their scatter. Two replicas with one seed are the same run twice and are refused.
  A replica that is flagged or failed is left out and the others are pooled, so a
  combination can rest on fewer runs than were made (``n_usable`` below
  ``n_replicas``).
- Fit. ln D against 1/kT is weighted by those errors; the parameter covariance gives
  the error of the activation energy and of D extrapolated to 300 K, hence the
  one-sigma range of the Nernst-Einstein conductivity (Haven ratio 1, as before).
- Comparison. A fit is compared with an AIMD activation energy only over the
  temperatures inside the window of that AIMD study, and where the study lists its
  diffusivities (``literature_aimd_D.csv``) the diffusivities are compared directly,
  at the same temperature, for the Materials Project cell and for the cell of the
  AIMD run (structures ending ``_aimdcell``, see ``bench/diffusion.py``).

Outputs, next to the inputs: ``transport_runs.csv``, ``transport_fits.csv``,
``transport_windows.csv``, ``transport_vs_aimd_D.csv``, ``transport_aimd_fits.csv``
(the AIMD diffusivities fitted by the same code) and ``transport_checks.json``: the
chi-square of all fits summed, and what the maximum of the MSD curve changes in the
runs that record it. Those runs are the ones of the table, or the records of a run
directory given with ``--rescored`` (see ``envtok-mace diffusion --rescore``), which
must then hold such records. Without ``--rescored``, a table none of whose runs
records the maximum keeps the last such measurement.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from ..bench.diffusion import (
    AIMD_CELL,
    KB_EV,
    ROOM_K,
    SAME_TEMPERATURE_K,
    arrhenius,
    conductivity_mS_cm,
    records,
)
from .results_io import read_csv

HOP_A = 3.0  # hop distance between Li sites assumed for N_eff
MIN_REPLICAS = 3  # replicas needed before their scatter can be the error of their mean
MIN_POINTS = 3  # temperatures needed for a fit
CHECKS = "transport_checks.json"
# the Li MSD a total displacement is taken from: its name in the tables -> the field of a run
TOTAL_MSD = {"curve_maximum": "msd_max_A2", "fit_window_end": "msd_end_A2"}
ALIASES = {"direct": "authors_direct"}  # run labels -> the model names of the other tables
_REPLICA = re.compile(r"_s\d+$")


# ----------------------------------------------------------------------- errors
def he_relative_error(total_msd_A2: float, hop_A: float = HOP_A) -> float:
    """Relative standard deviation of a diffusivity from its total mean squared displacement."""
    return 3.43 / np.sqrt(total_msd_A2 / hop_A**2) + 0.04


def is_replica(label: str) -> bool:
    """Whether a run label is a replica with other initial velocities (``x_s1``, ``x_s2``)
    and not the first run of its model."""
    return bool(_REPLICA.search(label))


def base_model(label: str) -> str:
    """The model of a run label: replicas ``x_s1``, ``x_s2`` belong to ``x``."""
    label = _REPLICA.sub("", label)
    return ALIASES.get(label, label)


def is_usable(r: dict) -> bool:
    """Whether a run of ``diffusion_runs.csv`` enters a fit: it finished, Li diffused and the
    framework did not flow."""
    return not r.get("error") and r["diffusive"] == "True" and r["framework_flows"] == "False"


def total_msd_source(rows: list[dict]) -> str:
    """The MSD the errors of a table rest on: the maximum of the curve when every usable
    run records it, else the value at the end of the fit window for all of them, so that
    the errors of two models never rest on different footings."""
    usable = [r for r in rows if is_usable(r)]
    return "curve_maximum" if usable and all(r.get("msd_max_A2") for r in usable) else "fit_window_end"


def _refuse_repeated_seeds(runs: list[dict], material: str, temperature: float) -> None:
    """Replicas must differ in their initial velocities; a record without a seed has seed 0."""
    by_seed: dict[int, list[str]] = {}
    for r in runs:
        by_seed.setdefault(int(r.get("seed") or 0), []).append(r["model"])
    for seed, labels in by_seed.items():
        if len(labels) > 1:
            raise ValueError(
                f"{material} at {temperature:g} K: the runs {', '.join(labels)} share the seed {seed}, "
                "so they are one run and not replicas"
            )


def _refuse_other_cells(runs: list[dict], material: str, temperature: float) -> None:
    """Replicas are runs of one cell: the pooled row takes its ions and volume from the first."""
    cells = {(int(r["n_mobile"]), float(r["volume_A3"])) for r in runs}
    if len(cells) > 1:
        raise ValueError(
            f"{material} at {temperature:g} K: the runs {', '.join(r['model'] for r in runs)} are of "
            f"{len(cells)} cells (mobile ions, volume in A^3: {sorted(cells)}), so they are not replicas"
        )


def pool_runs(rows: list[dict], hop_A: float = HOP_A, total_msd_from: str | None = None) -> list[dict]:
    """One row per model, material and temperature, pooled over velocity replicas.
    ``total_msd_from`` names the MSD of the He et al. estimate (a key of TOTAL_MSD);
    by default it is the one every usable run of ``rows`` can give."""
    total_msd_from = total_msd_from or total_msd_source(rows)
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((base_model(r["model"]), r["id"], float(r["temperature_K"])), []).append(r)
    out = []
    for (model, material, temperature), runs in sorted(groups.items()):
        good = [r for r in runs if is_usable(r)]
        _refuse_repeated_seeds(good, material, temperature)
        _refuse_other_cells(good, material, temperature)
        row = {
            "model": model,
            "id": material,
            "temperature_K": temperature,
            "n_replicas": len(runs),
            "n_usable": len(good),
            "usable": bool(good),
            "pressure_GPa": float(runs[0]["pressure_GPa"]) if runs[0].get("pressure_GPa") else None,
            "framework_msd_max_A2": max(
                (float(r["framework_msd_end_A2"]) for r in runs if not r.get("error")), default=None
            ),
        }
        if good:
            d = np.array([float(r["D_cm2_s"]) for r in good])
            total = sum(int(r["n_mobile"]) * float(r[TOTAL_MSD[total_msd_from]]) for r in good)
            he = he_relative_error(total, hop_A)
            block = float(
                np.sqrt(np.mean([(float(r["D_err_cm2_s"]) / float(r["D_cm2_s"])) ** 2 for r in good]))
            )
            scatter = float(np.log(d).std(ddof=1) / np.sqrt(len(d))) if len(d) >= MIN_REPLICAS else None
            from_replicas = scatter is not None and scatter > he
            row.update(
                D_cm2_s=float(np.exp(np.log(d).mean())),
                total_msd_A2=total,
                total_msd_from=total_msd_from,
                msd_end_min_A2=min(float(r["msd_end_A2"]) for r in good),
                rel_err_block=block / np.sqrt(len(d)),
                rel_err_he=he,
                rel_err_replicas=scatter,
                rel_err=scatter if from_replicas else he,
                rel_err_from="replicas" if from_replicas else "total_msd",
                n_mobile=int(good[0]["n_mobile"]),
                volume_A3=float(good[0]["volume_A3"]),
            )
        out.append(row)
    return out


# -------------------------------------------------------------------------- fit
def weighted_fit(temperatures_K, d_cm2_s, rel_err, at_K: float = ROOM_K) -> dict:
    """ln D = ln D0 - Ea / kT by least squares weighted with the errors of ln D, which are
    taken as real errors: the covariance is not rescaled, and the reduced chi-square
    says whether they describe the scatter. D at ``at_K`` comes with its own error."""
    x = 1.0 / (KB_EV * np.asarray(temperatures_K, dtype=float))
    y = np.log(np.asarray(d_cm2_s, dtype=float))
    w = 1.0 / np.asarray(rel_err, dtype=float) ** 2
    a = np.vstack([x, np.ones_like(x)]).T
    cov = np.linalg.inv(a.T @ (w[:, None] * a))
    slope, intercept = cov @ (a.T @ (w * y))
    at = np.array([1.0 / (KB_EV * at_K), 1.0])
    dof = len(x) - 2
    return {
        "Ea_eV": float(-slope),
        "Ea_err_eV": float(np.sqrt(cov[0, 0])),
        "chi2_reduced": float((w * (y - a @ (slope, intercept)) ** 2).sum() / dof) if dof > 0 else None,
        "lnD_at": float(at @ (slope, intercept)),
        "lnD_at_err": float(np.sqrt(at @ cov @ at)),
    }


def fits(pooled: list[dict]) -> list[dict]:
    """One row per model and material: the weighted fit, and next to it the unweighted
    line through the same pooled diffusivities. Where every temperature is one run, that
    line is the fit ``bench/diffusion.py`` writes for the run label (the fits published
    in v1.1.0); where replicas are pooled it is not, and the fit of each run label stays
    in ``diffusion_summary.json``."""
    out = []
    for model, material in dict.fromkeys((r["model"], r["id"]) for r in pooled):
        mine = [r for r in pooled if (r["model"], r["id"]) == (model, material) and r["usable"]]
        row = {
            "model": model,
            "id": material,
            "n_temperatures": len(mine),
            "temperatures_fitted_K": " ".join(f"{r['temperature_K']:g}" for r in mine),
        }
        if len(mine) >= MIN_POINTS:
            t = [r["temperature_K"] for r in mine]
            d = [r["D_cm2_s"] for r in mine]
            plain = arrhenius(t, d)
            fit = weighted_fit(t, d, [r["rel_err"] for r in mine])
            sigma = conductivity_mS_cm(
                mine[0]["n_mobile"], mine[0]["volume_A3"], np.exp(fit["lnD_at"]), ROOM_K
            )
            row.update(
                Ea_unweighted_eV=plain["Ea_eV"],
                Ea_unweighted_err_eV=plain["Ea_err_eV"],
                Ea_eV=fit["Ea_eV"],
                Ea_err_eV=fit["Ea_err_eV"],
                chi2_reduced=fit["chi2_reduced"],
                D300_cm2_s=float(np.exp(fit["lnD_at"])),
                sigma300_mS_cm=sigma,
                sigma300_low_mS_cm=sigma * float(np.exp(-fit["lnD_at_err"])),
                sigma300_high_mS_cm=sigma * float(np.exp(fit["lnD_at_err"])),
                sigma300_factor=float(np.exp(fit["lnD_at_err"])),
            )
        out.append(row)
    return out


# ------------------------------------------------------------------- comparison
def windows(pooled: list[dict], literature: list[dict]) -> list[dict]:
    """Each model fitted over the temperatures inside the window of an AIMD study, or over
    all its temperatures where the window of the study is not recorded."""
    out = []
    for ref in literature:
        if not ref.get("Ea_eV"):
            continue
        known = bool(ref.get("t_min_K"))
        low, high = (float(ref["t_min_K"]), float(ref["t_max_K"])) if known else (0.0, np.inf)
        for model in dict.fromkeys(r["model"] for r in pooled):
            mine = [
                r
                for r in pooled
                if r["model"] == model
                and r["id"] == ref["id"]
                and r["usable"]
                and low <= r["temperature_K"] <= high
            ]
            row = {
                "id": ref["id"],
                "source": ref["source"],
                "comparable": ref["comparable"],
                "window_K": f"{low:g}-{high:g}" if known else "not recorded",
                "Ea_aimd_eV": float(ref["Ea_eV"]),
                "Ea_aimd_err_eV": float(ref["Ea_err_eV"]) if ref["Ea_err_eV"] else None,
                "model": model,
                "temperatures_fitted_K": " ".join(f"{r['temperature_K']:g}" for r in mine),
            }
            if len(mine) >= MIN_POINTS:
                fit = weighted_fit(
                    [r["temperature_K"] for r in mine],
                    [r["D_cm2_s"] for r in mine],
                    [r["rel_err"] for r in mine],
                )
                both = np.hypot(fit["Ea_err_eV"], row["Ea_aimd_err_eV"] or 0.0)
                row.update(
                    Ea_eV=fit["Ea_eV"],
                    Ea_err_eV=fit["Ea_err_eV"],
                    difference_eV=fit["Ea_eV"] - row["Ea_aimd_eV"],
                    difference_in_sigma=(fit["Ea_eV"] - row["Ea_aimd_eV"]) / both,
                )
            out.append(row)
    return out


def pool_aimd(table: list[dict]) -> list[dict]:
    """AIMD diffusivities per material and temperature: the geometric mean of the runs,
    with the larger of their scatter and their own stated errors."""
    out = []
    for material, temperature in dict.fromkeys((r["id"], float(r["T_K"])) for r in table):
        runs = [r for r in table if (r["id"], float(r["T_K"])) == (material, temperature)]
        d = np.array([float(r["D_cm2_s"]) for r in runs])
        stated = float(np.sqrt(np.mean([float(r["D_rel_err"]) ** 2 for r in runs]) / len(runs)))
        scatter = float(np.log(d).std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0
        out.append(
            {
                "id": material,
                "T_K": temperature,
                "n_runs": len(runs),
                "D_cm2_s": float(np.exp(np.log(d).mean())),
                "rel_err": max(stated, scatter),
                "source": runs[0]["source"],
            }
        )
    return out


def against_aimd(pooled: list[dict], aimd: list[dict]) -> list[dict]:
    """Model diffusivity over AIMD diffusivity at the temperatures of the AIMD runs: in the
    cell of the AIMD run, where it was simulated, and in the Materials Project cell, where
    the model's weighted fit over the AIMD temperature range is read at that temperature."""
    out = []
    for material in dict.fromkeys(a["id"] for a in aimd):
        refs = [a for a in aimd if a["id"] == material]
        low, high = min(a["T_K"] for a in refs), max(a["T_K"] for a in refs)
        for model in dict.fromkeys(r["model"] for r in pooled):
            runs = {
                cell: [r for r in pooled if r["model"] == model and r["id"] == name and r["usable"]]
                for cell, name in (("aimd", material + AIMD_CELL), ("materials_project", material))
            }
            # the nominal temperatures of the Materials Project runs sit a few kelvin off
            inside = [r for r in runs["materials_project"] if low - 5 <= r["temperature_K"] <= high + 5]
            for ref in refs:
                same = [r for r in runs["aimd"] if abs(r["temperature_K"] - ref["T_K"]) <= SAME_TEMPERATURE_K]
                estimates = {}
                if same:
                    estimates["aimd"] = (np.log(same[0]["D_cm2_s"]), same[0]["rel_err"])
                if len(inside) >= MIN_POINTS:
                    fit = weighted_fit(
                        [r["temperature_K"] for r in inside],
                        [r["D_cm2_s"] for r in inside],
                        [r["rel_err"] for r in inside],
                        at_K=ref["T_K"],
                    )
                    estimates["materials_project"] = (fit["lnD_at"], fit["lnD_at_err"])
                for cell, (ln_d, err) in estimates.items():
                    both = np.hypot(err, ref["rel_err"])
                    ratio = float(np.exp(ln_d)) / ref["D_cm2_s"]
                    out.append(
                        {
                            "id": material,
                            "model": model,
                            "cell": cell,
                            "T_K": ref["T_K"],
                            "D_cm2_s": float(np.exp(ln_d)),
                            "rel_err": float(err),
                            "D_aimd_cm2_s": ref["D_cm2_s"],
                            "rel_err_aimd": ref["rel_err"],
                            "ratio": ratio,
                            "ratio_low": ratio * float(np.exp(-both)),
                            "ratio_high": ratio * float(np.exp(both)),
                        }
                    )
    return out


def aimd_fits(aimd: list[dict]) -> list[dict]:
    """The AIMD diffusivities fitted by the same weighted line as the models, as a check
    of the activation energy the study reports."""
    out = []
    for material in dict.fromkeys(a["id"] for a in aimd):
        refs = [a for a in aimd if a["id"] == material]
        if len(refs) >= MIN_POINTS:
            fit = weighted_fit(
                [a["T_K"] for a in refs], [a["D_cm2_s"] for a in refs], [a["rel_err"] for a in refs]
            )
            out.append(
                {
                    "id": material,
                    "source": refs[0]["source"],
                    "temperatures_fitted_K": " ".join(f"{a['T_K']:g}" for a in refs),
                    "Ea_eV": fit["Ea_eV"],
                    "Ea_err_eV": fit["Ea_err_eV"],
                    "chi2_reduced": fit["chi2_reduced"],
                }
            )
    return out


# ----------------------------------------------------------------------- checks
def chi_square(fitted: list[dict]) -> dict:
    """The chi-square of all fits summed, with their degrees of freedom. The two are about
    equal when the errors describe the scatter of the points about their lines; a sum far
    below the degrees of freedom says the errors are too large."""
    done = [f for f in fitted if f.get("chi2_reduced") is not None]
    dof = [f["n_temperatures"] - 2 for f in done]
    return {
        "n_fits": len(done),
        "chi2": float(sum(f["chi2_reduced"] * n for f, n in zip(done, dof))),
        "dof": sum(dof),
    }


def _spread(values) -> dict:
    return {"median": float(np.median(values)), "min": float(np.min(values)), "max": float(np.max(values))}


def records_both_ways(rows: list[dict]) -> list[dict]:
    """The usable runs that record the maximum of the MSD curve next to its value at the
    end of the fit window."""
    return [r for r in rows if is_usable(r) and r.get("msd_max_A2")]


def curve_maximum_check(table: list[dict], runs: list[dict], hop_A: float = HOP_A) -> dict:
    """What the maximum of the MSD curve changes in ``runs``, which record it next to the
    MSD at the end of the fit window: the ratio of the two, run by run; the He et al.
    error from each, for the diffusivities those runs are pooled into (one per model,
    material and temperature, so the medians are not those of single runs); and the
    chi-square of the fits of those runs alone with each error. The runs may be records
    scored again from their trajectories, so the check begins with how far their D and
    MSD, rounded to the six digits of ``table``, are from its rows."""
    stored = {(r["model"], r["id"], float(r["temperature_K"])): r for r in table}
    deviation = dict.fromkeys(("D_cm2_s", "msd_end_A2"), 0.0)
    for r in runs:
        row = stored.get((r["model"], r["id"], float(r["temperature_K"])))
        if row is None:
            raise ValueError(f"{r['model']} {r['id']} at {r['temperature_K']} K: no such run in the table")
        for key in deviation:
            deviation[key] = max(deviation[key], abs(float(f"{float(r[key]):.6g}") / float(row[key]) - 1.0))
    end, top = (pool_runs(runs, hop_A, source) for source in ("fit_window_end", "curve_maximum"))
    he_end, he_top = (np.array([r["rel_err_he"] for r in pooled]) for pooled in (end, top))
    return {
        "n_runs": len(runs),
        "models": sorted({base_model(r["model"]) for r in runs}),
        "largest_relative_deviation_from_table": deviation,
        "msd_max_over_msd_end": _spread([float(r["msd_max_A2"]) / float(r["msd_end_A2"]) for r in runs]),
        "rel_err_fit_window_end_median": float(np.median(he_end)),
        "rel_err_curve_maximum_median": float(np.median(he_top)),
        "rel_err_curve_maximum_over_fit_window_end": _spread(he_top / he_end),
        "fits_fit_window_end": chi_square(fits(end)),
        "fits_curve_maximum": chi_square(fits(top)),
    }


def _six_digits(value):
    """``value`` with its floats rounded as in the tables."""
    if isinstance(value, dict):
        return {k: _six_digits(v) for k, v in value.items()}
    return float(f"{value:.6g}") if isinstance(value, float) else value


# ------------------------------------------------------------------------ output
def _write_csv(rows: list[dict], path: Path) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--results", default="results")
    p.add_argument("--hop-A", type=float, default=HOP_A, help="hop distance for the He et al. error")
    p.add_argument("--out", default=None, help="default: <results>/diffusion")
    p.add_argument(
        "--rescored",
        default=None,
        metavar="RUN_DIR",
        help="a run directory whose records `envtok-mace diffusion --rescore` has rewritten: measure on "
        "them what the maximum of the MSD curve changes, an error when none of them records it (default: "
        "on the runs of the table that have it, else the last measurement is kept)",
    )


def run(args: argparse.Namespace) -> None:
    src = Path(args.results) / "diffusion"
    out = Path(args.out) if args.out else src
    out.mkdir(parents=True, exist_ok=True)
    rows = read_csv(src / "diffusion_runs.csv")
    pooled = pool_runs(rows, args.hop_A)
    aimd = pool_aimd(read_csv(src / "literature_aimd_D.csv"))
    fitted = fits(pooled)
    checks = {"hop_A": args.hop_A, "total_msd_from": total_msd_source(rows), "fits": chi_square(fitted)}
    measured = records_both_ways(
        [{k: str(v) for k, v in rec.items()} for _, rec in records(Path(args.rescored))]
        if args.rescored
        else rows
    )
    if args.rescored and not measured:
        raise ValueError(
            f"no usable record under {args.rescored} has msd_max_A2; run `envtok-mace diffusion --rescore` "
            "on it first"
        )
    kept = json.loads((out / CHECKS).read_text()) if (out / CHECKS).exists() else {}
    if measured:
        checks["curve_maximum"] = curve_maximum_check(rows, measured, args.hop_A)
    elif kept.get("hop_A") == args.hop_A and "curve_maximum" in kept:
        checks["curve_maximum"] = kept["curve_maximum"]
    (out / CHECKS).write_text(json.dumps(_six_digits(checks), indent=1) + "\n")
    _write_csv(pooled, out / "transport_runs.csv")
    _write_csv(fitted, out / "transport_fits.csv")
    _write_csv(windows(pooled, read_csv(src / "literature_aimd.csv")), out / "transport_windows.csv")
    _write_csv(against_aimd(pooled, aimd), out / "transport_vs_aimd_D.csv")
    _write_csv(aimd_fits(aimd), out / "transport_aimd_fits.csv")
    for f in fitted:
        if "Ea_eV" in f:
            print(
                f"{f['model']} {f['id']}: Ea {f['Ea_eV']:.3f} +/- {f['Ea_err_eV']:.3f} eV, "
                f"sigma(300 K) {f['sigma300_mS_cm']:.3g} mS/cm (x/ {f['sigma300_factor']:.2f})"
            )
