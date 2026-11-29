"""The tables of the Li-ion transport section of docs/RESULTS.md, written from results/diffusion.

    envtok-mace transport-tables            print the tables
    envtok-mace transport-tables --write    replace them in docs/RESULTS.md

``envtok-mace transport`` writes the five ``transport_*.csv`` files and
``transport_checks.json``; this command turns them, ``diffusion_runs.csv`` and the two
literature tables into the Markdown between the two markers of the document, so that no
number of that section is typed by hand. Every table names the file and the columns it
is read from.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..bench.diffusion import AIMD_CELL, FIT, FRAMEWORK_MSD_A2, SAME_TEMPERATURE_K
from .transport import MIN_REPLICAS, base_model, is_usable

BEGIN, END = "<!-- transport tables: begin -->", "<!-- transport tables: end -->"
ORDER = ("ours", "authors_envtok", "authors_direct", "rdm1", "rdm2", "rdm3", "rdm4", "mace_omat0")
NAME = {
    "ours": "**This work**",
    "authors_envtok": "Authors, EnvTok",
    "authors_direct": "Authors, DIRECT",
    "rdm1": "Authors, random 1",
    "rdm2": "Authors, random 2",
    "rdm3": "Authors, random 3",
    "rdm4": "Authors, random 4",
    "mace_omat0": "MACE-OMAT-0",
}
MATERIALS = (
    ("LGPS", "Li10GeP2S12"),
    ("Li7P3S11", "Li7P3S11"),
    ("beta-Li3PS4", "β-Li3PS4"),
    ("Li6PS5Cl", "Li6PS5Cl"),
    ("Li3InCl6", "Li3InCl6"),
)
LABEL = dict(MATERIALS)
STRAINED = "beta-Li3PS4"  # the structure that was also run in the cells of the AIMD runs
CELL = STRAINED + AIMD_CELL
DASH = "—"
TOTAL_MSD = {  # total_msd_from of transport_runs.csv, in words
    "fit_window_end": f"its value at the end of the fit window, a lag of {100 * FIT[1]:.0f} % of the run",
    "curve_maximum": "its maximum over the curve against lag",
}


def _read(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _two_digits(x: str) -> str:
    v = float(x)
    if v >= 100:
        return f"{round(v, -1):.0f}"
    if v >= 10:
        return f"{v:.0f}"
    if v >= 1:
        return f"{v:.1f}"
    return f"{v:.2g}"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|---|" + "---|" * (len(header) - 1)]
    return lines + ["| " + " | ".join(r) + " |" for r in rows] + [""]


def _fit(fits: list[dict], model: str, structure: str) -> dict | None:
    return next((f for f in fits if f["model"] == model and f["id"] == structure and f["Ea_eV"]), None)


def _structure(name: str) -> str:
    if name.endswith(AIMD_CELL):
        return f"{LABEL[name.removesuffix(AIMD_CELL)]} in the AIMD cell"
    return LABEL.get(name, name)


def _below_one_hop(runs: list[dict], hop_A: float) -> list[dict]:
    """The usable combinations in which Li moved less than one hop distance."""
    return [r for r in runs if r["usable"] == "True" and float(r["msd_end_min_A2"]) < hop_A**2]


def _span(spread: dict) -> str:
    return f"{spread['median']:.2f} (median; range {spread['min']:.2f} to {spread['max']:.2f})"


def _curve_maximum(check: dict | None, n_pooled: int | None) -> tuple[str, list[list[str]]]:
    """What He et al. take, and what the runs that record both values give for the difference:
    a sentence, and the rows of the first table. The ratio of the two displacements is per
    run; the errors are those of the diffusivities the runs are pooled into, ``n_pooled`` of
    them where the runs are every usable run of the tables."""
    sentence = (
        " He et al. count the effective hops of a run from the maximum of its total mean squared "
        "displacement over the whole curve against lag"
    )
    if not check:
        return sentence + ".", []
    end, top = check["fits_fit_window_end"], check["fits_curve_maximum"]
    if (end["n_fits"], end["dof"]) != (top["n_fits"], top["dof"]):
        raise ValueError("transport_checks.json: the two sets of fits differ")
    models = "; ".join(NAME[m] for m in ORDER if m in check["models"])
    pooled = (
        f"the {n_pooled} diffusivities of the tables"
        if n_pooled
        else "one diffusivity per model, structure and temperature"
    )
    sentence += (
        f"; in the {check['n_runs']} usable runs whose trajectories were scored again ({models}) that "
        f"maximum is {_span(check['msd_max_over_msd_end'])} times the value at the end of the fit window. "
        f"With those runs pooled into {pooled}, the error from the maximum is "
        f"{_span(check['rel_err_curve_maximum_over_fit_window_end'])} times the error from the value at "
        "the end of the fit window (`transport_checks.json`)."
    )
    which = "from the value at the end of the fit window and from the maximum of the curve"
    rows = [
        [
            f"Median error of those {f'{n_pooled} ' if n_pooled else ''}pooled diffusivities, {which}",
            f"{100 * check['rel_err_fit_window_end_median']:.1f} % and "
            f"{100 * check['rel_err_curve_maximum_median']:.1f} %",
        ],
        [
            f"Summed χ² of the {end['n_fits']} fits of those runs alone over their degrees of freedom, "
            f"with the error {which}",
            f"{end['chi2']:.1f} / {end['dof']} and {top['chi2']:.1f} / {top['dof']}",
        ],
    ]
    return sentence, rows


def _runs_and_errors(raw: list[dict], runs: list[dict], fits: list[dict], checks: dict) -> list[str]:
    usable = [r for r in runs if r["usable"] == "True"]
    block = np.array([float(r["rel_err_block"]) for r in usable])
    he = np.array([float(r["rel_err_he"]) for r in usable])
    (source,) = {r["total_msd_from"] for r in usable}
    done = [f for f in fits if f["Ea_eV"]]
    chi2 = sum(float(f["chi2_reduced"]) * (int(f["n_temperatures"]) - 2) for f in done)
    summed = checks["fits"]
    if summed["n_fits"] != len(done) or abs(summed["chi2"] - chi2) > 1e-3 * chi2:
        raise ValueError("transport_checks.json is older than transport_fits.csv")
    check = checks.get("curve_maximum")
    # the check pools the runs it was made on: those are the diffusivities of the tables when
    # the tables rest on the maximum and the check has every usable run
    same_runs = check and source == "curve_maximum" and check["n_runs"] == sum(is_usable(r) for r in raw)
    sentence, both_ways = _curve_maximum(check, len(usable) if same_runs else None)
    ids = [i for i, _ in MATERIALS] + [CELL]  # the order of the other tables
    per_structure: dict[str, list] = {}
    for f in done:
        mine = per_structure.setdefault(f["id"], [0.0, 0])
        mine[0] += float(f["chi2_reduced"]) * (int(f["n_temperatures"]) - 2)
        mine[1] += int(f["n_temperatures"]) - 2
    rows = [
        ["Runs in `diffusion_runs.csv`", f"{len(raw)}"],
        ["Combinations of model, structure and temperature in `transport_runs.csv`", f"{len(runs)}"],
        ["Of these, usable in a fit", f"{len(usable)}"],
        [
            "Combinations with replicas of other initial velocities",
            f"{sum(int(r['n_replicas']) > 1 for r in runs)}",
        ],
        [
            f"Of these, with at least {MIN_REPLICAS} usable runs, whose scatter can then be the error",
            f"{sum(int(r['n_usable']) >= MIN_REPLICAS for r in runs if int(r['n_replicas']) > 1)}",
        ],
        [
            "Diffusivities whose error is the scatter of replicas",
            f"{sum(r['rel_err_from'] == 'replicas' for r in usable)}",
        ],
        [
            "Median error of a diffusivity from four blocks (`rel_err_block`)",
            f"{100 * np.median(block):.1f} %",
        ],
        [
            "Total mean squared displacement that the error after He et al. is taken from (`total_msd_from`)",
            TOTAL_MSD[source],
        ],
        [
            "Median error from the total mean squared displacement (`rel_err_he`)",
            f"{100 * np.median(he):.1f} %",
        ],
        ["Median ratio of the two, combination by combination", f"{np.median(he / block):.1f}"],
        ["Range of `rel_err_he`", f"{100 * he.min():.0f} to {100 * he.max():.0f} %"],
        [
            f"Usable combinations in which Li moved less than one hop distance (`msd_end_min_A2` below "
            f"a² = {checks['hop_A'] ** 2:g} Å²)",
            f"{len(_below_one_hop(runs, checks['hop_A']))}",
        ],
        [
            f"Summed χ² of the {summed['n_fits']} weighted fits over their degrees of freedom "
            "(`transport_checks.json`)",
            f"{summed['chi2']:.1f} / {summed['dof']}",
        ],
        [
            "The same per structure, over the fits of all models (`chi2_reduced` and `n_temperatures` of "
            "`transport_fits.csv`)",
            "; ".join(
                f"{LABEL.get(i, f'{LABEL[STRAINED]} in the AIMD cells' if i == CELL else i)}: "
                f"{per_structure[i][0]:.1f} / {per_structure[i][1]}"
                for i in sorted(per_structure, key=lambda i: (ids.index(i) if i in ids else len(ids), i))
            ),
        ],
        *both_ways,
    ]
    lead = f"**Runs and their errors** (`diffusion_runs.csv`, `transport_runs.csv`).{sentence}"
    return [lead, "", *_table(["Quantity", "Value"], rows)]


def _moved_little(runs: list[dict], hop_A: float) -> list[str]:
    little = _below_one_hop(runs, hop_A)
    little.sort(key=lambda r: (ORDER.index(r["model"]), r["id"], float(r["temperature_K"])))
    rows = [
        [
            NAME[r["model"]],
            _structure(r["id"]),
            f"{float(r['temperature_K']):g}",
            f"{float(r['msd_end_min_A2']):.1f}",
            f"{100 * float(r['rel_err']):.0f} %",
        ]
        for r in little
    ]
    lead = (
        f"**Usable combinations in which Li moved less than one hop distance** ({len(little)}; "
        f"`msd_end_min_A2` below a² = {hop_A**2:g} Å² in `transport_runs.csv`: the Li mean squared "
        "displacement at the end of the fit window, the smallest of the replicas where a combination has "
        "several). They stay in the fits, with the error of their diffusivity (`rel_err`)."
    )
    header = ["Model", "Structure", "Temperature (K)", "Li MSD (Å²)", "Relative error of D"]
    return [lead, "", *(_table(header, rows) if rows else [])]


def _temperatures(runs: list[dict], models: list[str]) -> list[str]:
    ids = [m for m, _ in MATERIALS] + [CELL]
    header = ["Model"] + [LABEL.get(i, f"{LABEL[STRAINED]} in the AIMD cells") for i in ids]
    rows = []
    for m in models:
        cells = []
        for i in ids:
            mine = sorted(float(r["temperature_K"]) for r in runs if r["model"] == m and r["id"] == i)
            cells.append(", ".join(f"{t:g}" for t in mine) or DASH)
        rows.append([NAME[m], *cells])
    lead = "**Temperatures run** (K), per model and structure (`transport_runs.csv`)."
    return [lead, "", *_table(header, rows)]


def _left_out(raw: list[dict], runs: list[dict]) -> list[str]:
    """The runs that are in no fit, per combination: a combination all of whose runs are left
    out has no diffusivity, and one with other runs is pooled from those."""
    counted: dict[tuple, list[int]] = {}  # combination -> runs made, runs usable
    out: dict[tuple, list[dict]] = {}
    for r in raw:
        key = (base_model(r["model"]), r["id"], float(r["temperature_K"]))
        n = counted.setdefault(key, [0, 0])
        n[0] += 1
        if is_usable(r):
            n[1] += 1
        else:
            out.setdefault(key, []).append(r)
    pooled = {
        (r["model"], r["id"], float(r["temperature_K"])): [int(r["n_replicas"]), int(r["n_usable"])]
        for r in runs
    }
    if pooled != counted:
        raise ValueError("transport_runs.csv is older than diffusion_runs.csv")
    made = {key: n for key, (n, _) in counted.items()}
    empty = sum(not usable for _, usable in counted.values())
    left = [r for mine in out.values() for r in mine]
    finished = [r for r in left if r["framework_msd_end_A2"]]
    reason = ""
    if left and all(float(r["framework_msd_end_A2"]) > FRAMEWORK_MSD_A2 for r in finished):
        reason = (
            f" In each of them the framework's mean squared displacement is above {FRAMEWORK_MSD_A2} Å²."
            if len(finished) == len(left)
            else f" The framework's mean squared displacement is above {FRAMEWORK_MSD_A2} Å² in each of "
            "them that finished; a dash marks a run that did not finish."
        )
    rows = [
        [
            NAME[model],
            LABEL.get(structure, structure),
            f"{temperature:g}",
            f"{len(mine)} of {made[model, structure, temperature]}",
            ", ".join(
                f"{float(r['framework_msd_end_A2']):.2f}" if r["framework_msd_end_A2"] else DASH for r in mine
            ),
        ]
        for (model, structure, temperature), mine in sorted(
            out.items(), key=lambda item: (ORDER.index(item[0][0]), *item[0][1:])
        )
    ]
    one = empty == 1
    lead = (
        f"**Runs left out of the fits** ({len(left)} of the {len(raw)} runs of `diffusion_runs.csv`, in "
        f"{len(out)} combination{'' if len(out) == 1 else 's'} of model, structure and temperature)."
        f"{reason} Where a combination has other runs, its diffusivity is pooled from those; {empty} "
        f"combination{' has' if one else 's have'} no usable run (`usable` is False in "
        f"`transport_runs.csv`) and {'is' if one else 'are'} in no fit."
    )
    header = ["Model", "Structure", "Temperature (K)", "Runs left out", "Framework MSD of each (Å²)"]
    return [lead, "", *_table(header, rows)]


def _activation(fits: list[dict], models: list[str]) -> list[str]:
    rows = []
    for m in models:
        cells = []
        for i, _ in MATERIALS:
            f = _fit(fits, m, i)
            cells.append(
                f"{float(f['Ea_eV']):.3f} ± {float(f['Ea_err_eV']):.3f} ({f['n_temperatures']})"
                if f
                else DASH
            )
        rows.append([NAME[m], *cells])
    lead = (
        "**Activation energy in the Materials Project cell** (eV; weighted fit over every usable "
        "temperature, with its error and, in brackets, the number of temperatures; `Ea_eV`, `Ea_err_eV`, "
        "`n_temperatures` of `transport_fits.csv`). A dash means fewer than three usable temperatures."
    )
    return [lead, "", *_table(["Model"] + [n for _, n in MATERIALS], rows)]


def _conductivity(fits: list[dict], models: list[str]) -> list[str]:
    factors = [float(f["sigma300_factor"]) for f in fits if f["Ea_eV"] and not f["id"].endswith(AIMD_CELL)]
    rows = []
    for m in models:
        cells = []
        for i, _ in MATERIALS:
            f = _fit(fits, m, i)
            cells.append(
                f"{_two_digits(f['sigma300_mS_cm'])} "
                f"({_two_digits(f['sigma300_low_mS_cm'])}–{_two_digits(f['sigma300_high_mS_cm'])})"
                if f
                else DASH
            )
        rows.append([NAME[m], *cells])
    lead = (
        "**Conductivity extrapolated to 300 K** (mS/cm, Nernst–Einstein with a Haven ratio of 1, with "
        "its one-sigma range; `sigma300_mS_cm`, `sigma300_low_mS_cm`, `sigma300_high_mS_cm`). The range "
        f"is a factor {min(factors):.1f} to {max(factors):.1f} either way (`sigma300_factor`)."
    )
    return [lead, "", *_table(["Model"] + [n for _, n in MATERIALS], rows)]


def _against_activation(win: list[dict], lit: list[dict], models: list[str]) -> list[str]:
    columns = []
    for ref in (r for r in lit if r["Ea_eV"]):
        i, s = ref["id"], ref["source"]
        w = next(x for x in win if x["id"] == i and x["source"] == s)
        if float(ref["Ea_eV"]) != float(w["Ea_aimd_eV"]):
            raise ValueError(f"{i}, {s}: transport_windows.csv is older than literature_aimd.csv")
        err = f" ± {ref['Ea_err_eV']}" if ref["Ea_err_eV"] else ""
        window = (
            f"{float(ref['t_min_K']):,.0f}–{float(ref['t_max_K']):,.0f} K"
            if ref["t_min_K"]
            else "window not recorded"
        )
        # the value is printed as its source prints it
        columns.append((i, s, f"{LABEL[i]}: {ref['Ea_eV']}{err} eV, {window} ({s})", w["comparable"]))
    leads = {
        "True": (
            "**Activation energy against AIMD in the same structure** (eV; each model fitted over its "
            "usable temperatures inside the window of the AIMD study, or over all of them where the "
            "window is not recorded; in brackets the difference from the AIMD value in units of the "
            "combined error; `transport_windows.csv`). Where the study states no error, the combined "
            "error is the model's alone."
        ),
        "False": (
            "**Activation energy against AIMD in another cell** (same columns; `comparable` is False in "
            "`literature_aimd.csv`). These AIMD values are for other cells than the ones run here, so "
            "they are context, not a test."
        ),
    }
    if any(c[0] == STRAINED and c[3] == "True" for c in columns):
        # the tables below hold the runs in the cells of that study
        leads["True"] += (
            f" The AIMD runs of {LABEL[STRAINED]} are in other cells than the Materials Project cell (their "
            f"volumes are in the table of those runs below), so for {LABEL[STRAINED]} the like-for-like "
            "comparison is the one in those cells, in the last tables."
        )
    out = []
    for comparable, lead in leads.items():
        mine = [c for c in columns if c[3] == comparable]
        rows = []
        for m in models:
            cells = []
            for i, s, _, _ in mine:
                w = next((x for x in win if x["id"] == i and x["source"] == s and x["model"] == m), None)
                if w is None or not w["Ea_eV"]:
                    cells.append(DASH)
                    continue
                sigma = f"{float(w['difference_in_sigma']):+.1f}σ".replace("-", "−")
                cells.append(f"{float(w['Ea_eV']):.3f} ± {float(w['Ea_err_eV']):.3f} ({sigma})")
            rows.append([NAME[m], *cells])
        out += [lead, "", *_table(["Model"] + [c[2] for c in mine], rows)]
    return out


def _same(a_K: float, b_K: float) -> bool:
    """Whether two temperatures are one nominal temperature."""
    return abs(a_K - b_K) <= SAME_TEMPERATURE_K


def _aimd_runs(runs: list[dict], vs: list[dict], lit_d: list[dict]) -> list[str]:
    def volume(r: dict) -> float:
        return float(np.prod([float(r[k]) for k in ("a_A", "b_A", "c_A")]))

    reference = float(next(r for r in runs if r["id"] == STRAINED and r["usable"] == "True")["volume_A3"])
    strained = next(r for r in runs if r["id"] == CELL and r["usable"] == "True")
    same_t = next(r for r in lit_d if _same(float(r["T_K"]), float(strained["temperature_K"])))
    n_cells = round(float(strained["volume_A3"]) / volume(same_t))  # conventional cells per supercell
    rows = []
    for t in sorted({float(r["T_K"]) for r in lit_d}):
        mine = [r for r in lit_d if float(r["T_K"]) == t]
        pooled = next(x for x in vs if float(x["T_K"]) == t)
        ps = [float(r["trajectory_ps"]) for r in mine]
        length = f"{min(ps):,.0f}" if min(ps) == max(ps) else f"{min(ps):,.0f}–{max(ps):,.0f}"
        n_models = len({r["model"] for r in runs if r["id"] == CELL and _same(float(r["temperature_K"]), t)})
        rows.append(
            [
                f"{t:g}",
                f"{len(mine)}",
                length,
                f"{float(pooled['D_aimd_cm2_s']):.2e}",
                f"{100 * float(pooled['rel_err_aimd']):.0f} %",
                f"{volume(mine[0]) * n_cells / reference:.3f}",
                f"{n_models or DASH}",
            ]
        )
    lead = (
        f"**The AIMD runs of {LABEL[STRAINED]}** ({lit_d[0]['source']}; `literature_aimd_D.csv`, pooled "
        "per temperature as in `transport_vs_aimd_D.csv`: the geometric mean of the runs, with the "
        "larger of their scatter and their stated errors)."
    )
    header = [
        "Temperature (K)",
        "AIMD runs",
        "Length of each (ps)",
        "AIMD D (cm² s⁻¹)",
        "Error of D",
        "Cell volume relative to the Materials Project cell",
        "Models run in that cell",
    ]
    return [lead, "", *_table(header, rows)]


def _against_diffusivity(vs: list[dict], models: list[str]) -> list[str]:
    leads = {
        "aimd": (
            "**Model D over AIMD D in the cells of the AIMD runs** (`cell` is `aimd` in "
            "`transport_vs_aimd_D.csv`; the model was simulated in that cell at that temperature; in "
            "brackets the one-sigma range from both errors)."
        ),
        "materials_project": (
            "**Model D over AIMD D in the Materials Project cell** (`cell` is `materials_project`; the "
            "model's weighted fit over the AIMD temperature range, read at the AIMD temperature; same "
            "brackets)."
        ),
    }
    out = []
    for cell, lead in leads.items():
        temperatures = sorted({float(x["T_K"]) for x in vs if x["cell"] == cell})
        rows = []
        for m in models:
            cells = []
            for t in temperatures:
                x = next(
                    (x for x in vs if x["model"] == m and x["cell"] == cell and float(x["T_K"]) == t), None
                )
                cells.append(
                    f"{float(x['ratio']):.2f} ({float(x['ratio_low']):.2f}–{float(x['ratio_high']):.2f})"
                    if x
                    else DASH
                )
            rows.append([NAME[m], *cells])
        out += [lead, "", *_table(["Model"] + [f"{t:g} K" for t in temperatures], rows)]
    return out


def _strained_fits(fits: list[dict], aimd_fits: list[dict], lit: list[dict], models: list[str]) -> list[str]:
    def row(name: str, f: dict) -> list[str]:
        fitted = f["temperatures_fitted_K"].replace(" ", ", ")
        energy = f"{float(f['Ea_eV']):.3f} ± {float(f['Ea_err_eV']):.3f} ({fitted} K)"
        return [name, energy, f"{float(f['chi2_reduced']):.2f}"]

    rows = []
    for m in models:
        f = _fit(fits, m, CELL)
        rows.append(row(NAME[m], f) if f else [NAME[m], DASH, DASH])
    rows += [row("AIMD runs, fitted by the same code", a) for a in aimd_fits]
    ref = next(r for r in lit if r["id"] == STRAINED)
    reported = f"{float(ref['Ea_eV']):.2f} ± {float(ref['Ea_err_eV']):.2f}"
    rows.append([f"AIMD, as reported by {ref['source']}", reported, DASH])
    lead = (
        f"**Activation energy of {LABEL[STRAINED]} in the cells of the AIMD runs** (eV; weighted fit over "
        f"the temperatures in brackets; rows `{CELL}` of `transport_fits.csv`, and "
        "`transport_aimd_fits.csv` for the AIMD diffusivities fitted by the same code)."
    )
    return [lead, "", *_table(["Diffusivities", "Activation energy (eV)", "Reduced χ²"], rows)]


def render(results: str | Path) -> str:
    """The Markdown between the two markers, from the tables under ``results``/diffusion."""
    d = Path(results) / "diffusion"
    raw, runs, fits = (_read(d / f"{n}.csv") for n in ("diffusion_runs", "transport_runs", "transport_fits"))
    win, vs = _read(d / "transport_windows.csv"), _read(d / "transport_vs_aimd_D.csv")
    aimd_fits = _read(d / "transport_aimd_fits.csv")
    lit, lit_d = _read(d / "literature_aimd.csv"), _read(d / "literature_aimd_D.csv")
    checks = json.loads((d / "transport_checks.json").read_text())
    unknown = sorted({r["model"] for r in runs} - set(ORDER))
    if unknown:
        raise ValueError(f"models without a name in the tables: {unknown}")
    models = [m for m in ORDER if any(r["model"] == m for r in runs)]
    lines = [
        BEGIN,
        "",
        *_runs_and_errors(raw, runs, fits, checks),
        *_temperatures(runs, models),
        *_left_out(raw, runs),
        *_moved_little(runs, checks["hop_A"]),
        *_activation(fits, models),
        *_conductivity(fits, models),
        *_against_activation(win, lit, models),
        *_aimd_runs(runs, vs, lit_d),
        *_against_diffusivity(vs, models),
        *_strained_fits(fits, aimd_fits, lit, models),
        END,
    ]
    return "\n".join(lines)


def replace_block(document: str, block: str) -> str:
    """``document`` with everything from the first marker to the second replaced by ``block``."""
    if document.count(BEGIN) != 1 or document.count(END) != 1:
        raise ValueError("the document must hold each of the two markers once")
    start, stop = document.index(BEGIN), document.index(END) + len(END)
    return document[:start] + block + document[stop:]


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--results", default="results")
    p.add_argument("--document", default="docs/RESULTS.md")
    p.add_argument("--write", action="store_true", help="replace the tables in the document")


def run(args: argparse.Namespace) -> None:
    block = render(args.results)
    if not args.write:
        print(block)
        return
    path = Path(args.document)
    old = path.read_text(encoding="utf-8")
    new = replace_block(old, block)
    if new == old:
        print(f"{path}: the transport tables are up to date")
    else:
        path.write_text(new, encoding="utf-8")
        print(f"{path}: transport tables replaced")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(p)
    run(p.parse_args())


if __name__ == "__main__":
    main()
