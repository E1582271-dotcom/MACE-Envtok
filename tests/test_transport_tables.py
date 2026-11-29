"""The Li-transport tables of docs/RESULTS.md are generated from results/diffusion."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from envtok_mace.analysis import transport
from envtok_mace.analysis.transport_tables import BEGIN, END, render, replace_block
from envtok_mace.bench.diffusion import AIMD_CELL, KB_EV

REPO = Path(__file__).resolve().parents[1]


def test_only_the_block_between_the_markers_is_replaced():
    document = f"before\n\n{BEGIN}\nold table\n{END}\n\nafter\n"
    block = f"{BEGIN}\nnew table\n{END}"
    assert replace_block(document, block) == f"before\n\n{BEGIN}\nnew table\n{END}\n\nafter\n"
    assert replace_block(replace_block(document, block), block) == replace_block(document, block)


@pytest.mark.parametrize("document", ["no markers", f"{BEGIN}\n{BEGIN}\n{END}", f"{BEGIN}\nno end"])
def test_a_document_without_one_pair_of_markers_is_refused(document):
    with pytest.raises(ValueError, match="markers"):
        replace_block(document, f"{BEGIN}\n{END}")


def test_the_tables_in_the_document_are_those_of_the_result_files():
    document = REPO / "docs" / "RESULTS.md"
    results = REPO / "results"
    if not document.exists() or not (results / "diffusion" / "transport_fits.csv").exists():
        pytest.skip("the document and the result tables are not part of this checkout")
    text = document.read_text(encoding="utf-8")
    assert replace_block(text, render(results)) == text, "run `envtok-mace transport-tables --write`"


# ------------------------------------------------------- tables of a small set of runs
def _run(model, structure, t, msd=30.0, **extra):
    row = {
        "model": model,
        "id": structure,
        "temperature_K": str(t),
        "D_cm2_s": f"{1e-3 * np.exp(-0.3 / (KB_EV * t)) * (1 + 0.1 * np.sin(t)):.6g}",
        "D_err_cm2_s": "1e-9",
        "msd_end_A2": str(msd),
        "framework_msd_end_A2": "0.2",
        "n_mobile": "96",
        "volume_A3": "5540" if structure.endswith(AIMD_CELL) else "5100",
        "pressure_GPa": "0.1",
        "diffusive": "True",
        "framework_flows": "False",
        "error": "",
    }
    row.update(extra)
    return row


def _tables(tmp_path, rows, rescored=()):
    """The generated block for these runs of beta-Li3PS4, with the AIMD tables of the repository."""
    source = REPO / "results" / "diffusion"
    if not (source / "literature_aimd_D.csv").exists():
        pytest.skip("the AIMD tables are not part of this checkout")
    out = tmp_path / "results" / "diffusion"
    out.mkdir(parents=True)
    for name in ("literature_aimd.csv", "literature_aimd_D.csv"):
        shutil.copy(source / name, out / name)
    transport._write_csv(rows, out / "diffusion_runs.csv")
    argv = ["--results", str(tmp_path / "results")]
    for r in rescored:
        rec = {k: float(r[k]) for k in ("temperature_K", "D_cm2_s", "D_err_cm2_s", "msd_end_A2", "volume_A3")}
        rec.update(model=r["model"], id=r["id"], n_mobile=96, framework_msd_end_A2=0.2, diffusive=True)
        rec.update(framework_flows=False, msd_max_A2=2 * rec["msd_end_A2"])
        path = tmp_path / "runs" / r["model"] / f"{r['id']}_{r['temperature_K']}K.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rec))
        argv = ["--results", str(tmp_path / "results"), "--rescored", str(tmp_path / "runs")]
    parser = argparse.ArgumentParser()
    transport.add_arguments(parser)
    transport.run(parser.parse_args(argv))
    return render(tmp_path / "results")


def _rows():
    plain = [_run("ours", "beta-Li3PS4", t) for t in (500, 550, 600, 650, 700)]
    strained = [_run("ours", "beta-Li3PS4" + AIMD_CELL, t) for t in (498, 548, 598, 648)]
    return plain, strained


def test_the_first_table_says_what_the_errors_rest_on(tmp_path):
    plain, strained = _rows()
    block = _tables(tmp_path, plain + strained, rescored=plain)
    lead = next(line for line in block.splitlines() if line.startswith("**Runs and their errors**"))
    assert "He et al. count the effective hops of a run from the maximum" in lead
    assert "in the 5 usable runs whose trajectories were scored again (**This work**)" in lead
    assert (
        "that maximum is 2.00 (median; range 2.00 to 2.00) times the value at the end of the fit window"
        in lead
    )
    change = transport.he_relative_error(96 * 60.0) / transport.he_relative_error(96 * 30.0)
    # the displacements are compared run by run, the errors on the diffusivities pooled from those runs:
    # they are not the diffusivities of the tables, which hold four more runs, so they are not counted
    assert (
        "With those runs pooled into one diffusivity per model, structure and temperature, the error from "
        f"the maximum is {change:.2f} (median; range {change:.2f} to {change:.2f}) times" in lead
    )
    assert "| Median error of those pooled diffusivities, from the value at the end of the fit" in block
    assert "(`total_msd_from`) | its value at the end of the fit window, a lag of 50 % of the run |" in block
    checks = json.loads((tmp_path / "results" / "diffusion" / "transport_checks.json").read_text())
    summed = checks["fits"]
    end, top = checks["curve_maximum"]["fits_fit_window_end"], checks["curve_maximum"]["fits_curve_maximum"]
    assert (summed["n_fits"], summed["dof"], end["n_fits"], end["dof"]) == (2, 5, 1, 3)
    assert "Summed χ² of the 2 weighted fits over their degrees of freedom" in block
    assert f"(`transport_checks.json`) | {summed['chi2']:.1f} / 5 |" in block
    per_structure = next(line for line in block.splitlines() if line.startswith("| The same per structure"))
    sums = [float(part.split(": ")[1].split(" / ")[0]) for part in per_structure.split(" | ")[1].split("; ")]
    assert "| β-Li3PS4: " in per_structure and "; β-Li3PS4 in the AIMD cells: " in per_structure
    assert " / 3; " in per_structure and per_structure.endswith(" / 2 |")
    assert sum(sums) == pytest.approx(summed["chi2"], abs=0.11)  # two sums of one decimal
    assert f"| {end['chi2']:.1f} / 3 and {top['chi2']:.1f} / 3 |" in block
    assert top["chi2"] > end["chi2"]  # smaller errors, larger chi-square


def test_the_tables_follow_the_maximum_of_the_curve_once_every_run_has_it(tmp_path):
    plain, strained = _rows()
    rows = [{**r, "msd_max_A2": "60.0"} for r in plain + strained]
    block = _tables(tmp_path, rows)
    assert "(`total_msd_from`) | its maximum over the curve against lag |" in block
    assert "in the 9 usable runs whose trajectories were scored again" in block
    # the check was made on every usable run of the tables, so it pooled them into their diffusivities
    assert "With those runs pooled into the 9 diffusivities of the tables, the error from the" in block
    assert "| Median error of those 9 pooled diffusivities, from the value at the end of the fit" in block


def test_runs_that_moved_less_than_one_hop_are_counted_and_listed(tmp_path):
    plain, strained = _rows()
    plain[0] = _run("ours", "beta-Li3PS4", 500, msd=7.5)
    strained[0] = _run("ours", "beta-Li3PS4" + AIMD_CELL, 498, msd=6.25)
    block = _tables(tmp_path, plain + strained)
    assert "(`msd_end_min_A2` below a² = 9 Å²) | 2 |" in block
    assert "**Usable combinations in which Li moved less than one hop distance** (2;" in block
    errors = [f"{100 * transport.he_relative_error(96 * m):.0f} %" for m in (7.5, 6.25)]
    assert f"| **This work** | β-Li3PS4 | 500 | 7.5 | {errors[0]} |" in block
    assert f"| **This work** | β-Li3PS4 in the AIMD cell | 498 | 6.2 | {errors[1]} |" in block
    # without a rescored run the first table still says what He et al. take
    assert "the maximum of its total mean squared displacement over the whole curve against lag." in block


def test_a_combination_whose_only_run_failed_is_listed_among_those_left_out(tmp_path):
    plain, strained = _rows()
    empty = ("D_cm2_s", "D_err_cm2_s", "msd_end_A2", "framework_msd_end_A2", "diffusive", "framework_flows")
    failed = _run("ours", "beta-Li3PS4", 900, error="diverged", pressure_GPa="", **dict.fromkeys(empty, ""))
    flows = _run("ours", "beta-Li3PS4", 800, framework_msd_end_A2="1.8", framework_flows="True")
    block = _tables(tmp_path, plain + strained + [flows, failed])
    assert (
        "**Runs left out of the fits** (2 of the 11 runs of `diffusion_runs.csv`, in 2 combinations" in block
    )
    assert "above 1.5 Å² in each of them that finished; a dash marks a run that did not finish." in block
    assert "; 2 combinations have no usable run (`usable` is False in `transport_runs.csv`)" in block
    assert "| **This work** | β-Li3PS4 | 800 | 1 of 1 | 1.80 |" in block
    assert "| **This work** | β-Li3PS4 | 900 | 1 of 1 | — |" in block


def test_a_replica_left_out_is_listed_though_its_combination_stays_in_the_fit(tmp_path):
    plain, strained = _rows()
    replicas = [
        _run(label, "beta-Li3PS4", t, seed=str(seed), framework_msd_end_A2=msd, framework_flows=str(flows))
        for t, scores in (
            (800, (("1.56", True), ("1.31", False), ("1.17", False))),
            (900, (("2.43", True), ("2.26", True), ("2.50", True))),
        )
        for seed, (label, (msd, flows)) in enumerate(zip(("ours", "ours_s1", "ours_s2"), scores))
    ]
    block = _tables(tmp_path, plain + strained + replicas)
    assert (
        "**Runs left out of the fits** (4 of the 15 runs of `diffusion_runs.csv`, in 2 combinations" in block
    )
    assert "In each of them the framework's mean squared displacement is above 1.5 Å²." in block
    # the run of 800 K is counted, and its two replicas keep that temperature in the fit
    assert "; 1 combination has no usable run (`usable` is False in `transport_runs.csv`) and is in" in block
    assert "| **This work** | β-Li3PS4 | 800 | 1 of 3 | 1.56 |" in block
    assert "| **This work** | β-Li3PS4 | 900 | 3 of 3 | 2.43, 2.26, 2.50 |" in block
    # neither combination has the three usable runs whose scatter could be its error
    assert "| Combinations with replicas of other initial velocities | 2 |" in block
    assert "| Of these, with at least 3 usable runs, whose scatter can then be the error | 0 |" in block
    activation = block[block.index("**Activation energy in the Materials Project cell**") :]
    assert " (6) |" in activation.splitlines()[4]  # 500 to 700 K, and 800 K from two of its three runs
    # tables pooled from other runs than those of the file are refused
    runs = tmp_path / "results" / "diffusion" / "diffusion_runs.csv"
    assert "ours_s2,beta-Li3PS4,800," in runs.read_text()
    runs.write_text(runs.read_text().replace("ours_s2,beta-Li3PS4,800,", "ours_s2,beta-Li3PS4,850,"))
    with pytest.raises(ValueError, match="transport_runs.csv is older than diffusion_runs.csv"):
        render(tmp_path / "results")


def test_the_table_against_aimd_says_that_the_aimd_runs_are_in_other_cells(tmp_path):
    plain, strained = _rows()
    block = _tables(tmp_path, plain + strained)
    lead = next(line for line in block.splitlines() if "against AIMD in the same structure**" in line)
    assert "The AIMD runs of β-Li3PS4 are in other cells than the Materials Project cell" in lead
    assert "the like-for-like comparison is the one in those cells, in the last tables." in lead
    assert block.index(lead) < block.index("**Model D over AIMD D in the cells of the AIMD runs**")


def test_tables_older_than_the_fits_are_refused(tmp_path):
    plain, strained = _rows()
    _tables(tmp_path, plain + strained)
    path = tmp_path / "results" / "diffusion" / "transport_checks.json"
    checks = json.loads(path.read_text())
    checks["fits"]["chi2"] *= 1.5
    path.write_text(json.dumps(checks))
    with pytest.raises(ValueError, match="transport_checks.json is older than transport_fits.csv"):
        render(tmp_path / "results")
