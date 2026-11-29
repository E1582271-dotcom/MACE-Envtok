"""Li transport re-analysis: the error of a run, the weighted Arrhenius fit and its
extrapolation, replicas, windows, the checks, and the numbers the result files give."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from envtok_mace.analysis import transport
from envtok_mace.bench.diffusion import KB_EV, arrhenius

RESULTS = Path(__file__).parents[1] / "results/diffusion"


def _run(model, material, t, d, msd=30.0, n_mobile=100, **extra):
    row = {
        "model": model,
        "id": material,
        "temperature_K": str(t),
        "D_cm2_s": str(d),
        "D_err_cm2_s": str(0.05 * d),
        "msd_end_A2": str(msd),
        "framework_msd_end_A2": "0.2",
        "n_mobile": str(n_mobile),
        "volume_A3": "8000",
        "pressure_GPa": "0.1",
        "diffusive": "True",
        "framework_flows": "False",
    }
    row.update(extra)
    return row


def test_the_error_of_a_run_follows_its_total_displacement():
    # 100 ions that moved 36 A^2 each: N_eff = 3600 / 9 = 400
    assert transport.he_relative_error(3600.0, 3.0) == pytest.approx(3.43 / 20 + 0.04)
    (row,) = transport.pool_runs([_run("ours", "x", 600, 1e-5, msd=36.0)])
    assert row["rel_err"] == pytest.approx(0.2115) and row["rel_err_from"] == "total_msd"
    assert row["rel_err_block"] == pytest.approx(0.05) and row["total_msd_A2"] == 3600.0
    assert row["total_msd_from"] == "fit_window_end" and row["msd_end_min_A2"] == 36.0


def test_the_maximum_of_the_msd_curve_is_used_only_when_every_usable_run_has_it():
    both = [_run("ours", "x", t, 1e-5, msd=36.0, msd_max_A2="64.0") for t in (600, 700)]
    older = _run("rdm1", "x", 600, 1e-5, msd=36.0, msd_max_A2="")
    flagged = _run("rdm1", "x", 700, 1e-5, msd=36.0, msd_max_A2="", framework_flows="True")
    # N_eff = 100 * 64 / 9, the definition of He et al.; a run left out of the fits does not decide
    for row in transport.pool_runs(both + [flagged]):
        if row["usable"]:
            assert row["total_msd_from"] == "curve_maximum" and row["total_msd_A2"] == 6400.0
            assert row["rel_err"] == pytest.approx(3.43 / np.sqrt(6400.0 / 9.0) + 0.04)
            assert row["msd_end_min_A2"] == 36.0
    # one usable run without it, and no run of the table uses it: the errors stay on one footing
    mixed = transport.pool_runs(both + [older])
    assert {r["total_msd_from"] for r in mixed} == {"fit_window_end"}
    assert {r["total_msd_A2"] for r in mixed} == {3600.0}
    assert transport.total_msd_source(both) == "curve_maximum"
    assert transport.total_msd_source(both + [older]) == "fit_window_end"


def test_three_replicas_give_their_own_scatter_and_fewer_do_not():
    three = [
        _run(m, "x", 600, d, seed=str(i))
        for i, (m, d) in enumerate((("ours", 1e-5), ("ours_s1", 2e-5), ("ours_s2", 4e-5)))
    ]
    two = [_run("direct", "x", 700, 1e-5, msd=20.0), _run("direct_s1", "x", 700, 4e-5, msd=40.0, seed="1")]
    a, b = transport.pool_runs(three + two)
    assert (a["model"], a["n_replicas"], a["rel_err_from"]) == ("authors_direct", 2, "total_msd")
    assert a["D_cm2_s"] == pytest.approx(2e-5)  # the geometric mean, and the label of the other tables
    assert a["msd_end_min_A2"] == 20.0 and a["total_msd_A2"] == 6000.0
    assert (b["model"], b["n_replicas"], b["rel_err_from"]) == ("ours", 3, "replicas")
    assert b["D_cm2_s"] == pytest.approx(2e-5) and b["rel_err"] == pytest.approx(np.log(2) / np.sqrt(3))
    # the pooled He et al. estimate uses the displacement of all replicas together
    assert b["rel_err_he"] == pytest.approx(transport.he_relative_error(3 * 3000.0))


def test_replicas_that_agree_by_chance_keep_the_error_of_their_displacement():
    close = [
        _run(m, "x", 600, d, seed=str(i))
        for i, (m, d) in enumerate((("ours", 1.00e-5), ("ours_s1", 1.01e-5), ("ours_s2", 0.99e-5)))
    ]
    (row,) = transport.pool_runs(close)
    assert row["rel_err_replicas"] < 0.01 < row["rel_err_he"]
    assert row["rel_err"] == row["rel_err_he"] == pytest.approx(transport.he_relative_error(3 * 3000.0))
    assert row["rel_err_from"] == "total_msd"


def test_replicas_with_one_seed_are_refused():
    same = [_run(m, "x", 600, 1e-5, seed="0") for m in ("ours", "ours_s1", "ours_s2")]
    with pytest.raises(ValueError, match="ours, ours_s1, ours_s2 share the seed 0"):
        transport.pool_runs(same)
    # a record written before seeds were recorded ran with seed 0
    with pytest.raises(ValueError, match="rdm1, rdm1_s1 share the seed 0"):
        transport.pool_runs([_run("rdm1", "x", 600, 1e-5), _run("rdm1_s1", "x", 600, 2e-5, seed="")])
    # a run left out of the fits is not a replica of anything
    flagged = _run("ours_s1", "x", 600, 1e-5, seed="0", framework_flows="True")
    (row,) = transport.pool_runs([_run("ours", "x", 600, 1e-5, seed="0"), flagged])
    assert (row["n_replicas"], row["n_usable"]) == (2, 1)


def test_replicas_of_another_cell_are_refused():
    runs = [
        _run("ours", "x", 600, 1e-5, seed="0"),
        _run("ours_s1", "x", 600, 2e-5, seed="1", volume_A3="8600"),
    ]
    with pytest.raises(ValueError, match="x at 600 K: the runs ours, ours_s1 are of 2 cells"):
        transport.pool_runs(runs)


def test_a_flagged_replica_is_left_out_and_the_others_are_pooled():
    runs = [
        _run("ours", "x", 800, 9e-5, seed="0", framework_flows="True", framework_msd_end_A2="1.6"),
        _run("ours_s1", "x", 800, 1e-5, seed="1", msd=20.0),
        _run("ours_s2", "x", 800, 4e-5, seed="2", msd=40.0),
    ]
    (row,) = transport.pool_runs(runs)
    assert (row["n_replicas"], row["n_usable"], row["usable"]) == (3, 2, True)
    assert row["D_cm2_s"] == pytest.approx(2e-5) and row["total_msd_A2"] == 6000.0
    # two usable replicas are too few for their scatter; the framework's largest MSD is that of all three
    assert row["rel_err_replicas"] is None and row["rel_err_from"] == "total_msd"
    assert row["rel_err"] == pytest.approx(transport.he_relative_error(6000.0))
    assert row["framework_msd_max_A2"] == 1.6


def test_a_replica_is_told_from_the_first_run_of_its_model():
    assert [transport.is_replica(m) for m in ("ours", "ours_s1", "rdm1", "rdm1_s12")] == [False, True] * 2
    assert transport.base_model("direct_s2") == transport.base_model("direct") == "authors_direct"


def _failed(model, material, t):
    """The row of a run that stopped: its scores are empty."""
    empty = ("D_cm2_s", "D_err_cm2_s", "msd_end_A2", "framework_msd_end_A2", "diffusive", "framework_flows")
    return _run(model, material, t, 1.0, error="diverged", pressure_GPa="", **dict.fromkeys(empty, ""))


def test_a_combination_whose_only_run_failed_is_a_row_without_scores(tmp_path):
    rows = [_failed("ours", "x", 900), _run("ours", "x", 800, 1e-5)]
    good, failed = transport.pool_runs(rows)
    assert good["usable"] and good["framework_msd_max_A2"] == 0.2
    assert (failed["n_replicas"], failed["n_usable"], failed["usable"]) == (1, 0, False)
    assert failed["framework_msd_max_A2"] is None and failed["pressure_GPa"] is None
    transport._write_csv([good, failed], tmp_path / "runs.csv")
    with (tmp_path / "runs.csv").open() as fh:
        assert [r["framework_msd_max_A2"] for r in csv.DictReader(fh)] == ["0.2", ""]


def test_a_flagged_run_is_left_out_of_the_pool():
    rows = [
        _run("ours", "x", 800, 1e-5, framework_flows="True"),
        _run("ours", "x", 900, 1e-5, diffusive="False"),
    ]
    assert [r["usable"] for r in transport.pool_runs(rows)] == [False, False]


def test_the_weighted_fit_recovers_the_line_and_its_analytic_errors():
    t = np.array([500.0, 600.0, 700.0, 900.0])
    ea, d0 = 0.30, 1e-3
    d = d0 * np.exp(-ea / (KB_EV * t))
    rel = np.array([0.3, 0.1, 0.1, 0.05])
    fit = transport.weighted_fit(t, d, rel)
    assert fit["Ea_eV"] == pytest.approx(ea) and fit["chi2_reduced"] == pytest.approx(0.0, abs=1e-18)
    x, w = 1 / (KB_EV * t), 1 / rel**2
    delta = w.sum() * (w * x * x).sum() - (w * x).sum() ** 2
    assert fit["Ea_err_eV"] == pytest.approx(np.sqrt(w.sum() / delta))
    assert fit["lnD_at"] == pytest.approx(np.log(d0) - ea / (KB_EV * 300.0))


def test_the_error_at_300_K_matches_a_monte_carlo_estimate():
    rng = np.random.default_rng(0)
    t = np.array([600.0, 700.0, 800.0, 900.0])
    rel = np.full(4, 0.15)
    truth = np.log(1e-3) - 0.25 / (KB_EV * t)
    draws = [
        transport.weighted_fit(t, np.exp(truth + rng.normal(0, rel)), rel)["lnD_at"] for _ in range(4000)
    ]
    fit = transport.weighted_fit(t, np.exp(truth), rel)
    assert np.std(draws) == pytest.approx(fit["lnD_at_err"], rel=0.05)
    # far below the fitted range the error is much larger than that of any one point
    assert fit["lnD_at_err"] > 3 * 0.15


def test_fits_and_windows_use_only_the_temperatures_they_should():
    ea = 0.2
    rows = [_run("ours", "x", t, 1e-3 * np.exp(-ea / (KB_EV * t))) for t in (500, 600, 700, 800)]
    rows.append(_run("ours", "x", 900, 1.0, framework_flows="True"))  # flagged, and far off the line
    pooled = transport.pool_runs(rows)
    (fit,) = transport.fits(pooled)
    assert fit["temperatures_fitted_K"] == "500 600 700 800" and fit["Ea_eV"] == pytest.approx(ea)
    assert fit["Ea_unweighted_eV"] == pytest.approx(ea)
    assert fit["sigma300_low_mS_cm"] < fit["sigma300_mS_cm"] < fit["sigma300_high_mS_cm"]
    ref = {"id": "x", "source": "s", "comparable": "True", "Ea_eV": "0.25", "Ea_err_eV": "0.03"}
    inside, short, unknown = transport.windows(
        pooled,
        [
            {**ref, "t_min_K": "450", "t_max_K": "700"},
            {**ref, "t_min_K": "450", "t_max_K": "600"},  # two temperatures are not a fit
            {**ref, "t_min_K": "", "t_max_K": ""},
        ],
    )
    assert inside["temperatures_fitted_K"] == "500 600 700" and inside["difference_eV"] == pytest.approx(
        -0.05
    )
    assert "Ea_eV" not in short and unknown["window_K"] == "not recorded"
    assert unknown["temperatures_fitted_K"] == "500 600 700 800"


def test_diffusivities_are_compared_with_aimd_at_its_temperatures_and_in_its_cell():
    ea = 0.3
    line = lambda t: 1e-3 * np.exp(-ea / (KB_EV * t))  # noqa: E731
    rows = [_run("ours", "x", t, 2 * line(t)) for t in (500, 550, 600, 650)]
    rows.append(_run("ours", "x" + transport.AIMD_CELL, 548, 1.1 * line(548)))
    table = [
        {"id": "x", "source": "s", "T_K": "548", "D_cm2_s": str(line(548) * f), "D_rel_err": "0.1"}
        for f in (0.9, 1.0, 1 / 0.9)
    ] + [
        {"id": "x", "source": "s", "T_K": str(t), "D_cm2_s": str(line(t)), "D_rel_err": "0.2"}
        for t in (598, 648)
    ]
    aimd = transport.pool_aimd(table)
    assert aimd[0]["D_cm2_s"] == pytest.approx(line(548)) and aimd[0]["n_runs"] == 3
    assert aimd[1]["rel_err"] == pytest.approx(0.2)
    got = {(r["cell"], r["T_K"]): r for r in transport.against_aimd(transport.pool_runs(rows), aimd)}
    assert got["aimd", 548.0]["ratio"] == pytest.approx(1.1)
    # in the Materials Project cell the fit over the AIMD range is read at the AIMD temperature
    assert got["materials_project", 548.0]["ratio"] == pytest.approx(2.0)
    assert got["materials_project", 598.0]["ratio"] == pytest.approx(2.0) and ("aimd", 598.0) not in got
    # a temperature a fraction of a kelvin off is the same nominal temperature; five kelvin off is not
    for t, matched in ((548.0000001, True), (548.3, True), (553.0, False)):
        moved = [_run("ours", "x" + transport.AIMD_CELL, t, 1.1 * line(548))]
        got = {(r["cell"], r["T_K"]) for r in transport.against_aimd(transport.pool_runs(moved), aimd)}
        assert (("aimd", 548.0) in got) is matched


# ------------------------------------------------------------------------ checks
def test_the_chi_square_of_the_fits_is_summed_with_its_degrees_of_freedom():
    fitted = [
        {"n_temperatures": 4, "chi2_reduced": 1.5},
        {"n_temperatures": 7, "chi2_reduced": 0.2},
        {"n_temperatures": 2},  # too few temperatures for a fit
    ]
    assert transport.chi_square(fitted) == {"n_fits": 2, "chi2": pytest.approx(4.0), "dof": 7}


def _results(tmp_path, rows):
    src = tmp_path / "results" / "diffusion"
    src.mkdir(parents=True)
    transport._write_csv(rows, src / "diffusion_runs.csv")
    (src / "literature_aimd.csv").write_text("id,source,comparable,Ea_eV,Ea_err_eV,t_min_K,t_max_K\n")
    (src / "literature_aimd_D.csv").write_text("id,source,T_K,D_cm2_s,D_rel_err\n")
    return src


def _transport(tmp_path, *argv):
    parser = argparse.ArgumentParser()
    transport.add_arguments(parser)
    transport.run(parser.parse_args(["--results", str(tmp_path / "results"), *map(str, argv)]))
    return json.loads((tmp_path / "results" / "diffusion" / "transport_checks.json").read_text())


def test_the_checks_measure_what_the_maximum_of_the_curve_changes(tmp_path, capsys):
    rng = np.random.default_rng(0)
    temperatures = (500, 600, 700, 800, 900)
    d = {t: float(f"{1e-3 * np.exp(-0.2 / (KB_EV * t) + rng.normal(0, 0.1)):.6g}") for t in temperatures}
    rows = [_run("ours", "x", t, d[t], msd=30.0) for t in temperatures]
    rows.append(_failed("ours", "x", 1000))
    _results(tmp_path, rows)
    checks = _transport(tmp_path)
    pooled = transport.pool_runs(rows)
    (fit,) = transport.fits(pooled)
    assert checks["hop_A"] == 3.0 and checks["total_msd_from"] == "fit_window_end"
    assert checks["fits"] == {"n_fits": 1, "chi2": pytest.approx(3 * fit["chi2_reduced"], rel=1e-5), "dof": 3}
    assert "curve_maximum" not in checks

    def write_records(folder, **scores):
        """The records of the same runs in a run directory, with these scores added."""
        for r in rows[:-1]:
            rec = {k: float(r[k]) for k in ("temperature_K", "D_cm2_s", "D_err_cm2_s", "msd_end_A2")}
            rec.update(model="ours", id="x", n_mobile=100, volume_A3=8000.0, framework_msd_end_A2=0.2)
            rec.update(diffusive=True, framework_flows=False, **scores)
            path = tmp_path / folder / "ours" / f"x_{r['temperature_K']}K.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(rec))
        (tmp_path / folder / "tables").mkdir(exist_ok=True)
        (tmp_path / folder / "tables" / "diffusion_summary.json").write_text("[]")
        return path, rec

    # scored again from their trajectories: the curve reaches 4 x 30 A^2
    path, rec = write_records("runs", msd_max_A2=120.0)
    measured = _transport(tmp_path, "--rescored", tmp_path / "runs")["curve_maximum"]
    end, top = transport.he_relative_error(100 * 30.0), transport.he_relative_error(100 * 120.0)
    assert (measured["n_runs"], measured["models"]) == (5, ["ours"])
    assert measured["largest_relative_deviation_from_table"] == {"D_cm2_s": 0.0, "msd_end_A2": 0.0}
    assert measured["msd_max_over_msd_end"] == {"median": 4.0, "min": 4.0, "max": 4.0}
    assert measured["rel_err_fit_window_end_median"] == pytest.approx(end, rel=1e-5)
    assert measured["rel_err_curve_maximum_median"] == pytest.approx(top, rel=1e-5)
    assert measured["rel_err_curve_maximum_over_fit_window_end"]["median"] == pytest.approx(
        top / end, rel=1e-5
    )
    assert measured["fits_fit_window_end"] == checks["fits"]
    # with equal errors the chi-square goes as their inverse square
    scaled = checks["fits"]["chi2"] * (end / top) ** 2
    assert measured["fits_curve_maximum"]["chi2"] == pytest.approx(scaled, rel=1e-4)
    # the table itself stays on the footing all its runs share, and the measurement is kept
    assert _transport(tmp_path) == {**checks, "curve_maximum": measured}
    with (tmp_path / "results" / "diffusion" / "transport_runs.csv").open() as fh:
        assert {r["total_msd_from"] for r in csv.DictReader(fh)} == {"fit_window_end", ""}
    # a run directory that was not rescored gives no measurement, and the one on file is not passed off
    # as its own
    write_records("not_rescored")
    checks_file = tmp_path / "results" / "diffusion" / "transport_checks.json"
    on_file = checks_file.read_text()
    with pytest.raises(
        ValueError, match="not_rescored has msd_max_A2; run `envtok-mace diffusion --rescore`"
    ):
        _transport(tmp_path, "--rescored", tmp_path / "not_rescored")
    assert checks_file.read_text() == on_file
    # a record that is not a run of the table is refused
    path.write_text(json.dumps({**rec, "temperature_K": 950.0}))
    with pytest.raises(ValueError, match="950.0 K: no such run in the table"):
        _transport(tmp_path, "--rescored", tmp_path / "runs")


# ------------------------------------------------- the numbers of the result files
def _table(name):
    path = RESULTS / name
    if not path.exists():
        pytest.skip("the transport tables have not been written")
    with path.open() as fh:
        return list(csv.DictReader(fh))


def _fit_per_label():
    """The unweighted fit ``bench/diffusion.py`` writes for every run label and structure."""
    path = RESULTS / "diffusion_summary.json"
    if not path.exists():
        pytest.skip("the diffusion tables have not been written")
    return {(s["model"], s["id"]): s for s in json.loads(path.read_text())}


def test_the_published_unweighted_activation_energies_are_reproduced_by_the_seed_0_runs():
    # v1.1.0 published one run per temperature, with the default seed 0, under the labels below. With
    # replicas of other seeds pooled, `Ea_unweighted_eV` of transport_fits.csv is no longer that fit
    # where a model has replicas; the fit per run label stays in diffusion_summary.json.
    published = {
        "LGPS": (0.193, 0.162, 0.149),
        "Li7P3S11": (0.166, 0.174, 0.171),
        "beta-Li3PS4": (0.266, 0.214, 0.286),
        "Li6PS5Cl": (0.304, 0.398, 0.278),
        "Li3InCl6": (0.228, 0.251, 0.233),
    }
    runs, per_label = _table("diffusion_runs.csv"), _fit_per_label()
    for material, values in published.items():
        for label, value in zip(("ours", "authors_envtok", "mace_omat0"), values):
            mine = [r for r in runs if (r["model"], r["id"]) == (label, material) and transport.is_usable(r)]
            # a record written before seeds were recorded ran with seed 0
            assert {int(r["seed"] or 0) for r in mine} == {0}
            fit = arrhenius([float(r["temperature_K"]) for r in mine], [float(r["D_cm2_s"]) for r in mine])
            assert fit["Ea_eV"] == pytest.approx(value, abs=6e-4)
            on_file = per_label[label, material]
            assert on_file["Ea_eV"] == pytest.approx(fit["Ea_eV"], abs=2e-5)  # the table has six digits
            assert on_file["temperatures_fitted_K"] == [float(r["temperature_K"]) for r in mine]


def test_the_unweighted_fit_of_the_fits_table_goes_through_the_pooled_diffusivities():
    pooled, per_label = _table("transport_runs.csv"), _fit_per_label()
    # the label of the first run of each model: the one without a replica suffix
    first = {
        (transport.base_model(m), i): s for (m, i), s in per_label.items() if not transport.is_replica(m)
    }
    fitted = [f for f in _table("transport_fits.csv") if f["Ea_eV"]]
    assert fitted
    for f in fitted:
        mine = [r for r in pooled if (r["model"], r["id"]) == (f["model"], f["id"])]
        usable = [r for r in mine if r["usable"] == "True"]
        assert " ".join(f"{float(r['temperature_K']):g}" for r in usable) == f["temperatures_fitted_K"]
        fit = arrhenius([float(r["temperature_K"]) for r in usable], [float(r["D_cm2_s"]) for r in usable])
        assert float(f["Ea_unweighted_eV"]) == pytest.approx(fit["Ea_eV"], abs=2e-5)
        if all(r["n_replicas"] == "1" for r in mine):
            # every temperature is one run: the pooled fit is the fit of that run label
            assert float(f["Ea_unweighted_eV"]) == pytest.approx(
                first[f["model"], f["id"]]["Ea_eV"], abs=2e-5
            )


def test_block_errors_are_smaller_than_the_displacement_estimate():
    # the bounds hold for the estimate from the end of the fit window and for the smaller one from the
    # maximum of the curve, so the test does not depend on which of the two the tables rest on
    runs = [r for r in _table("transport_runs.csv") if r["usable"] == "True" and r["n_replicas"] == "1"]
    he = np.median([float(r["rel_err_he"]) for r in runs])
    block = np.median([float(r["rel_err_block"]) for r in runs])
    assert 0.08 < he < 0.20 and he > 1.5 * block


def test_the_aimd_diffusivities_give_the_activation_energy_their_paper_reports():
    (fit,) = [r for r in _table("transport_aimd_fits.csv") if r["id"] == "beta-Li3PS4"]
    assert float(fit["Ea_eV"]) == pytest.approx(0.47, abs=0.02)  # 0.46 to 0.49 eV in the paper
    rows = [
        r
        for r in _table("transport_vs_aimd_D.csv")
        if r["cell"] == "materials_project" and r["model"] == "ours"
    ]
    ratio = {float(r["T_K"]): float(r["ratio"]) for r in rows}
    # in the Materials Project cell the models agree with AIMD at 648 K and are too fast at 498 K
    assert ratio[648.0] < 1.5 and ratio[498.0] > 3.0
