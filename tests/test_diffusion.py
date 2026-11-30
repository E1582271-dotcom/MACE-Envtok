"""Li diffusion: the MSD analysis on random walks of known D, the Arrhenius fit, and the
MD driver with ASE's EMT potential in place of a model."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT

from envtok_mace.bench import diffusion


def _walk(n_frames=1001, n_mobile=100, n_framework=50, frame_ps=0.1, d_a2_ps=0.1, drift=0.02, seed=0):
    """Mobile atoms on a random walk, framework atoms vibrating on their sites, all sharing
    one drift, wrapped into a cubic box as an MD code may leave them."""
    rng = np.random.default_rng(seed)
    box = 20.0
    start = rng.uniform(0, box, size=(n_mobile + n_framework, 3))
    steps = rng.normal(0, np.sqrt(2 * d_a2_ps * frame_ps), size=(n_frames - 1, n_mobile, 3))
    walk = np.concatenate([np.zeros((1, n_mobile, 3)), np.cumsum(steps, axis=0)])
    shake = rng.normal(0, 0.1, size=(n_frames, n_framework, 3))
    pos = start + np.concatenate([walk, shake], axis=1)
    pos[..., 0] += drift * np.arange(n_frames)[:, None]
    numbers = np.array([3] * n_mobile + [16] * n_framework)
    return pos % box, numbers, np.eye(3) * box, frame_ps


def test_unwrapping_follows_an_atom_across_the_boundary():
    cell = np.eye(3) * 10.0
    x = np.linspace(8.0, 13.0, 11)
    pos = np.stack([x % 10, np.zeros_like(x), np.zeros_like(x)], axis=1)[:, None, :]
    assert np.allclose(diffusion.unwrap(pos, cell)[:, 0, 0], x)


def test_a_random_walk_gives_back_its_diffusion_coefficient():
    pos, numbers, cell, frame_ps = _walk()
    s = diffusion.score_run(pos, numbers, cell, frame_ps)
    assert s["D_cm2_s"] == pytest.approx(0.1 / 1e4, rel=0.1)  # 0.1 A^2/ps
    assert s["D_err_cm2_s"] < 0.2 * s["D_cm2_s"]
    assert s["msd_end_A2"] == pytest.approx(6 * 0.1 * 50, rel=0.15)
    assert s["framework_msd_end_A2"] == pytest.approx(2 * 3 * 0.1**2, rel=0.2)  # the drift is gone
    assert s["diffusive"] and not s["framework_flows"]
    json.dumps(s)


def test_the_maximum_of_the_msd_curve_is_taken_over_every_lag_of_the_run():
    # ions in uniform motion: the MSD grows as the lag squared, so over the whole run it
    # reaches four times its value at the end of the fit window, a lag of half the run
    frames = np.arange(101)[:, None, None] * np.array([0.3, 0.0, 0.0]) * np.ones((1, 5, 1))
    score = diffusion.diffusion_coefficient(frames, np.ones(5, dtype=bool), frame_ps=0.1)
    assert score["msd_end_A2"] == pytest.approx((0.3 * 50) ** 2)
    assert score["msd_max_A2"] == pytest.approx((0.3 * 100) ** 2)
    pos, numbers, cell, frame_ps = _walk()
    walk = diffusion.score_run(pos, numbers, cell, frame_ps)
    assert walk["msd_max_A2"] >= walk["msd_end_A2"]


def _run_directory(root):
    """A run directory as an older analysis left it: a finished run with its trajectory, one
    whose trajectory is elsewhere, a failed run, and a table that is not a record."""
    pos, numbers, cell, frame_ps = _walk(n_frames=201)
    (root / "m").mkdir(parents=True)
    (root / "tables").mkdir()
    (root / "tables" / "diffusion_summary.json").write_text("[]")
    old = {k: v for k, v in diffusion.score_run(pos, numbers, cell, frame_ps).items() if k != "msd_max_A2"}
    base = {"id": "x", "model": "m", "n_mobile": 100, "volume_A3": 8000.0, "seconds": 12.5}
    np.savez_compressed(
        root / "m" / "x_600K.npz", positions=pos, numbers=numbers, cell=cell, frame_ps=frame_ps
    )
    (root / "m" / "x_600K.json").write_text(json.dumps({**base, "temperature_K": 600.0, **old}))
    (root / "m" / "x_700K.json").write_text(json.dumps({**base, "temperature_K": 700.0, **old}))
    (root / "m" / "x_800K.json").write_text(json.dumps({**base, "temperature_K": 800.0, "error": "diverged"}))
    return old


def _cli(*argv):
    parser = argparse.ArgumentParser()
    diffusion.add_arguments(parser)
    diffusion.run(parser.parse_args([str(a) for a in argv]))


def test_rescoring_adds_the_scores_of_this_analysis_and_keeps_the_rest_of_a_record(tmp_path, capsys):
    old = _run_directory(tmp_path)
    untouched = {n: (tmp_path / "m" / n).read_text() for n in ("x_700K.json", "x_800K.json")}
    _cli("--rescore", "--out", tmp_path)
    printed = capsys.readouterr().out
    assert "1 rescored, 1 without a trajectory, 1 failed runs, 0 refused" in printed
    rec = json.loads((tmp_path / "m" / "x_600K.json").read_text())
    assert rec["msd_max_A2"] >= rec["msd_end_A2"] > 0
    assert (rec["seconds"], rec["temperature_K"], rec["model"]) == (12.5, 600.0, "m")
    assert rec["D_cm2_s"] == pytest.approx(old["D_cm2_s"], rel=1e-12)
    assert rec["msd_end_A2"] == pytest.approx(old["msd_end_A2"], rel=1e-12)
    assert {n: (tmp_path / "m" / n).read_text() for n in untouched} == untouched
    # the summary carries the new score for the records that have it
    _cli("--summary", "--labels", "m", "--out", tmp_path, "--tables", tmp_path / "tables")
    with (tmp_path / "tables" / "diffusion_runs.csv").open() as fh:
        rows = {r["temperature_K"]: r for r in csv.DictReader(fh)}
    assert float(rows["600"]["msd_max_A2"]) == pytest.approx(rec["msd_max_A2"], rel=1e-5)
    assert rows["700"]["msd_max_A2"] == "" and rows["800"]["msd_max_A2"] == ""


def test_a_trajectory_that_does_not_give_back_the_scores_of_its_record_is_refused(tmp_path, capsys):
    old = _run_directory(tmp_path)
    # the trajectory of the run at 600 K, next to a record that another trajectory was scored into
    other = tmp_path / "m" / "x_700K.json"
    stored = json.loads(other.read_text())
    stored["D_cm2_s"] = old["D_cm2_s"] * 1.001
    other.write_text(json.dumps(stored))
    (tmp_path / "m" / "x_700K.npz").write_bytes((tmp_path / "m" / "x_600K.npz").read_bytes())
    before = other.read_text()
    with pytest.raises(ValueError, match=r"x_700K\.json: D_cm2_s .* in the record, .* from the trajectory"):
        _cli("--rescore", "--out", tmp_path)
    assert other.read_text() == before
    # the record that does belong to its trajectory is rescored all the same
    assert "1 rescored, 0 without a trajectory, 1 failed runs, 1 refused" in capsys.readouterr().out
    assert "msd_max_A2" in json.loads((tmp_path / "m" / "x_600K.json").read_text())
    # a flag that decides whether the run enters a fit must not change either
    stored.update(D_cm2_s=old["D_cm2_s"], framework_flows=True)
    other.write_text(json.dumps(stored))
    done = diffusion.rescore(tmp_path)
    assert done["rescored"] == 1 and "framework_flows True in the record" in done["refused"][0]
    assert json.loads(other.read_text()) == stored


def test_a_record_of_another_model_than_its_folder_is_refused(tmp_path):
    _run_directory(tmp_path)
    # a JSON file that is not a record is passed over, whatever it holds
    (tmp_path / "m" / "notes.json").write_text(json.dumps({"hop_A": 3.0}))
    assert [path.name for path, _ in diffusion.records(tmp_path)] == [
        "x_600K.json",
        "x_700K.json",
        "x_800K.json",
    ]
    # the same records in a folder of another name would be lost to the tables without a word
    (tmp_path / "m").rename(tmp_path / "m_s1")
    for command in ("--summary", "--rescore"):
        with pytest.raises(ValueError, match=r"m_s1/x_600K\.json: the record is of the model 'm'"):
            _cli(command, "--labels", "m_s1", "--out", tmp_path, "--tables", tmp_path / "tables")
    assert "msd_max_A2" not in json.loads((tmp_path / "m_s1" / "x_600K.json").read_text())


def test_atoms_that_only_vibrate_are_not_diffusive():
    pos, numbers, cell, frame_ps = _walk(d_a2_ps=1e-4)
    s = diffusion.score_run(pos, numbers, cell, frame_ps)
    assert not s["diffusive"]


def test_the_arrhenius_fit_returns_the_activation_energy():
    t = np.array([600.0, 700.0, 800.0, 900.0])
    d = 1e-3 * np.exp(-0.25 / (diffusion.KB_EV * t))
    fit = diffusion.arrhenius(t, d)
    assert fit["Ea_eV"] == pytest.approx(0.25, rel=1e-9)
    assert fit["Ea_err_eV"] < 1e-9
    assert fit["D300_cm2_s"] == pytest.approx(1e-3 * np.exp(-0.25 / (diffusion.KB_EV * 300)), rel=1e-9)


def test_nernst_einstein_conductivity():
    # 160 Li in 4000 A^3 with D = 1e-6 cm^2/s at 300 K
    n = 160 / 4000e-30
    expected = n * (1.602176634e-19) ** 2 * 1e-10 / (1.380649e-23 * 300) * 10
    assert diffusion.conductivity_mS_cm(160, 4000.0, 1e-6, 300.0) == pytest.approx(expected)
    assert expected == pytest.approx(247.8, rel=1e-3)


def test_only_usable_runs_enter_the_fit():
    base = {"model": "m", "id": "x", "n_mobile": 10, "volume_A3": 1000.0, "framework_flows": False}
    rows = [
        {
            **base,
            "temperature_K": t,
            "D_cm2_s": 1e-3 * np.exp(-0.3 / (diffusion.KB_EV * t)),
            "diffusive": True,
        }
        for t in (600.0, 700.0, 800.0)
    ]
    rows.append({**base, "temperature_K": 900.0, "D_cm2_s": 1.0, "diffusive": True, "framework_flows": True})
    (summary,) = diffusion.aggregate(rows)
    assert summary["Ea_eV"] == pytest.approx(0.3)
    assert summary["temperatures_fitted_K"] == [600.0, 700.0, 800.0]
    assert summary["n_framework_flows"] == 1
    failed = diffusion.aggregate(rows[:2] + [{**base, "temperature_K": 800.0, "error": "diverged"}])[0]
    assert failed["Ea_eV"] is None and failed["n_failed"] == 1


def test_structures_are_repeated_to_at_least_200_atoms(tmp_path):
    from ase.io import write

    cells = []
    for name, symbol in (("a", "Cu"), ("b", "Al")):
        atoms = bulk(symbol, cubic=True)
        atoms.info.update(name=name, material_id=f"mp-{name}")
        cells.append(atoms)
    write(tmp_path / "s.extxyz", cells, format="extxyz")
    (b,) = diffusion.read_structures(str(tmp_path / "s.extxyz"), ["b"])
    assert len(b) >= diffusion.MIN_ATOMS and b.info["name"] == "b" and b.info["material_id"] == "mp-b"


def test_the_md_keeps_its_temperature_and_saves_every_frame():
    atoms = bulk("Cu", cubic=True).repeat(3)
    frames = diffusion.molecular_dynamics(atoms, EMT(), 300.0, equilibrate_ps=0.2, production_ps=0.5)
    n = round(0.5e3 / diffusion.DT_FS / diffusion.SAVE_EVERY) + 1
    assert frames["positions"].shape == (n, len(atoms), 3)
    assert frames["positions"].dtype == np.float32
    assert 150 < frames["temperature_K"].mean() < 450


def test_replicas_differ_only_in_their_initial_velocities():
    atoms = bulk("Cu", cubic=True).repeat(2)
    runs = [
        diffusion.molecular_dynamics(atoms, EMT(), 300.0, equilibrate_ps=0.05, production_ps=0.1, seed=s)
        for s in (0, 0, 1)
    ]
    assert np.array_equal(runs[0]["positions"], runs[1]["positions"])
    assert not np.array_equal(runs[0]["positions"], runs[2]["positions"])


def test_the_protocol_adds_the_lower_temperatures_of_two_materials():
    assert diffusion.protocol_temperatures("LGPS") == [600.0, 700.0, 800.0, 900.0]
    assert diffusion.protocol_temperatures("Li7P3S11") == [500.0, 550.0, 600.0, 700.0, 800.0, 900.0]
    assert diffusion.protocol_temperatures("beta-Li3PS4") == [500.0, 550.0, 600.0, 650.0, 700.0, 800.0, 900.0]
    assert sum(len(diffusion.protocol_temperatures(m)) for m in diffusion.MATERIALS) == 25


def _aimd_table(path, rows):
    path.write_text("id,T_K,a_A,b_A,c_A,D_cm2_s\n" + "".join(f"x,{r}\n" for r in rows))
    return str(path)


def test_structures_are_strained_to_the_cells_of_aimd_runs(tmp_path):
    from ase import Atoms
    from ase.io import read, write

    atoms = Atoms("LiS", positions=[[0.0, 0.0, 0.0], [3.0, 2.0, 1.0]], cell=[6.0, 8.0, 13.0], pbc=True)
    atoms.info.update(name="x", material_id="mp-x")
    write(tmp_path / "s.extxyz", [atoms], format="extxyz")
    # the AIMD runs of one temperature share one cell; the lengths come in the reference's own order
    table = _aimd_table(
        tmp_path / "t.csv",
        ["500,13.1,8.4,6.3,1e-6"] * 3 + ["550,13.15,8.45,6.35,3e-6"] + ["600,13.2,8.5,6.4,5e-6"] * 3,
    )
    diffusion.aimd_cells(str(tmp_path / "s.extxyz"), table, tmp_path / "o.extxyz")
    # a cell is written for the temperatures with at least three AIMD runs, unless asked otherwise
    cold, warm = read(tmp_path / "o.extxyz", index=":")
    diffusion.aimd_cells(str(tmp_path / "s.extxyz"), table, tmp_path / "all.extxyz", min_runs=1)
    assert [a.info["temperature_K"] for a in read(tmp_path / "all.extxyz", index=":")] == [500, 550, 600]
    with pytest.raises(ValueError, match="no temperature has 4 AIMD runs"):
        diffusion.aimd_cells(str(tmp_path / "s.extxyz"), table, tmp_path / "none.extxyz", min_runs=4)
    assert np.allclose(cold.cell.lengths(), [6.3, 8.4, 13.1])
    assert np.allclose(warm.cell.lengths(), [6.4, 8.5, 13.2])
    assert np.allclose(cold.get_scaled_positions(), atoms.get_scaled_positions())
    assert cold.info["name"] == "x" + diffusion.AIMD_CELL and cold.info["material_id"] == "mp-x"
    # such a cell is run at the temperature of its AIMD run only
    assert diffusion.run_temperatures(cold, None) == [500.0]
    assert diffusion.run_temperatures(warm, None) == [600.0]
    assert diffusion.run_temperatures(atoms, None) == diffusion.protocol_temperatures("x")
    assert diffusion.run_temperatures(atoms, [700.0]) == [700.0]
    # requested temperatures select among the cells; they do not send every cell to every temperature
    assert diffusion.run_temperatures(cold, [700.0]) == []
    assert diffusion.run_temperatures(cold, [500.2, 700.0]) == [500.0]
    stems = [(a.info["name"], t) for a in (cold, warm) for t in diffusion.run_temperatures(a, [500.0, 600.0])]
    assert stems == [("x" + diffusion.AIMD_CELL, 500.0), ("x" + diffusion.AIMD_CELL, 600.0)]


def test_the_documented_command_writes_the_aimd_cells_that_were_run(tmp_path):
    from ase import Atoms
    from ase.io import read, write

    table = Path(__file__).parents[1] / "results/diffusion/literature_aimd_D.csv"
    if not table.exists():
        pytest.skip("the table of AIMD runs is not part of this checkout")
    atoms = Atoms("LiS", positions=[[0.0, 0.0, 0.0], [3.0, 2.0, 1.0]], cell=[6.2, 8.2, 12.9], pbc=True)
    atoms.info.update(name="beta-Li3PS4", material_id="mp-x")
    write(tmp_path / "s.extxyz", [atoms], format="extxyz")
    _cli("--aimd-cells", table, "--structures", tmp_path / "s.extxyz", "--write", tmp_path / "o.extxyz")
    cells = read(tmp_path / "o.extxyz", index=":")
    assert [a.info["temperature_K"] for a in cells] == [498, 548, 598, 648]


def test_a_cell_that_does_not_correspond_to_the_aimd_cell_is_refused(tmp_path):
    from ase import Atoms
    from ase.io import write

    atoms = Atoms("LiS", positions=[[0.0, 0.0, 0.0], [3.0, 2.0, 1.0]], cell=[6.0, 8.0, 13.0], pbc=True)
    atoms.info.update(name="x", material_id="mp-x")
    write(tmp_path / "s.extxyz", [atoms], format="extxyz")
    with pytest.raises(ValueError, match="strain"):
        diffusion.aimd_cells(
            str(tmp_path / "s.extxyz"),
            _aimd_table(tmp_path / "t.csv", ["500,13.1,9.4,6.3,1e-6"] * 3),
            tmp_path / "o",
        )
    atoms.set_cell([6.0, 8.0, 13.0, 90.0, 90.0, 100.0], scale_atoms=True)
    write(tmp_path / "s.extxyz", [atoms], format="extxyz")
    with pytest.raises(ValueError, match="orthorhombic"):
        diffusion.aimd_cells(
            str(tmp_path / "s.extxyz"),
            _aimd_table(tmp_path / "t.csv", ["500,13.1,8.4,6.3,1e-6"] * 3),
            tmp_path / "o",
        )


def test_a_run_that_overheats_or_collapses_is_stopped():
    atoms = bulk("Cu", cubic=True).repeat(2)
    atoms.calc = EMT()
    atoms.set_velocities(np.full((len(atoms), 3), 0.5))  # far above any target
    with pytest.raises(diffusion.Diverged, match="temperature"):
        diffusion._check(atoms, 300.0)
    atoms.set_velocities(np.zeros((len(atoms), 3)))
    atoms.positions[1] = atoms.positions[0] + [0.3, 0.0, 0.0]
    with pytest.raises(diffusion.Diverged, match="closer"):
        diffusion._check(atoms, 300.0)
