"""Data scaling and the level-of-theory table: the statistics on hand-made rows, and
the numbers of the result files."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from envtok_mace.analysis import scaling, theory_level

RESULTS = Path(__file__).parents[1] / "results"
ARCHIVE = Path.home() / "AI4SSB_data/mace-envtok/zenodo_benchmarks/benchmarks/matcalc"


def _rows(values):
    return [
        {"selection": "random", "training_atoms": atoms, **{m: v for m in scaling.METRICS}}
        for atoms, seeds in values.items()
        for v in seeds
    ]


def test_seed_statistics_and_the_saturation_rule():
    stats = scaling.seed_statistics(
        _rows({1e6: (90.0, 92.0, 88.0, 90.0), 2e6: (66.0, 64.0, 65.0, 65.0), 6e6: (65, 66, 64, 65)})
    )
    eform = {s["training_atoms"]: s for s in stats if s["metric"] == "eform_mae_meV_per_atom"}
    assert eform[1e6]["mean"] == 90.0 and eform[1e6]["sd"] == pytest.approx(np.std([90, 92, 88, 90], ddof=1))
    assert eform[1e6]["difference_from_largest"] == 25.0 and not eform[1e6]["within_one_sd_of_largest"]
    assert eform[2e6]["within_one_sd_of_largest"] and eform[6e6]["within_one_sd_of_largest"]


def test_elements_are_grouped_by_where_hubbard_u_applies():
    assert [theory_level.group(s) for s in ("Ni", "W", "O", "F", "S", "Li")] == [
        "u_metal",
        "u_metal",
        "o_f",
        "o_f",
        "other",
        "other",
    ]


def _element(model, domain, z, symbol, n, force, energy):
    return {
        "model": model,
        "domain": domain,
        "Z": str(z),
        "symbol": symbol,
        "n_atoms": str(n),
        "force_mae_meV_per_A": str(force),
        "energy_mae_meV_per_atom": str(energy),
    }


def test_the_element_table_sets_matpes_bulk_against_heldout_omat24():
    matpes = [
        _element("a", "bulk", 28, "Ni", 5000, 200.0, 270.0),
        _element("a", "bulk", 16, "S", 5000, 90.0, 60.0),
        _element("a", "all", 16, "S", 9000, 999.0, 999.0),  # another domain is not used
        _element("a", "bulk", 2, "He", 50, 150.0, 400.0),  # no row on OMat24: left out
    ]
    omat = [
        _element("a", "all", 28, "Ni", 8000, 100.0, 30.0),
        _element("a", "all", 16, "S", 8000, 100.0, 20.0),
    ]
    rows, models = theory_level.element_rows(matpes, omat)
    assert models == ["a"] and [r["symbol"] for r in rows] == ["S", "Ni"]
    nickel = rows[1]
    assert (nickel["group"], nickel["energy_ratio_a"], nickel["force_ratio_a"]) == ("u_metal", 9.0, 2.0)
    assert rows[0]["force_ratio_a"] == 0.9


def test_the_summary_sets_every_matpes_number_against_heldout_omat24():
    # symbol: Z, atoms and force MAE on MatPES bulk, then the energy MAE of models a and b on
    # MatPES bulk and on held-out OMat24, where every force MAE is 100
    table = {
        "Li": (3, 5000, 50.0, (200.0, 400.0), (20.0, 30.0)),
        "O": (8, 5000, 90.0, (400.0, 800.0), (40.0, 40.0)),
        "S": (16, 5000, 90.0, (100.0, 200.0), (10.0, 10.0)),
        "Ni": (28, 5000, 200.0, (300.0, 600.0), (30.0, 20.0)),
        "Kr": (36, 50, 90.0, (5.0, 900.0), (50.0, 1.0)),  # too few atoms: in no statistic
    }
    matpes, omat = [], []
    for i, model in enumerate("ab"):
        for symbol, (z, n, force, on_matpes, on_omat) in table.items():
            matpes.append(_element(model, "bulk", z, symbol, n, force, on_matpes[i]))
            omat.append(_element(model, "all", z, symbol, 8000, 100.0, on_omat[i]))
    s = theory_level.summarise(*theory_level.element_rows(matpes, omat))
    assert s["n_elements"] == 4 and s["n_elements_by_group"] == {"u_metal": 1, "o_f": 1, "other": 2}
    # b is twice a on MatPES bulk; on held-out OMat24 the two models swap Li and Ni
    assert s["per_element_energy_mae_pearson_r_between_models"] == {
        "a vs b": pytest.approx({"matpes_bulk": 1.0, "heldout_omat24": 0.8})
    }
    medians = s["median_per_element_energy_mae_meV_per_atom"]["a"]
    assert medians["matpes_bulk"] == {"u_metal": 300.0, "o_f": 400.0, "other": 150.0}
    assert medians["heldout_omat24"] == {"u_metal": 30.0, "o_f": 40.0, "other": 15.0}
    energy, force = (
        s[f"per_element_{q}_mae_ratio_matpes_bulk_over_heldout_omat24"]["a"] for q in ("energy", "force")
    )
    assert (energy["n_elements_above_1"], energy["min"], energy["max"]) == (4, 10.0, 10.0)
    assert (force["n_elements_above_1"], force["min"], force["median"], force["max"]) == (1, 0.5, 0.9, 2.0)
    assert (force["median_u_metals_o_f"], force["median_other"]) == pytest.approx((1.45, 0.7))


def test_the_pooled_error_is_that_of_matpes_bulk_and_of_heldout_omat24():
    def summary(**domains):
        return {"models": {"a": {"domains": {d: {"energy": v, "force": 2 * v} for d, v in domains.items()}}}}

    whole = summary(all=999.0, bulk=120.0), summary(all=24.0)
    assert theory_level.pooled_mae(*whole, ["a"], "energy") == {
        "a": {
            "matpes_bulk": 120.0,
            "heldout_omat24": 24.0,
            "matpes_bulk_minus_heldout_omat24": 96.0,
            "matpes_bulk_over_heldout_omat24": 5.0,
        }
    }
    assert theory_level.pooled_mae(*whole, ["a"], "force")["a"]["matpes_bulk_minus_heldout_omat24"] == 192.0


def test_the_force_error_of_heldout_omat24_is_reweighted_to_the_elements_of_matpes_bulk():
    matpes = [
        _element("a", "bulk", 8, "O", 3000, 210.0, 300.0),
        _element("a", "bulk", 3, "Li", 1000, 30.0, 200.0),
    ]
    omat = [
        _element("a", "all", 8, "O", 1000, 200.0, 40.0),
        _element("a", "all", 3, "Li", 9000, 40.0, 20.0),
    ]
    rows, models = theory_level.element_rows(matpes, omat)
    # held-out OMat24 by its own atoms: 0.1 * 200 + 0.9 * 40 = 56; by those of MatPES bulk:
    assert theory_level.force_mae_at_matpes_bulk_composition(rows, models) == {
        "a": pytest.approx(0.75 * 200.0 + 0.25 * 40.0)
    }


# ------------------------------------------------- the numbers of the result files
def test_the_random_subsets_improve_with_size_and_envtok_sits_at_the_largest():
    path = RESULTS / "matcalc/data_scaling.csv"
    if not path.exists():
        pytest.skip("results/matcalc/data_scaling.csv has not been written")
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    eform = {r["label"]: float(r["eform_mae_meV_per_atom"]) for r in rows}
    assert [round(eform[k], 1) for k in ("authors_envtok", "authors_direct", "mace_omat0", "ours")] == [
        62.7,
        74.3,
        56.0,
        62.9,
    ]
    by_size = {}
    for r in rows:
        if r["selection"] == "random":
            by_size.setdefault(float(r["training_atoms"]), []).append(float(r["eform_mae_meV_per_atom"]))
    means = [np.mean(v) for _, v in sorted(by_size.items())]
    assert [round(m, 1) for m in means] == [90.1, 77.3, 65.5]


@pytest.mark.skipif(not ARCHIVE.exists(), reason="the authors' MatCalc outputs are not on this machine")
def test_scoring_the_archive_reproduces_the_published_summary():
    published = json.loads((RESULTS / "matcalc/matcalc_summary.json").read_text())["quantities"]
    rows = {r["label"]: r for r in scaling.rows_from_archive(ARCHIVE, RESULTS)}
    for label, model in (
        ("authors_envtok", "authors_envtok"),
        ("authors_direct", "authors_direct"),
        ("rdm3_6.5M", "rdm3"),
    ):
        assert rows[label]["eform_mae_meV_per_atom"] == pytest.approx(
            1e3 * published["eform"]["models"][model]["mean"]
        )
        assert rows[label]["gvrh_median_signed_pct"] == pytest.approx(
            published["gvrh"]["models"][model]["median"]
        )


def test_the_energy_error_on_matpes_is_larger_than_on_heldout_omat24_in_every_model():
    path = RESULTS / "accuracy/matpes/element_offsets_summary.json"
    if not path.exists():
        pytest.skip("the element offsets have not been written")
    s = json.loads(path.read_text())
    models = ("ours", "authors_envtok", "mace_omat0")
    pooled = s["pooled_energy_mae_meV_per_atom"]
    assert [pooled[m]["matpes_bulk"] for m in models] == pytest.approx([128.5, 130.3, 118.0], abs=0.06)
    assert [pooled[m]["heldout_omat24"] for m in models] == pytest.approx([24.6, 25.5, 17.5], abs=0.06)
    # training on all of OMat24 leaves the excess on MatPES bulk where it was
    assert [pooled[m]["matpes_bulk_minus_heldout_omat24"] for m in models] == pytest.approx(
        [103.9, 104.8, 100.6], abs=0.06
    )
    assert s["n_elements"] == 63
    for model in models:
        on_matpes, on_omat = (
            s["median_per_element_energy_mae_meV_per_atom"][model][k]
            for k in ("matpes_bulk", "heldout_omat24")
        )
        assert on_matpes["u_metal"] > 2.5 * on_matpes["other"] and on_matpes["o_f"] > 4 * on_matpes["other"]
        assert on_omat["other"] < on_omat["u_metal"] < on_omat["o_f"] < 2 * on_omat["other"], model
        energy, force = (
            s[f"per_element_{q}_mae_ratio_matpes_bulk_over_heldout_omat24"][model]
            for q in ("energy", "force")
        )
        assert energy["n_elements_above_1"] == 63 and energy["min"] > 1.4 and 3.3 < energy["median"] < 4.2
        assert force["n_elements_above_1"] <= 16 and 0.84 < force["median"] < 0.89
    with (RESULTS / "accuracy/matpes/element_offsets.csv").open() as fh:
        rows = {r["symbol"]: r for r in csv.DictReader(fh)}
    expected = {"Ni": (268, 271, 261), "W": (380, 382, 363), "O": (341, 344, 326), "S": (64, 67, 49)}
    for symbol, values in expected.items():
        got = [float(rows[symbol][f"energy_mae_matpes_{m}"]) for m in models]
        assert got == pytest.approx(values, abs=0.6)


def test_the_models_agree_on_the_hard_elements_on_heldout_omat24_as_well():
    path = RESULTS / "accuracy/matpes/element_offsets_summary.json"
    if not path.exists():
        pytest.skip("the element offsets have not been written")
    s = json.loads(path.read_text())
    pearson = s["per_element_energy_mae_pearson_r_between_models"]
    assert list(pearson) == ["ours vs authors_envtok", "ours vs mace_omat0", "authors_envtok vs mace_omat0"]
    assert [v["matpes_bulk"] for v in pearson.values()] == pytest.approx([0.9999, 0.9987, 0.9985], abs=5e-5)
    assert [v["heldout_omat24"] for v in pearson.values()] == pytest.approx(
        [0.9959, 0.9600, 0.9510], abs=5e-5
    )
    # both are over the elements of the table with enough atoms on MatPES bulk
    with (RESULTS / "accuracy/matpes/element_offsets.csv").open() as fh:
        kept = [
            row
            for row in csv.DictReader(fh)
            if int(row["n_atoms_matpes_bulk"]) >= s["min_atoms_on_matpes_bulk"]
        ]
    for name, tag in theory_level.TEST_SETS.items():
        x, y = ([float(row[f"energy_mae_{tag}_{m}"]) for row in kept] for m in ("ours", "mace_omat0"))
        assert pearson["ours vs mace_omat0"][name] == pytest.approx(np.corrcoef(x, y)[0, 1], abs=1e-5)


def test_the_composition_of_matpes_bulk_accounts_for_its_force_error_in_the_envtok_models():
    path = RESULTS / "accuracy/matpes/element_offsets_summary.json"
    if not path.exists():
        pytest.skip("the element offsets have not been written")
    s = json.loads(path.read_text())
    models = ("ours", "authors_envtok", "mace_omat0")
    pooled = s["pooled_force_mae_meV_per_A"]
    assert [pooled[m]["matpes_bulk"] for m in models] == pytest.approx([143.3, 148.6, 126.4], abs=0.06)
    assert [pooled[m]["heldout_omat24"] for m in models] == pytest.approx([109.4, 112.1, 84.5], abs=0.06)
    matched = s["heldout_omat24_force_mae_at_matpes_bulk_composition_meV_per_A"]
    assert [matched[m] for m in models] == pytest.approx([143.8, 148.0, 106.1], abs=0.06)
    # the force MAE of a test set is the average of the per-element ones over its atoms, up
    # to the 132 atoms of He on MatPES bulk, an element that held-out OMat24 does not have
    with (RESULTS / "accuracy/matpes/element_offsets.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    for tag, name, atoms in (
        ("matpes", "matpes_bulk", "matpes_bulk"),
        ("omat24", "heldout_omat24", "omat24"),
    ):
        own = np.average(
            [float(r[f"force_mae_{tag}_ours"]) for r in rows],
            weights=[int(r[f"n_atoms_{atoms}"]) for r in rows],
        )
        assert own == pytest.approx(pooled["ours"][name], abs=0.01)
