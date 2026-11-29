"""Subset census: ids, overlaps and the relabelling proxy on small inputs with known
answers, and the counts of the published id lists."""

import csv
from pathlib import Path

import numpy as np
import pytest

from envtok_mace.analysis import subsets

ROOT = Path(__file__).parents[1]


def _sid(parent, formula="ABC3", spg=221, source="rattled-relax", tail="k4hb18_23"):
    middle = "0_0" if source.startswith("rattled-") and source != "rattled-relax" else "0"
    return f"agm{parent:09d}_{formula}_0_spg{spg}_{middle}_{source}_{tail}"


def test_an_id_is_read_wherever_its_sub_dataset_stands():
    assert subsets.parse("agm002493213_ABC3_0_spg221_0_aimd-from-PBE-1000-nvt_k4hb18_23") == (
        "agm002493213",
        "ABC3",
        "spg221",
        "aimd-from-PBE-1000-nvt",
    )
    # rattled ids carry one more counter, and "subsampled" is its own sub-dataset
    assert subsets.parse("agm005168144_ABC2D5_209_spg123_2_0_rattled-1000-subsampled_heyj7q")[2:] == (
        "spg123",
        "rattled-1000-subsampled",
    )
    for bad in ("mp-1234", "agm1_ABC_0_spg1_0_unknown-set_x_1", "agm1_ABC_0_0_rattled-300_x"):
        with pytest.raises(ValueError, match="not an OMat24 structure id"):
            subsets.parse(bad)


def test_the_census_counts_parents_prototypes_and_steps():
    ids = {
        "a": [_sid(1, tail="x_1"), _sid(1, tail="x_2"), _sid(2, "AB", 225), _sid(3, "AB", 225)],
        "rdm1": [_sid(4), _sid(5)],
        "rdm2": [_sid(6), _sid(7)],
    }
    a = subsets.census(ids)[0]
    assert (a["structures"], a["parents"], a["frames_per_parent_max"]) == (4, 3, 2)
    assert a["labels_relative_to_random"] == 2.0 and a["steps_per_epoch"] == 0
    assert (a["anonymous_formulas"], a["space_groups"]) == (2, 2)
    assert a["space_groups_effective"] == pytest.approx(2.0)  # two space groups, used equally
    assert subsets.effective_number([9, 1]) == pytest.approx(np.exp(-(0.9 * np.log(0.9) + 0.1 * np.log(0.1))))


def test_sub_dataset_shares_and_their_groups():
    ids = {
        "a": [
            _sid(1, source="aimd-from-PBE-3000-npt"),
            _sid(2, source="aimd-from-PBE-3000-nvt"),
            _sid(3),
            _sid(4),
        ]
    }
    rows = {
        r["source"]: r
        for r in subsets.sources(ids, {"a": {"aimd-from-PBE-3000-npt": 60, "rattled-relax": 40}})
    }
    assert rows["aimd-3000"]["structure_share"] == 0.5 and rows["rattled-relax"]["structure_share"] == 0.5
    assert rows["aimd-3000"]["atom_share"] == 0.6 and rows["aimd-1000"]["structures"] == 0


def test_overlap_is_set_against_chance_and_reserved_ids_are_kept_out_of_it():
    reserved = [_sid(i) for i in range(5)]
    ids = {
        "a": [_sid(i) for i in range(100, 200)],
        "rdm1": reserved + [_sid(i) for i in range(150, 245)],
        "rdm2": reserved + [_sid(i) for i in range(240, 335)],
        # a third draw tells the ids placed in every random subset from a chance overlap of two
        "rdm3": reserved + [_sid(i) for i in range(400, 495)],
    }
    rows = {(r["first"], r["second"]): r for r in subsets.overlap(ids, 1000)}
    assert rows["a", "rdm1"]["shared"] == 50 and rows["a", "rdm1"]["expected_by_chance"] == pytest.approx(
        10.0
    )
    both = rows["rdm1", "rdm2"]
    assert both["shared"] == 10 and both["shared_by_construction"] == 5
    assert both["expected_by_chance"] == pytest.approx(5 + 95 * 95 / 995)


def test_the_kpoint_mesh_follows_the_vasp_rule():
    cells = np.array([np.diag([5.0, 5.0, 5.0]), np.diag([3.0, 3.0, 40.0]), np.diag([30.0, 30.0, 30.0])])
    # |b| = 2 pi / a: 1.2566 -> 6 points at 0.22 per A; 2.094 -> 10; 0.157 and 0.209 -> 1
    assert subsets.kpoints(cells, 0.22).tolist() == [216, 100, 1]
    # a sheared cell has the reciprocal lengths of its own vectors, not of its edge lengths
    sheared = np.array([[[5.0, 0.0, 0.0], [5.0, 5.0, 0.0], [0.0, 0.0, 5.0]]])
    b = 2 * np.pi * np.array([np.sqrt(2) / 5, 1 / 5, 1 / 5])
    assert subsets.kpoints(sheared, 0.22)[0] == np.prod(np.ceil(b / 0.22))


def test_structure_tables_give_atoms_cells_forces_and_the_cost_proxy():
    # two small cells for "a"; one large cell for each random subset
    natoms = np.array([2, 4, 16, 16])
    frames = {
        "sid": np.array([_sid(1), _sid(2), _sid(3), _sid(4)], dtype=object),
        "source": np.array(["rattled-relax"] * 4, dtype=object),
        "natoms": natoms,
        "numbers": np.array([3] * 2 + [16] * 4 + [3] * 32, dtype=np.uint8),
        "force_norm": np.concatenate([[0.5, 6.0], np.full(4, 0.05), np.full(32, 2.0)]),
        "cell": np.array([np.diag([5.0] * 3), np.diag([5.0] * 3), np.diag([30.0] * 3), np.diag([30.0] * 3)]),
    }
    ids = {"a": [_sid(1), _sid(2)], "rdm1": [_sid(3)], "rdm2": [_sid(4)], "absent": [_sid(9)]}
    t = subsets.structure_tables(frames, ids, 0.22)
    a = t["atoms"][0]
    assert (a["subset"], a["structures"], a["atoms"], a["atoms_per_structure_mean"]) == ("a", 2, 6, 3.0)
    assert [x["subset"] for x in t["atoms"]] == ["a", "rdm1", "rdm2"]  # no structures were given for "absent"
    force = t["forces"][0]
    assert (
        force["share_above_5_eV_per_A"] == pytest.approx(1 / 6) and force["share_above_0.1_eV_per_A"] == 2 / 6
    )
    assert {(e["element"], e["atoms"]) for e in t["elements"] if e["subset"] == "a"} == {("Li", 2), ("S", 4)}
    cost = t["relabel_cost"][0]
    assert cost["kpoints"] == 432 and cost["k_N2"] == 216 * (4 + 16) and cost["k_N3"] == 216 * (8 + 64)
    assert cost["k2_N3"] == 216**2 * (8 + 64)
    # against one 16-atom cell at the Gamma point
    assert (
        cost["calculations_relative_to_random"] == 2.0 and cost["k_N3_relative_to_random"] == 216 * 72 / 16**3
    )
    assert a["force_labels_relative_to_random"] == 6 / 16
    bins = {(c["atoms_from"], c["atoms_to"]): c["structure_share"] for c in t["cells"] if c["subset"] == "a"}
    assert bins[2, 2] == 0.5 and bins[4, 4] == 0.5 and bins[101, None] == 0.0
    with pytest.raises(ValueError, match="are not in the frames"):
        subsets.structure_tables(frames, {"a": [_sid(1), _sid(9)]}, 0.22)


# -------------------------------------------------- the published lists and tables
def _table(name):
    path = ROOT / "results/subsets" / name
    if not path.exists():
        pytest.skip("results/subsets has not been written")
    with path.open() as fh:
        return list(csv.DictReader(fh))


def test_the_census_of_the_published_subsets():
    rows = {r["subset"]: r for r in _table("census.csv")}
    assert [int(rows[k]["structures"]) for k in rows] == [795721, 458754, 356249, 356249, 356249, 356247]
    assert [int(rows[k]["parents"]) for k in ("envtok", "direct", "rdm1")] == [563262, 271354, 310548]
    assert [int(rows[k]["steps_per_epoch"]) for k in ("envtok", "direct", "rdm1")] == [777, 448, 347]
    assert float(rows["envtok"]["labels_relative_to_random"]) == pytest.approx(2.2336, abs=1e-4)
    assert [int(rows[k]["space_groups"]) for k in ("envtok", "direct", "rdm1")] == [184, 197, 201]
    if rows["envtok"].get("atoms"):  # written when the structures were at hand
        assert [int(rows[k]["atoms"]) for k in ("envtok", "direct", "rdm3")] == [6566253, 6532238, 6496886]
        assert float(rows["envtok"]["atoms_per_structure_mean"]) == pytest.approx(8.252, abs=1e-3)


def test_sub_dataset_shares_overlaps_and_redundancy():
    share = {(r["subset"], r["source"]): float(r["structure_share"]) for r in _table("sources.csv")}
    assert share["envtok", "aimd-3000"] == pytest.approx(0.0032, abs=5e-5)
    assert share["direct", "aimd-3000"] == pytest.approx(0.0869, abs=5e-5)
    assert all(0.1410 < share[s, "aimd-3000"] < 0.1425 for s in subsets.SEEDS)
    assert share["envtok", "rattled-relax"] == pytest.approx(0.1779, abs=5e-5)
    pair = {(r["first"], r["second"]): r for r in _table("overlap.csv")}
    assert int(pair["envtok", "direct"]["shared"]) == 6191
    assert float(pair["envtok", "direct"]["expected_by_chance"]) == pytest.approx(5647, abs=1)
    assert int(pair["rdm1", "rdm2"]["shared_by_construction"]) == 35
    hot = next(r for r in _table("redundancy_by_source.csv") if r["source"] == "aimd-from-PBE-3000-npt")
    assert float(hot["force_mae_meV_per_A_ours"]) == pytest.approx(104.0, abs=0.05)
    total = sum(
        float(r["heldout_atom_share"]) for r in _table("redundancy_by_source.csv") if "3000" in r["source"]
    )
    assert total == pytest.approx(0.5198, abs=1e-4)


@pytest.mark.skipif(not (ROOT / subsets.LISTS_DIR).exists(), reason="the authors' id lists are not here")
def test_every_published_id_can_be_read():
    for name in subsets.LISTS.values():
        ids = subsets.read_ids(ROOT / subsets.LISTS_DIR / name)
        assert all(subsets.parse(s)[3] in subsets.SOURCES for s in ids[::997])
