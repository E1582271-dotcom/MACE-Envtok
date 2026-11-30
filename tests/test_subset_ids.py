"""`envtok-mace subset --ids`: one of several training subsets out of a shared Frames file."""

import argparse

import numpy as np
import pytest

from envtok_mace.data import subset
from envtok_mace.data.frames import Frames


def _args(**kwargs):
    parser = argparse.ArgumentParser()
    subset.add_arguments(parser)
    argv = []
    for key, value in kwargs.items():
        flag = "--" + key.replace("_", "-")
        argv += [flag] if value is True else [flag, str(value)]
    return parser.parse_args(argv)


@pytest.fixture
def src(val40, tmp_path):
    path = tmp_path / "all.h5"
    val40.save(path)
    return path


def _write_ids(path, sids, trailing_newline=True):
    path.write_text("\n".join(sids) + ("\n" if trailing_newline else ""))
    return path


def test_ids_keep_the_named_frames_in_file_order(val40, src, tmp_path):
    picked = [7, 2, 31]
    # the authors' random lists end without a newline
    ids = _write_ids(tmp_path / "ids.txt", [str(val40.sid[i]) for i in picked], trailing_newline=False)
    dst = tmp_path / "sub.h5"
    subset.run(_args(src=src, dst=dst, ids=ids, expect=3))
    sub = Frames.load(dst)
    assert sub.sid.tolist() == [val40.sid[i] for i in sorted(picked)]
    for k, i in enumerate(sorted(picked)):
        a, b = sub.get(k), val40.get(i)
        np.testing.assert_array_equal(a["positions"], b["positions"])
        np.testing.assert_array_equal(a["forces"], b["forces"])
        assert a["energy"] == b["energy"]
    assert sub.attrs["ids_file"] == str(ids)


def test_a_missing_id_is_an_error(val40, src, tmp_path):
    ids = _write_ids(tmp_path / "ids.txt", [str(val40.sid[0]), "not_a_structure"])
    with pytest.raises(ValueError, match="1 requested ids are not in the file"):
        subset.run(_args(src=src, dst=tmp_path / "sub.h5", ids=ids))


def test_a_repeated_id_is_an_error(val40, src, tmp_path):
    ids = _write_ids(tmp_path / "ids.txt", [str(val40.sid[0])] * 2)
    with pytest.raises(ValueError, match="listed more than once"):
        subset.run(_args(src=src, dst=tmp_path / "sub.h5", ids=ids))


def test_expect_checks_the_number_of_frames(val40, src, tmp_path):
    ids = _write_ids(tmp_path / "ids.txt", [str(s) for s in val40.sid[:5]])
    with pytest.raises(SystemExit, match="expected 4 frames, selected 5"):
        subset.run(_args(src=src, dst=tmp_path / "sub.h5", ids=ids, expect=4))
    assert not (tmp_path / "sub.h5").exists()


def test_fraction_and_ids_exclude_each_other(src, tmp_path):
    ids = _write_ids(tmp_path / "ids.txt", ["x"])
    with pytest.raises(SystemExit, match="exactly one"):
        subset.run(_args(src=src, dst=tmp_path / "sub.h5"))
    with pytest.raises(SystemExit, match="exactly one"):
        subset.run(_args(src=src, dst=tmp_path / "sub.h5", ids=ids, fraction=0.5))


def test_fraction_still_writes_a_stratified_subset(val40, src, tmp_path):
    dst = tmp_path / "half.h5"
    subset.run(_args(src=src, dst=dst, fraction=0.5, seed=0))
    half = Frames.load(dst)
    assert 0 < len(half) < len(val40)
    assert half.attrs["subset_fraction"] == 0.5
