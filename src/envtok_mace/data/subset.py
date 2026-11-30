"""Write a subset of a Frames file: a stratified random one (e.g. the fixed 10% of
the validation set used during training, so training processes load only that), or
the frames named in a list of ids (e.g. one of the authors' training subsets, taken
from a file that holds several of them)."""

from __future__ import annotations

import argparse

import numpy as np

from .extract_subset import read_ids
from .frames import Frames
from .samplers import stratified_subset


def select_ids(sid: np.ndarray, ids: list[str]) -> np.ndarray:
    """Positions of the frames whose sid is in ``ids``, in the order of the file.

    Every id must be in the file exactly once, and no id may be listed twice."""
    wanted = set(ids)
    if len(wanted) != len(ids):
        raise ValueError(f"{len(ids) - len(wanted):,} ids are listed more than once")
    names = [str(s) for s in sid]
    idx = np.array([i for i, s in enumerate(names) if s in wanted], dtype=np.int64)
    found = {names[i] for i in idx}
    if len(found) != len(idx):
        raise ValueError(f"{len(idx) - len(found):,} of the requested ids occur more than once in the file")
    missing = wanted - found
    if missing:
        raise ValueError(f"{len(missing):,} requested ids are not in the file, e.g. {sorted(missing)[0]}")
    return idx


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--fraction", type=float, default=None, help="fraction of every sub-dataset to keep")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--complement",
        action="store_true",
        help="write every frame NOT in that subset (e.g. a held-out set never used for model selection)",
    )
    p.add_argument(
        "--ids",
        default=None,
        help="text file of sids: keep exactly these frames, in the order of the source file",
    )
    p.add_argument("--expect", type=int, default=None, help="fail unless this many frames are written")


def run(args: argparse.Namespace) -> None:
    if (args.fraction is None) == (args.ids is None):
        raise SystemExit("give exactly one of --fraction and --ids")
    if args.ids is not None and args.complement:
        raise SystemExit("--complement goes with --fraction")
    frames = Frames.load(args.src)
    if args.ids is not None:
        sub = frames.subset(select_ids(frames.sid, read_ids(args.ids)))
        sub.attrs.update(subset_of=str(args.src), ids_file=str(args.ids))
    else:
        idx = stratified_subset(frames.source, args.fraction, args.seed)
        if args.complement:
            idx = np.setdiff1d(np.arange(len(frames)), idx)
        sub = frames.subset(idx)
        sub.attrs.update(
            subset_of=str(args.src),
            subset_fraction=args.fraction,
            subset_seed=args.seed,
            subset_complement=bool(args.complement),
        )
    if args.expect is not None and len(sub) != args.expect:
        raise SystemExit(f"expected {args.expect:,} frames, selected {len(sub):,}")
    sub.save(args.dst)
    print(
        f"wrote {len(sub):,} of {len(frames):,} frames ({int(sub.atom_ptr[-1]):,} atoms) -> {args.dst}",
        flush=True,
    )
