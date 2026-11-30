"""Figures of the questions the re-training raises: what the six subsets contain and
would cost to relabel, where the redundancy sits, and which differences between
selection methods exceed the variation between trainings.

They are drawn from ``results/subsets``, ``results/paired`` and
``results/matcalc/data_scaling.csv`` and registered with the other figures.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..analysis.paired import SD_AGAINST_RANDOM_MEAN, SD_TWO_MODELS
from ..analysis.results_io import SEEDS, read_csv
from .figures import figure, handle, letter, mark, reference, save
from .style import DOUBLE_COLUMN_IN, EDGE_PT, INK, MODELS, color, line_color, style

# the three selection methods, drawn in the colours of the models trained on them
METHODS = {
    "envtok": {"label": "EnvTok", "model": "authors_envtok"},
    "direct": {"label": "DIRECT", "model": "authors_direct"},
    "random": {"label": "Random (4 draws)", "model": "random"},
}
SOURCE_GROUPS = (  # label, sub-datasets, hatch
    ("AIMD, 1,000 K", ("aimd-from-PBE-1000-npt", "aimd-from-PBE-1000-nvt"), ""),
    ("AIMD, 3,000 K", ("aimd-from-PBE-3000-npt", "aimd-from-PBE-3000-nvt"), "////"),
    (
        "Rattled",
        (
            "rattled-1000",
            "rattled-1000-subsampled",
            "rattled-300",
            "rattled-300-subsampled",
            "rattled-500",
            "rattled-500-subsampled",
        ),
        "",
    ),
    ("Rattled and relaxed", ("rattled-relax",), "...."),
)
REGIMES = (  # column of relabel_cost.csv, tick label
    ("calculations", "Number of\ncalculations"),
    ("k_N2", "$k\\,N^2$\nHamiltonian"),
    ("k2_N3", "$k^2 N^3$\nexact exchange"),
    ("k_N3", "$k\\,N^3$\northogonalisation"),
)


def _per_method(rows: list[dict], key: str, cast=float) -> dict[str, float]:
    """A column of a per-subset table as EnvTok, DIRECT and the mean of the random draws."""
    by = {r["subset"]: cast(r[key]) for r in rows}
    return {"envtok": by["envtok"], "direct": by["direct"], "random": float(np.mean([by[s] for s in SEEDS]))}


def _bar_color(method: str) -> str:
    return color(METHODS[method]["model"])


@figure
def subsets(results: Path, out: Path) -> None:
    """What "the same size" leaves unequal: structures, cell sizes, sub-datasets, and the
    cost of relabelling."""
    import matplotlib.pyplot as plt

    census = read_csv(results / "subsets/census.csv")
    cells = read_csv(results / "subsets/cells.csv")
    sources = read_csv(results / "subsets/sources.csv")
    cost = read_csv(results / "subsets/relabel_cost.csv")
    order = list(METHODS)
    with style():
        fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_COLUMN_IN, 4.6))
        (a, b), (c, d) = axes

        # a: structures at equal atoms
        n = _per_method(census, "structures")
        atoms = _per_method(census, "atoms")
        y = np.arange(len(order))[::-1]
        a.barh(y, [n[m] / 1e3 for m in order], height=0.62, color=[_bar_color(m) for m in order], zorder=2)
        for yi, m in zip(y, order):
            a.text(
                n[m] / 1e3 + 12,
                yi,
                f"{n[m] / 1e3:,.0f} k structures\n{atoms[m] / 1e6:.2f} M atoms",
                va="center",
                fontsize=6,
                color=INK["ink2"],
            )
        a.set_yticks(y, [METHODS[m]["label"] for m in order])
        a.tick_params(axis="y", length=0)
        a.set_xlim(0, 1180)
        a.set_xlabel("Structures in the subset (thousands)")
        a.grid(axis="x", visible=True)
        a.set_title("Equal atoms, unequal structures", loc="left", pad=4)

        # b: cell sizes; the four wide bins at the right are spread out so their labels fit
        edges = sorted({(int(r["atoms_from"]), r["atoms_to"]) for r in cells}, key=lambda e: e[0])
        single = [lo for lo, hi in edges if hi and int(hi) == lo]
        wide = [f"{lo}-{hi}" if hi else f">{lo - 1}" for lo, hi in edges if not (hi and int(hi) == lo)]
        x = np.array([*single, *(single[-1] + 3.3 * (i + 1) for i in range(len(wide)))], dtype=float)
        for m in order:
            members = SEEDS if m == "random" else (m,)
            share = np.mean(
                [
                    [
                        float(
                            next(r for r in cells if r["subset"] == s and int(r["atoms_from"]) == lo)[
                                "structure_share"
                            ]
                        )
                        for lo, _ in edges
                    ]
                    for s in members
                ],
                axis=0,
            )
            spec = MODELS[METHODS[m]["model"]]
            b.plot(
                x,
                100 * share,
                marker=spec["marker"],
                ms=3.2,
                lw=1.0,
                color=color(METHODS[m]["model"]) if m != "random" else "#a8a8a8",
                mfc=spec["color"],
                mec=spec["edge"],
                mew=0.4,
                label=METHODS[m]["label"],
                zorder=3 if m == "envtok" else 2,
            )
        even = [lo for lo in single if lo % 4 == 0]
        b.set_xticks([*even, *x[len(single) :]], [*map(str, even), *wide])
        b.tick_params(axis="x", labelsize=5.5)
        b.set_xlabel("Atoms in the cell")
        b.set_ylabel("Share of structures (%)")
        b.grid(axis="y", visible=True)
        b.legend(loc="upper right", handlelength=1.8)
        b.set_title("EnvTok takes the small cells", loc="left", pad=4)

        # c: sub-datasets
        yb = np.arange(len(order))[::-1]
        left = np.zeros(len(order))
        tones = ("#c9d6e6", "#4d4d4d", "#e6e6e6", "#9a9a9a")
        for (label, members, hatch), tone in zip(SOURCE_GROUPS, tones):
            share = []
            for m in order:
                subset_names = SEEDS if m == "random" else (m,)
                share.append(
                    100
                    * np.mean(
                        [
                            sum(
                                float(r["structure_share"])
                                for r in sources
                                if r["subset"] == s and r["source"] in members
                            )
                            for s in subset_names
                        ]
                    )
                )
            share = np.array(share)
            c.barh(
                yb,
                share,
                left=left,
                height=0.62,
                color=tone,
                hatch=hatch,
                edgecolor="white",
                lw=0.4,
                label=label,
            )
            if label == "AIMD, 3,000 K":
                for yi, lft, s in zip(yb, left, share):
                    c.text(
                        lft + s + 1.0 if s < 6 else lft + s / 2,
                        yi + 0.42,
                        f"{s:.1f} %",
                        ha="left" if s < 6 else "center",
                        va="bottom",
                        fontsize=5.5,
                        color=INK["ink"],
                    )
            left += share
        c.set_yticks(yb, [METHODS[m]["label"] for m in order])
        c.tick_params(axis="y", length=0)
        c.set_xlim(0, 100)
        c.set_ylim(-0.55, len(order) - 0.15)
        c.set_xlabel("Share of structures by OMat24 sub-dataset (%)")
        c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=4, columnspacing=1.0, handlelength=1.2)
        c.set_title("EnvTok leaves out the 3,000 K frames", loc="left", pad=4)

        # d: relabelling proxies relative to a random subset
        xs = np.arange(len(REGIMES))
        d.axhline(1.0, color=MODELS["random"]["edge"], lw=0.9, zorder=1)
        d.text(2.55, 1.07, "a random subset", fontsize=5.5, color=INK["ink2"], ha="center", va="bottom")
        for m, shift in (("envtok", -0.1), ("direct", 0.1)):
            row = next(r for r in cost if r["subset"] == m)
            values = [float(row[f"{key}_relative_to_random"]) for key, _ in REGIMES]
            mark(d, xs + shift, values, METHODS[m]["model"], ms=6.0)
            for xi, v in zip(xs + shift, values):
                # a number next to the line at 1 goes below its marker
                near = 0.9 < v < 1.12
                d.text(
                    xi if near else xi + (-0.11 if m == "envtok" else 0.11),
                    v * 0.86 if near else v,
                    f"{v:.2f}",
                    fontsize=5.5,
                    color=INK["ink2"],
                    ha="center" if near else ("right" if m == "envtok" else "left"),
                    va="top" if near else "center",
                )
        d.set_yscale("log")
        d.set_ylim(0.15, 3.4)
        d.set_yticks([0.2, 0.5, 1, 2], ["0.2", "0.5", "1", "2"])
        d.set_yticks([], minor=True)
        d.set_xticks(xs, [label for _, label in REGIMES])
        d.tick_params(axis="x", labelsize=6)
        d.set_xlim(-0.55, len(REGIMES) - 0.45)
        d.set_ylabel("Relative to a random subset")
        d.grid(axis="y", visible=True)
        d.legend(
            handles=[
                handle(METHODS[m]["model"], line=False, label=METHODS[m]["label"])
                for m in ("envtok", "direct")
            ],
            loc="upper right",
        )
        d.set_title("Relabelling: more calculations, not more work", loc="left", pad=4)

        for ax, name, x0 in zip((a, b, c, d), "abcd", (-0.2, -0.1, -0.2, -0.1)):
            letter(ax, name, x=x0)
        fig.subplots_adjust(left=0.115, right=0.99, top=0.94, bottom=0.14, hspace=0.62, wspace=0.26)
        save(fig, out, "subsets")


@figure
def variance(results: Path, out: Path) -> None:
    """Differences between selection methods against the variation between trainings, for
    every headline metric, in units of the spread of the four random subsets. The shading
    ends at the 5 % level of one model against the random mean, the line marks that of
    two single models, and a hollow marker says that EnvTok is the worse of the two.
    Markers that would cover each other are set one above the other, so that the
    direction of every difference stays readable."""
    import matplotlib.pyplot as plt
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D

    rows = [
        r
        for r in read_csv(results / "paired/noise_floor.csv")
        if r["random_sd"] and "pooled" not in r["metric"]
    ]
    rows = [r for r in rows if "own" not in r["note"]]  # barriers are shown on the common hops only
    short = {
        "OMat24 held-out energy MAE": "OMat24 energy",
        "OMat24 held-out force MAE": "OMat24 force",
        "OMat24 held-out stress MAE": "OMat24 stress",
        "MatPES bulk force MAE per structure, median": "MatPES bulk force",
        "MatPES non-bulk force MAE per structure, median": "MatPES non-bulk force",
        "MatCalc formation energy MAE": "Formation energy",
        "MatCalc bulk modulus, median signed error": "Bulk modulus",
        "MatCalc shear modulus, median signed error": "Shear modulus",
        "MatCalc heat capacity, median abs error": "Heat capacity",
        "MatCalc force softening, median": "Force softening",
        "MD mean completion": "MD completion",
        "MD physically diverged runs": "MD divergence",
        "NEB barrier MAE on common hops, hosts without U": "Li barriers, no U",
        "NEB barrier MAE on common hops, hosts with U": "Li barriers, with U",
        "MatPES non-bulk atoms in structures above 10 eV/A": "MatPES non-bulk tail",
    }
    rows = [r for r in rows if r["metric"] in short]
    series = (  # column of the noise floor, marker of this model, legend label
        ("two_trainings_sd", "ours", "Two trainings of the EnvTok subset"),
        ("envtok_advantage_over_random_sd", "random", "EnvTok against the random subsets"),
        ("envtok_advantage_over_direct_sd", "authors_direct", "EnvTok against DIRECT"),
    )

    def hollow(model: str) -> dict:
        return dict(
            marker=MODELS[model]["marker"],
            linestyle="none",
            mfc=INK["surface"],
            mec=line_color(model) if model == "random" else color(model),
            mew=1.0,
        )

    floor = 0.03  # left end of the axis; smaller differences are drawn just inside it
    covering = 0.05  # markers closer than this many decades cover each other
    apart = 0.4  # distance, in rows, between two such markers

    def offsets(sizes: list[float]) -> list[float]:
        """The vertical shift of each marker of a row: zero where it stands alone, and a
        stack centred on the row, in the order of ``series``, where markers cover each other."""
        order = sorted(range(len(sizes)), key=lambda i: sizes[i])
        stacks = [[order[0]]]
        for before, i in zip(order, order[1:]):
            if np.log10(sizes[i] / sizes[before]) < covering:
                stacks[-1].append(i)
            else:
                stacks.append([i])
        out = [0.0] * len(sizes)
        for stack in stacks:
            for place, i in enumerate(sorted(stack)):
                out[i] = apart * ((len(stack) - 1) / 2 - place)
        return out

    with style():
        fig, ax = plt.subplots(figsize=(DOUBLE_COLUMN_IN * 0.74, 4.05))
        y = np.arange(len(rows))[::-1]
        ax.axvspan(floor, SD_AGAINST_RANDOM_MEAN, color=INK["chip"], zorder=0, lw=0)
        ax.axvline(SD_TWO_MODELS, color=INK["frame"], lw=0.6, zorder=1)
        for x, text, ha in (
            (
                SD_AGAINST_RANDOM_MEAN / 1.07,
                f"one model against the random mean: {SD_AGAINST_RANDOM_MEAN:.2f}",
                "right",
            ),
            (SD_TWO_MODELS * 1.07, f"two models: {SD_TWO_MODELS:.2f}", "left"),
        ):
            ax.text(x, len(rows) - 0.35, text, fontsize=5.5, color=INK["ink2"], ha=ha)
        for yi, r in zip(y, rows):
            signed = [float(r[key]) for key, _, _ in series]
            sizes = [max(abs(v), floor * 1.17) for v in signed]
            ax.plot([min(sizes), max(sizes)], [yi, yi], color=INK["grid"], lw=1.0, zorder=1.5)
            for (_key, model, _), v, size, up in zip(series, signed, sizes, offsets(sizes)):
                # the two-trainings marker has no direction: it lies under the two that have one
                z = 2.5 if model == "ours" else 3
                if v < 0:
                    ax.plot([size], [yi + up], ms=4.6, zorder=z, **hollow(model))
                else:
                    mark(ax, [size], [yi + up], model, ms=5.2, z=z)
        ax.set_xscale("log")
        ax.set_xlim(floor, 30)
        ax.set_xticks([0.1, 1, 10], ["0.1", "1", "10"])
        ax.set_xticks([], minor=True)
        ax.set_yticks(y, [short[r["metric"]] for r in rows])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.7, len(rows) + 0.1)
        ax.set_xlabel("Difference, in standard deviations of the four random subsets")
        handles = [
            Line2D(
                [],
                [],
                linestyle="none",
                marker=MODELS[model]["marker"],
                ms=4.8,
                mfc=MODELS[model]["color"],
                mec=MODELS[model]["edge"],
                mew=EDGE_PT,
            )
            for _, model, _ in series
        ]
        handles.append(tuple(Line2D([], [], ms=4.2, **hollow(m)) for m in ("random", "authors_direct")))
        ax.legend(
            handles=handles,
            labels=[*(label for _, _, label in series), "Hollow: EnvTok is the worse of the two"],
            handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)},
            loc="upper center",
            bbox_to_anchor=(0.36, -0.115),
            ncol=1,
            handletextpad=0.4,
        )
        ax.text(
            1.0,
            -0.155,
            "Shading and line: two-sided 5 % level,\nStudent t with 3 degrees of freedom",
            transform=ax.transAxes,
            fontsize=5.5,
            color=INK["ink2"],
            ha="right",
            va="top",
        )
        fig.subplots_adjust(left=0.27, right=0.985, top=0.985, bottom=0.3)
        save(fig, out, "variance")


@figure
def redundancy(results: Path, out: Path) -> None:
    """Where the redundancy sits: the sub-datasets the subset leaves out, and how far
    random data alone goes."""
    import matplotlib.pyplot as plt

    by_source = read_csv(results / "subsets/redundancy_by_source.csv")
    scaling = read_csv(results / "matcalc/data_scaling.csv")
    with style():
        fig, (a, b) = plt.subplots(
            1, 2, figsize=(DOUBLE_COLUMN_IN, 2.75), gridspec_kw={"width_ratios": [1.0, 1.05]}
        )

        # a: share of the training and of the held-out atoms, and the error relative to the full-data model
        from matplotlib.lines import Line2D

        groups = [(label, members) for label, members, _ in SOURCE_GROUPS]
        y = np.arange(len(groups))[::-1]
        for yi, (_label, members) in zip(y, groups):
            mine = [r for r in by_source if r["source"] in members]
            train = 100 * sum(float(r["train_atom_share"]) for r in mine)
            held = 100 * sum(float(r["heldout_atom_share"]) for r in mine)
            weights = [float(r["heldout_atom_share"]) for r in mine]
            ratio = np.average([float(r["force_mae_over_mace_omat0_ours"]) for r in mine], weights=weights)
            a.plot([train, held], [yi, yi], color=INK["grid"], lw=1.6, zorder=1)
            mark(a, [train], [yi], "ours", ms=6.0)
            a.plot([held], [yi], "o", ms=5.5, mfc="white", mec=INK["ink2"], mew=0.9, zorder=3)
            a.text(76, yi, f"{ratio:.2f}×", fontsize=6.5, color=INK["ink"], va="center", ha="center")
        a.text(
            76,
            len(groups) - 0.25,
            "force error,\nthis work over\nfull data",
            fontsize=5.5,
            color=INK["ink2"],
            ha="center",
            va="center",
        )
        a.set_yticks(y, [label for label, _ in groups])
        a.tick_params(axis="y", length=0)
        a.set_ylim(-0.6, len(groups) + 0.45)
        a.set_xlim(-3, 88)
        a.set_xticks([0, 20, 40, 60])
        a.set_xlabel("Share of atoms (%)")
        a.grid(axis="x", visible=True)
        a.legend(
            handles=[
                handle("ours", line=False, label="EnvTok training set"),
                Line2D(
                    [],
                    [],
                    ls="none",
                    marker="o",
                    ms=4.8,
                    mfc="white",
                    mec=INK["ink2"],
                    mew=0.9,
                    label="Held-out set",
                ),
            ],
            loc="upper left",
            ncol=2,
            columnspacing=1.0,
            handletextpad=0.3,
        )
        a.set_title("Half of the held-out atoms, 2.4 % of the training atoms", loc="left", pad=4)

        # b: formation-energy error against the amount of random data
        key = "eform_mae_meV_per_atom"
        random = [r for r in scaling if r["selection"] == "random"]
        sizes = sorted({float(r["training_atoms"]) for r in random})
        means = [np.mean([float(r[key]) for r in random if float(r["training_atoms"]) == s]) for s in sizes]
        b.plot(sizes, means, color="#a8a8a8", lw=1.25, zorder=1.5)
        b.plot(
            [float(r["training_atoms"]) for r in random],
            [float(r[key]) for r in random],
            "o",
            ms=3.0,
            color=color("random"),
            mec="#8f8f8f",
            mew=0.4,
            zorder=2,
        )
        mark(b, sizes, means, "random", ms=5.5, z=2.5)
        full = float(next(r for r in scaling if r["selection"] == "full")[key])
        reference(
            b,
            full,
            vertical=False,
            pos=(7.6e5, full + 1.2),
            text="MACE-OMAT-0, all of OMat24 (1,180 M atoms)",
        )
        # the two EnvTok models lie 0.2 meV apart, so they are drawn side by side
        for selection, model, dx in (
            ("direct", "authors_direct", 1.0),
            ("envtok", "authors_envtok", 0.94),
            ("envtok_this_work", "ours", 1.06),
        ):
            r = next(x for x in scaling if x["selection"] == selection)
            mark(
                b,
                [dx * float(r["training_atoms"])],
                [float(r[key])],
                model,
                ms=6.0,
                z=4 if model == "ours" else 3,
            )
        b.set_xscale("log")
        b.set_xlim(7e5, 9.5e6)
        b.set_xticks([1e6, 2e6, 5e6], ["1 M", "2 M", "5 M"])
        b.set_xticks([], minor=True)
        b.set_ylim(52, 97)
        b.set_xlabel("Training atoms")
        b.set_ylabel("Formation-energy MAE (meV atom$^{-1}$)")
        b.grid(axis="y", visible=True)
        b.legend(
            handles=[
                handle("random", line=True, label="Random subsets, four draws each"),
                handle("authors_direct", line=False),
                handle("authors_envtok", line=False),
                handle("ours", line=False),
            ],
            loc="upper right",
        )
        b.set_title("Returns diminish beyond a few million atoms", loc="left", pad=4)

        letter(a, "a", x=-0.3)
        letter(b, "b", x=-0.12)
        fig.subplots_adjust(left=0.15, right=0.99, top=0.9, bottom=0.16, wspace=0.3)
        save(fig, out, "redundancy")


MATERIALS = (  # id in the tables, label
    ("LGPS", "Li$_{10}$GeP$_2$S$_{12}$"),
    ("Li7P3S11", "Li$_7$P$_3$S$_{11}$"),
    ("beta-Li3PS4", "β-Li$_3$PS$_4$"),
    ("Li6PS5Cl", "Li$_6$PS$_5$Cl"),
    ("Li3InCl6", "Li$_3$InCl$_6$"),
)
TRANSPORT_MODELS = ("mace_omat0", *SEEDS, "authors_direct", "authors_envtok", "ours")  # drawing order
TRANSPORT_ROWS = ("ours", "authors_envtok", "authors_direct", *SEEDS, "mace_omat0")  # rows of panel g
AIMD_INK = "#272727"
RING_PT = 5.8  # open marker of the Materials Project cell in panel g


def _arrhenius_points(ax, runs: list[dict], model: str) -> None:
    """D of one model against 1000/T, one point per temperature pooled over its replicas as
    in ``transport_runs.csv``. The error bar (``rel_err``) is drawn for every model but the
    four random draws, which are context and drawn thinner; a combination without a usable
    run is not drawn."""
    seed = model in SEEDS
    spec = MODELS["random" if seed else model]
    tone = "#a8a8a8" if seed else spec["color"]
    usable = [r for r in runs if r["usable"] == "True"]
    x = [1e3 / float(r["temperature_K"]) for r in usable]
    d = np.array([float(r["D_cm2_s"]) for r in usable])
    err = d * np.array([float(r["rel_err"]) for r in usable])
    order = np.argsort(x)
    ax.plot(
        np.array(x)[order],
        d[order],
        color=tone,
        lw=0.7 if seed else 1.1,
        ls=spec.get("linestyle", "-") if model == "mace_omat0" else "-",
        zorder=1.5 if seed else 2.5,
    )
    if not seed:
        ax.errorbar(x, d, yerr=err, fmt="none", ecolor=tone, elinewidth=0.6, zorder=2.5)
    ax.plot(
        x,
        d,
        linestyle="none",
        marker=spec["marker"] or "x",
        ms=2.4 if seed else 4.2,
        mfc=spec["color"],
        mec=tone if model == "mace_omat0" else spec["edge"],
        mew=0.9 if model == "mace_omat0" else (0.3 if seed else EDGE_PT),
        zorder=2 if seed else 3,
    )


@figure
def li_transport(results: Path, out: Path) -> None:
    """Li diffusivity in five solid electrolytes for every model, and, for beta-Li3PS4,
    against the AIMD diffusivities at the same temperatures in two cells."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    runs = read_csv(results / "diffusion/transport_runs.csv")
    aimd = read_csv(results / "diffusion/literature_aimd_D.csv")
    ratios = read_csv(results / "diffusion/transport_vs_aimd_D.csv")
    present = [m for m in TRANSPORT_MODELS if any(r["model"] == m for r in runs)]
    with style():
        fig = plt.figure(figsize=(DOUBLE_COLUMN_IN, 4.9))
        top = fig.add_gridspec(1, 5, left=0.075, right=0.99, top=0.9, bottom=0.6, wspace=0.12)
        low = fig.add_gridspec(
            1, 2, left=0.075, right=0.99, top=0.45, bottom=0.17, wspace=0.52, width_ratios=[1, 1.08]
        )

        axes = [fig.add_subplot(top[0, i]) for i in range(5)]
        for i, (ax, (material, label)) in enumerate(zip(axes, MATERIALS)):
            for m in present:
                mine = [r for r in runs if r["model"] == m and r["id"] == material]
                if mine:
                    _arrhenius_points(ax, mine, m)
            ax.set_yscale("log")
            ax.set_ylim(1.2e-6, 1.2e-4)
            ax.set_xlim(1.02, 2.1)
            ax.set_xticks([1.2, 1.6, 2.0])
            ax.set_title(label, loc="left", pad=4)
            ax.set_xlabel("1,000/T (K$^{-1}$)")
            if i:
                ax.tick_params(labelleft=False)
            else:
                ax.set_ylabel("Li D (cm$^2$ s$^{-1}$)")
            letter(ax, "abcde"[i], x=-0.03 if i else -0.34)

        # f: beta-Li3PS4 in the cells of the AIMD runs (one per temperature), with their diffusivities
        f = fig.add_subplot(low[0, 0])
        cell = "beta-Li3PS4_aimdcell"
        for m in present:
            mine = [r for r in runs if r["model"] == m and r["id"] == cell]
            if mine:
                _arrhenius_points(f, mine, m)
        temps = sorted({float(r["T_K"]) for r in aimd if r["id"] == "beta-Li3PS4"})
        ref = [
            np.exp(np.mean([np.log(float(r["D_cm2_s"])) for r in aimd if float(r["T_K"]) == t]))
            for t in temps
        ]
        f.plot([1e3 / t for t in temps], ref, "D", ms=4.6, mfc=AIMD_INK, mec="white", mew=EDGE_PT, zorder=4)
        f.plot([1e3 / t for t in temps], ref, color=AIMD_INK, lw=0.9, zorder=3.5)
        f.set_yscale("log")
        f.set_ylim(5e-7, 4e-5)
        f.set_xlim(1.5, 2.05)
        f.set_xlabel("1,000/T (K$^{-1}$)")
        f.set_ylabel("Li D (cm$^2$ s$^{-1}$)")
        f.set_title("β-Li$_3$PS$_4$ in the cells of the AIMD runs", loc="left", pad=4)
        letter(f, "f", x=-0.16)

        # g: model over AIMD diffusivity at the lowest and the highest AIMD temperature, in both cells
        g = fig.add_subplot(low[0, 1])
        shown = [m for m in TRANSPORT_ROWS if m in present]  # top to bottom
        ends = (min(temps), max(temps))
        for row, m in enumerate(shown):
            spec = MODELS["random" if m in SEEDS else m]
            for t, dy in zip(ends, (0.17, -0.17)):
                pair = {
                    r["cell"]: float(r["ratio"]) for r in ratios if r["model"] == m and float(r["T_K"]) == t
                }
                if len(pair) < 2:
                    continue
                y = len(shown) - 1 - row + dy
                g.plot([pair["materials_project"], pair["aimd"]], [y, y], color=INK["grid"], lw=1.3, zorder=1)
                # the ring is wider than the filled marker, so it shows where the two cells agree
                g.plot(
                    [pair["materials_project"]],
                    [y],
                    "o",
                    ms=RING_PT,
                    mfc="white",
                    mec=INK["muted"],
                    mew=0.7,
                    zorder=2,
                )
                g.plot(
                    [pair["aimd"]],
                    [y],
                    linestyle="none",
                    marker="o" if t == ends[0] else "s",
                    ms=4.6 if t == ends[0] else 4.2,
                    mfc=spec["color"] if m != "mace_omat0" else MODELS["mace_omat0"]["color"],
                    mec="white",
                    mew=EDGE_PT,
                    zorder=3,
                )
        g.axvline(1.0, color=AIMD_INK, lw=0.9, zorder=1)
        g.set_xscale("log")
        g.set_xlim(0.7, 12)
        g.set_xticks([1, 2, 5, 10], ["1", "2", "5", "10"])
        g.set_xticks([], minor=True)
        names = {
            m: MODELS[m]["label"].replace(" (EnvTok)", "").replace(" (all of OMat24)", "") for m in MODELS
        }
        g.set_yticks(
            range(len(shown)),
            [f"Random {m[-1]}" if m in SEEDS else names[m] for m in reversed(shown)],
        )
        g.tick_params(axis="y", length=0)
        g.set_ylim(-0.6, len(shown) - 0.4)
        g.set_xlabel("Model D over AIMD D for β-Li$_3$PS$_4$")
        g.grid(axis="x", visible=True)
        g.legend(
            handles=[
                Line2D(
                    [],
                    [],
                    ls="none",
                    marker="o",
                    ms=4.6,
                    mfc=INK["ink2"],
                    mec="white",
                    label=f"{ends[0]:g} K, AIMD cell",
                ),
                Line2D(
                    [],
                    [],
                    ls="none",
                    marker="s",
                    ms=4.2,
                    mfc=INK["ink2"],
                    mec="white",
                    label=f"{ends[1]:g} K, AIMD cell",
                ),
                Line2D(
                    [],
                    [],
                    ls="none",
                    marker="o",
                    ms=RING_PT,
                    mfc="white",
                    mec=INK["muted"],
                    mew=0.7,
                    label="Materials Project cell",
                ),
            ],
            loc="upper center",
            bbox_to_anchor=(0.42, -0.2),
            ncol=3,
            columnspacing=1.0,
            handletextpad=0.3,
        )
        g.set_title("Agreement with AIMD at its lowest and highest temperature", loc="left", pad=4)
        letter(g, "g", x=-0.36)

        legend = [handle(m, label=None) for m in ("ours", "authors_envtok", "authors_direct") if m in present]
        if any(s in present for s in SEEDS):
            legend.append(handle("random", label="Authors, random (4 draws)"))
        legend.append(
            Line2D(
                [],
                [],
                color=MODELS["mace_omat0"]["color"],
                lw=0.9,
                ls=MODELS["mace_omat0"]["linestyle"],
                marker="x",
                ms=4,
                label=MODELS["mace_omat0"]["label"],
            )
        )
        legend.append(
            Line2D(
                [], [], color=AIMD_INK, lw=0.9, marker="D", ms=4.4, mfc=AIMD_INK, mec="white", label="AIMD"
            )
        )
        fig.legend(
            handles=legend,
            loc="upper center",
            ncol=len(legend),
            bbox_to_anchor=(0.53, 1.0),
            columnspacing=1.4,
        )
        save(fig, out, "li_transport")
