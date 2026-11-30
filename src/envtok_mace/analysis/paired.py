"""Paired statistics for the per-item benchmark files, and the noise floor of each headline metric.

The benchmark tables compare models by one number each. Three things make such a
comparison unsafe, and this module removes each of them from the files in ``results/``:

- Different items. A model's Li-migration-barrier MAE is taken over the hops its own
  band converged on. Here every model is scored on the hops all models kept.
- No interval. Differences are given with a paired bootstrap interval (items are
  resampled jointly for the two models) and a Wilcoxon signed-rank test, which looks
  at the typical item where the mean is set by a few large errors. Hops of one host
  structure (the part of ``edge_id`` before the first underscore) are not independent,
  so for the barriers the bootstrap draws hosts and the test runs on per-host means.
- One training. The authors' four random subsets, trained by one protocol, give the
  scale of what is not due to the selection method: their standard deviation
  (``ddof = 1``) mixes the draw of the subset with the randomness of training.

The noise floor reads every difference in units of that standard deviation ``s``, with a
Student-t distribution on ``len(SEEDS) - 1 = 3`` degrees of freedom:

- one model against the mean of the four random models: ``difference / (s sqrt(1 + 1/4))``,
  so the two-sided 5 % level is 3.56 ``s`` (the 95 % prediction band of one more random draw);
- two single models (the two EnvTok trainings; EnvTok against DIRECT):
  ``difference / (s sqrt(2))``, 5 % level 4.50 ``s``.

The assumption is that a single model scatters like one random-subset model: normally,
with the same variance. For two trainings of one subset this overstates the noise,
because the spread of the random models also contains the draw of the subset, so that
test is conservative.

This work and the authors' EnvTok model are two trainings on the same structures, by
different code and with a different early-stopping set; they are called distinguishable
where their p-value is below 0.05. A difference between two selections is called
resolved where its p-value is below 0.05 and it is larger than the gap between the two
EnvTok trainings: a difference smaller than what a second training of one subset moves
cannot be credited to the subset. Differences are signed so that positive means the
authors' EnvTok model is the better one, whatever the direction of the metric.

Outputs, in ``--out``: ``neb.csv``, ``neb_pairs.csv``, ``neb_by_anion.csv``,
``wbm_pairs.csv``, ``kappa_pairs.csv``, ``stability.json``, ``noise_floor.csv``,
``summary.json`` (the counts over the summary metrics) and ``scoreboard.md``, the table
of the README.
Every bootstrap uses ``--seed``, which is written into ``settings.json``; the tests of
``stability.json`` are exact and use no random numbers.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

from ..bench.kappa import MAX_ERROR
from ..bench.wbm import STOL
from .results_io import SEEDS, SPEED_MATCHED, load, read_csv, read_json

MODELS = ("ours", "authors_envtok", "authors_direct", *SEEDS, "mace_omat0")
AUTHORS = ("authors_envtok", "authors_direct", *SEEDS, "mace_omat0")
SPLITS = (("without_U", "False"), ("with_U", "True"))  # value of has_specific_TM
LARGE_ERROR_EV = 1.0  # a barrier this far off is a failed band more than an inaccurate one
HARD = 4  # a structure is hard when it diverges in at least this many of the authors' models
ANIONS = (("oxide", ("O",)), ("sulfide", ("S", "Se", "Te")), ("halide", ("F", "Cl", "Br", "I")))
BLOCK = 500  # bootstrap resamples drawn at a time, to bound memory on 10,000 items

LEVEL = 0.05  # two-sided level of "distinguishable" and "resolved"
DOF = len(SEEDS) - 1
# standard error of a difference, in standard deviations of the random-subset models
AGAINST_RANDOM_MEAN = math.sqrt(1.0 + 1.0 / len(SEEDS))
TWO_MODELS = math.sqrt(2.0)
# the smallest difference, in the same unit, that reaches LEVEL: 3.56 and 4.50 for four draws
SD_AGAINST_RANDOM_MEAN = float(stats.t.ppf(1.0 - LEVEL / 2.0, DOF)) * AGAINST_RANDOM_MEAN
SD_TWO_MODELS = float(stats.t.ppf(1.0 - LEVEL / 2.0, DOF)) * TWO_MODELS


# ------------------------------------------------------------------- statistics
def bootstrap_means(
    values: np.ndarray, n: int, rng: np.random.Generator, groups: np.ndarray | None = None
) -> np.ndarray:
    """Means of ``n`` resamples of ``values`` with replacement. With ``groups`` (one label
    per value) whole groups are drawn, and a resample's mean runs over every value of
    the drawn groups: values that share a group are not independent draws."""
    values = np.asarray(values, dtype=float)
    if groups is None:
        totals, sizes = values, None
    else:
        _, member = np.unique(groups, return_inverse=True)
        totals, sizes = np.bincount(member, weights=values), np.bincount(member).astype(float)
    out = np.empty(n)
    for start in range(0, n, BLOCK):
        size = min(BLOCK, n - start)
        drawn = rng.integers(0, len(totals), (size, len(totals)))
        if sizes is None:
            out[start : start + size] = totals[drawn].mean(axis=1)
        else:
            out[start : start + size] = totals[drawn].sum(axis=1) / sizes[drawn].sum(axis=1)
    return out


def interval(
    values: np.ndarray, n: int, rng: np.random.Generator, groups: np.ndarray | None = None
) -> tuple[float, float]:
    """95 % percentile-bootstrap interval of the mean of ``values``, resampling ``groups``
    where given."""
    low, high = np.percentile(bootstrap_means(values, n, rng, groups), [2.5, 97.5])
    return float(low), float(high)


def _wilcoxon_p(d: np.ndarray) -> float:
    return float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0


def paired(a: np.ndarray, b: np.ndarray, n: int, rng: np.random.Generator) -> dict:
    """``a`` against ``b`` on the same independent items, both errors (lower is better):
    the difference of the means with its paired interval, the items on which ``a`` is
    lower, and the two-sided Wilcoxon signed-rank p-value of the differences."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    low, high = interval(d, n, rng)
    return {
        "n": len(d),
        "difference": float(d.mean()),
        "ci_low": low,
        "ci_high": high,
        "first_better": int((d < 0).sum()),
        "ties": int((d == 0).sum()),
        "wilcoxon_p": _wilcoxon_p(d),
    }


def paired_hops(a: np.ndarray, b: np.ndarray, hosts: np.ndarray, n: int, rng: np.random.Generator) -> dict:
    """``a`` against ``b`` on the same hops, which cluster by host structure. The
    difference is the mean over hops; its interval resamples hosts, and the Wilcoxon test
    runs on the per-host means of the differences. The count of hops on which ``a`` is
    lower is descriptive only: hops of one host are not independent."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    _, member = np.unique(hosts, return_inverse=True)
    per_host = np.bincount(member, weights=d) / np.bincount(member)
    low, high = interval(d, n, rng, groups=hosts)
    return {
        "n_hops": len(d),
        "n_hosts": len(per_host),
        "difference": float(d.mean()),
        "ci_low": low,
        "ci_high": high,
        "hops_first_better": int((d < 0).sum()),
        "hops_tied": int((d == 0).sum()),
        "hosts_first_better": int((per_host < 0).sum()),
        "hosts_tied": int((per_host == 0).sum()),
        "wilcoxon_p_hosts": _wilcoxon_p(per_host),
    }


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact binomial interval for ``k`` events in ``n`` trials."""
    a = (1.0 - level) / 2.0
    low = 0.0 if k == 0 else float(stats.beta.ppf(a, k, n - k + 1))
    high = 1.0 if k == n else float(stats.beta.ppf(1.0 - a, k + 1, n - k))
    return low, high


def mcnemar(first: np.ndarray, second: np.ndarray) -> dict:
    """Exact McNemar test for two outcomes on the same items: only the items where the
    two disagree carry information, and under no difference each is a fair coin."""
    only_first = int((first & ~second).sum())
    only_second = int((~first & second).sum())
    n = only_first + only_second
    p = 1.0 if n == 0 else float(stats.binomtest(only_first, n, 0.5).pvalue)
    return {"only_first": only_first, "only_second": only_second, "p": p}


def heterogeneity(events: list[int], sizes: list[int]) -> dict:
    """Do groups of trials share one event rate? Pearson chi-square on each group's own
    number of trials. ``permutation_p`` is the exact p-value of that statistic under
    shuffling of the trials between the groups: the probability, summed over every table
    with the same margins, of a statistic at least as large as the observed one. The
    groups are treated as unrelated samples; ``cochran_q`` is the test for groups that
    ran the same items."""
    events, sizes = np.asarray(events), np.asarray(sizes)
    total = int(events.sum())
    rate = total / sizes.sum()
    chi2, p, dof, _ = stats.chi2_contingency(np.array([events, sizes - events]), correction=False)

    def statistic(table: np.ndarray) -> np.ndarray:
        return ((table - sizes * rate) ** 2 / (sizes * rate * (1.0 - rate))).sum(axis=-1)

    # every split of the events over the groups: all but the last group free, the last one has
    # the rest; a split the last group cannot hold has probability zero
    free = np.indices([min(int(n), total) + 1 for n in sizes[:-1]]).reshape(len(sizes) - 1, -1).T
    tables = np.column_stack([free, total - free.sum(axis=1)])
    probability = stats.multivariate_hypergeom.pmf(tables, sizes, total)
    as_large = statistic(tables) >= statistic(events) * (1.0 - 1e-9)
    return {
        "events": [int(k) for k in events],
        "n_per_group": [int(k) for k in sizes],
        "chi2": float(chi2),
        "dof": int(dof),
        "p": float(p),
        "permutation_p": float(probability[as_large].sum()),
        "sd_between_groups": float(np.std(events, ddof=1)),
        "sd_binomial": float(np.sqrt(sizes.mean() * rate * (1.0 - rate))),
    }


def cochran_q(outcomes: np.ndarray) -> dict:
    """Do groups that ran the same items share one event rate? ``outcomes`` is items by
    groups, true for an event. Under the null the outcomes of one item are exchangeable
    between the groups, so an item that fails in every group or in none says nothing.
    Cochran's Q is the chi-square form of that null and ``permutation_p`` its exact form:
    the outcomes are permuted within each item, and the distribution of the group totals
    over all such permutations is built up item by item. ``sd_expected`` is the root mean
    square, under the same null, of the standard deviation of the group totals, so that
    ``Q = (groups - 1) (sd_between_groups / sd_expected)^2``."""
    x = np.asarray(outcomes, dtype=bool)
    k = x.shape[1]
    per_item = x.sum(axis=1)
    spread = int((per_item * (k - per_item)).sum())  # zero when no item separates the groups
    informative = x[(per_item > 0) & (per_item < k)]
    n_events = int(informative.sum())

    def scatter(totals: list) -> np.ndarray:
        """``k`` times the sum of squared deviations of the group totals from their mean."""
        return k * sum(t.astype(np.int64) ** 2 for t in totals) - n_events**2

    # probability of each set of totals of the first k - 1 groups; the last group has the rest
    null = np.zeros((len(informative) + 1,) * (k - 1))
    null[(0,) * (k - 1)] = 1.0
    for events in informative.sum(axis=1):
        # the groups an item's events can fall in, each choice as likely as any other
        placements = list(itertools.combinations(range(k), int(events)))
        moved = np.zeros_like(null)
        for groups in placements:
            moved += np.roll(null, 1, axis=tuple(g for g in groups if g < k - 1))
        null = moved / len(placements)
    first = np.indices(null.shape)
    observed = scatter(list(informative.sum(axis=0)))
    as_large = scatter([*first, n_events - first.sum(axis=0)]) >= observed
    q = (k - 1) * float(observed) / spread if spread else 0.0
    return {
        "n_items": int(x.shape[0]),
        "events": [int(c) for c in x.sum(axis=0)],
        "cochran_q": q,
        "dof": k - 1,
        "p": float(stats.chi2.sf(q, k - 1)),
        "permutation_p": float(null[as_large].sum()),
        "sd_between_groups": float(np.std(x.sum(axis=0), ddof=1)),
        "sd_expected": math.sqrt(spread / (k * (k - 1))),
    }


def rank_test(selected: list[float], drawn: list[float]) -> dict:
    """Exact Mann-Whitney test of ``selected`` against ``drawn``: one-sided for selected
    values that lie below the drawn ones, and two-sided."""

    def p(alternative: str) -> float:
        return float(stats.mannwhitneyu(selected, drawn, alternative=alternative, method="exact").pvalue)

    return {"p_one_sided": p("less"), "p_two_sided": p("two-sided")}


def p_value(difference_in_sd: float, standard_error: float) -> float:
    """Two-sided p-value of a difference given in standard deviations of the random-subset
    models, for a difference whose standard error is ``standard_error`` of them
    (AGAINST_RANDOM_MEAN or TWO_MODELS)."""
    return float(2.0 * stats.t.sf(abs(difference_in_sd) / standard_error, DOF))


# -------------------------------------------------------------------------- NEB
def neb_errors(rows: list[dict]) -> dict:
    """Absolute barrier errors (eV) and the kept mask of every model, with the split, the
    host structure and the chemical system of each hop."""
    dft = np.array([float(r["em_dft"]) for r in rows])
    return {
        "with_U": np.array([r["has_specific_TM"] for r in rows]),
        "host": np.array([r["edge_id"].split("_")[0] for r in rows]),
        "chemsys": [r["chemsys"].split("-") for r in rows],
        "kept": {m: np.array([r[f"kept_{m}"] == "True" for r in rows]) for m in MODELS},
        "err": {m: np.abs(np.array([float(r[f"em_pred_{m}"] or "nan") for r in rows]) - dft) for m in MODELS},
    }


def anion_family(elements: list[str]) -> str:
    for family, anions in ANIONS:
        if any(e in elements for e in anions):
            return family
    return "other"


def neb_tables(rows: list[dict], n: int, rng: np.random.Generator) -> tuple[list, list, list]:
    """Per model and split; pairs of models on the common hops; and common hops by anion.
    Every interval resamples host structures."""
    e = neb_errors(rows)
    host = e["host"]
    everyone = np.all([e["kept"][m] for m in MODELS], axis=0)
    family = np.array([anion_family(c) for c in e["chemsys"]])
    table, pairs, anion = [], [], []
    for split, flag in SPLITS:
        in_split = e["with_U"] == flag
        common = in_split & everyone
        # hops where some model is off by more than LARGE_ERROR_EV, removed for every model
        clean = common & ~np.any([e["err"][m] > LARGE_ERROR_EV for m in MODELS], axis=0)
        for m in MODELS:
            own = in_split & e["kept"][m]
            low, high = interval(e["err"][m][common], n, rng, groups=host[common])
            table.append(
                {
                    "model": m,
                    "split": split,
                    "n_kept": int(own.sum()),
                    "mae_own_hops_eV": float(e["err"][m][own].mean()),
                    "n_common": int(common.sum()),
                    "n_hosts_common": len(set(host[common])),
                    "mae_common_eV": float(e["err"][m][common].mean()),
                    "ci_low_eV": low,
                    "ci_high_eV": high,
                    "median_abs_common_eV": float(np.median(e["err"][m][common])),
                    "n_large_removed": int((common & ~clean).sum()),
                    "mae_common_without_large_eV": float(e["err"][m][clean].mean()),
                }
            )
        duels = [("ours", m) for m in MODELS[1:]] + [
            ("authors_envtok", m) for m in ("authors_direct", *SEEDS)
        ]
        for first, second in duels:
            pairs.append(
                {
                    "split": split,
                    "first": first,
                    "second": second,
                    **paired_hops(e["err"][first][common], e["err"][second][common], host[common], n, rng),
                }
            )
        for fam in (*[f for f, _ in ANIONS], "other"):
            sel = common & (family == fam)
            if not sel.any():
                continue
            n_hosts = len(set(host[sel]))
            for m in MODELS:
                low, high = (
                    interval(e["err"][m][sel], n, rng, groups=host[sel]) if n_hosts > 1 else (np.nan, np.nan)
                )
                anion.append(
                    {
                        "split": split,
                        "anion": fam,
                        "model": m,
                        "n_hops": int(sel.sum()),
                        "n_hosts": n_hosts,
                        "mae_common_eV": float(e["err"][m][sel].mean()),
                        "ci_low_eV": low,
                        "ci_high_eV": high,
                    }
                )
    return table, pairs, anion


# ------------------------------------------------------------------ WBM and kappa
def wbm_tables(rows: list[dict], n: int, rng: np.random.Generator) -> list[dict]:
    """This work against each other model on the WBM relaxations. An unmatched structure
    scores STOL, as in the benchmark; the pair is also compared on the structures that
    match in both."""
    models = [c[: -len("_rmsd")] for c in rows[0] if c.endswith("_rmsd")]
    raw = {m: np.array([float(r[f"{m}_rmsd"] or "nan") for r in rows]) for m in models}
    out = []
    for other in models:
        if other == "ours":
            continue
        a, b = raw["ours"], raw[other]
        both = ~np.isnan(a) & ~np.isnan(b)
        row = {
            "first": "ours",
            "second": other,
            "mean_first": float(np.nan_to_num(a, nan=STOL).mean()),
            "mean_second": float(np.nan_to_num(b, nan=STOL).mean()),
            **paired(np.nan_to_num(a, nan=STOL), np.nan_to_num(b, nan=STOL), n, rng),
            "unmatched_first_only": int((np.isnan(a) & ~np.isnan(b)).sum()),
            "unmatched_second_only": int((~np.isnan(a) & np.isnan(b)).sum()),
        }
        row.update({f"matched_both_{k}": v for k, v in paired(a[both], b[both], n, rng).items()})
        out.append(row)
    return out


def kappa_tables(rows: list[dict], n: int, rng: np.random.Generator) -> list[dict]:
    """This work against each other model on kappa_SRME, on all structures and without
    those scored MAX_ERROR (imaginary modes or broken symmetry) in either model."""
    ids = sorted({r["id"] for r in rows})
    srme = {
        m: {r["id"]: float(r["srme"]) for r in rows if r["model"] == m} for m in {r["model"] for r in rows}
    }
    out = []
    for other in sorted(srme):
        if other == "ours":
            continue
        a = np.array([srme["ours"][i] for i in ids])
        b = np.array([srme[other][i] for i in ids])
        scored = (a < MAX_ERROR) & (b < MAX_ERROR)
        for label, sel in (("all", np.ones(len(ids), dtype=bool)), ("without_censored", scored)):
            out.append(
                {
                    "first": "ours",
                    "second": other,
                    "structures": label,
                    "mean_first": float(a[sel].mean()),
                    "mean_second": float(b[sel].mean()),
                    **paired(a[sel], b[sel], n, rng),
                }
            )
    return out


# -------------------------------------------------------------------- stability
def stability_tables(rows: list[dict]) -> dict:
    """Outcome counts with exact intervals, the two paired comparisons, the spread of the
    four random subsets, and the structures most models fail on.

    A run that is missing from the published files is in no denominator: shares,
    intervals and tests use the runs that exist, and a comparison of two or more models
    the runs that exist for all of them. Only the mean completion counts a missing run
    as zero, to match the published summary. Runs cut by the wall-clock limit and out-of-memory
    runs count as not diverged, so ``diverged_share`` is a lower bound;
    ``diverged_share_of_verdicts`` takes only the runs that ended as survived or diverged.
    """
    diverged, present, sizes, per_model = {}, {}, {}, {}
    for model in sorted({r["model"] for r in rows}):
        mine = sorted((r for r in rows if r["model"] == model), key=lambda r: int(r["idx"]))
        outcomes = [r["outcome"] for r in mine]
        diverged[model] = np.array([o == "diverged" for o in outcomes])
        present[model] = np.array([o != "missing" for o in outcomes])
        sizes.update({int(r["idx"]): int(float(r["natoms"])) for r in mine if r["natoms"]})
        k, n = int(diverged[model].sum()), int(present[model].sum())
        verdicts = outcomes.count("survived") + k
        low, high = clopper_pearson(k, n)
        verdict_low, verdict_high = clopper_pearson(k, verdicts)
        per_model[model] = {
            "n_runs": len(mine),
            **{f"n_{o}": outcomes.count(o) for o in ("survived", "diverged", "oom", "truncated", "missing")},
            "n_present": n,
            "mean_completion_pct": 100.0 * float(np.mean([float(r["nfs"] or 0.0) for r in mine])),
            "diverged_share": k / n,
            "diverged_ci_low": low,
            "diverged_ci_high": high,
            "n_verdict": verdicts,
            "diverged_share_of_verdicts": k / verdicts if verdicts else None,
            "diverged_of_verdicts_ci_low": verdict_low,
            "diverged_of_verdicts_ci_high": verdict_high,
        }

    def duel(first: str, second: str) -> dict:
        both = present[first] & present[second]
        a, b = diverged[first][both], diverged[second][both]
        table = [[int(a.sum()), int((~a).sum())], [int(b.sum()), int((~b).sum())]]
        return {
            "first": first,
            "second": second,
            "n_runs_in_both": int(both.sum()),
            "diverged": [int(a.sum()), int(b.sum())],
            "fisher_p": float(stats.fisher_exact(table)[1]),
            "mcnemar": mcnemar(a, b),
        }

    def share(model: str) -> float:
        return float(diverged[model].sum() / present[model].sum())

    selected = ("ours", "authors_envtok", "authors_direct")
    in_all_draws = np.all([present[s] for s in SEEDS], axis=0)
    count = np.sum([diverged[m] for m in AUTHORS], axis=0)
    hard = [int(i) for i in np.flatnonzero(count >= HARD)]
    return {
        "models": per_model,
        "pairs": [duel("ours", "authors_envtok"), duel("authors_envtok", "authors_direct")],
        "random_seeds": {
            **heterogeneity([int(diverged[s].sum()) for s in SEEDS], [int(present[s].sum()) for s in SEEDS]),
            "same_structures": cochran_q(np.column_stack([diverged[s][in_all_draws] for s in SEEDS])),
        },
        "selected_against_random": {
            "diverged_selected": [int(diverged[m].sum()) for m in selected],
            "diverged_random": [int(diverged[s].sum()) for s in SEEDS],
            "ranked_by": "diverged share of the runs that exist",
            "models_as_units": {
                "units": "three models of a selected subset against four of a random draw; "
                "two of the three are trainings of one subset, so they are not independent",
                **rank_test([share(m) for m in selected], [share(s) for s in SEEDS]),
            },
            "subsets_as_units": {
                "units": "two selected subsets against four random draws; the EnvTok subset "
                "is represented by the worse of its two trainings",
                **rank_test(
                    [max(share("ours"), share("authors_envtok")), share("authors_direct")],
                    [share(s) for s in SEEDS],
                ),
            },
        },
        "hard_structures": {
            "rule": f"diverged in at least {HARD} of the authors' {len(AUTHORS)} models",
            "idx": hard,
            "natoms": [sizes[i] for i in hard],
            "share_of_all_divergences": float(count[hard].sum() / count.sum()),
            "diverged_in_this_work": int(diverged["ours"][hard].sum()),
        },
    }


# ------------------------------------------------------------------ noise floor
def headline_metrics(results: Path, neb: list[dict]) -> list[dict]:
    """Every headline metric with the value of each model and of each random seed. The
    summary metrics, over which differences are counted, are the first fourteen and the
    two Li-barrier errors on common hops; the barrier error on each model's own hops is
    listed as published, but is taken over different hops and does not rank models."""
    r = load(results)
    rows = []

    def add(metric, unit, direction, values, note="", summary=False):
        rows.append(
            {
                "metric": metric,
                "unit": unit,
                "direction": direction,
                "summary": summary,
                "note": note,
                **values,
            }
        )

    val = r["val"]
    for key, metric, unit in (
        ("energy_mae_meV_per_atom", "OMat24 held-out energy MAE", "meV/atom"),
        ("force_mae_meV_per_A", "OMat24 held-out force MAE", "meV/A"),
        ("stress_mae_meV_per_A3", "OMat24 held-out stress MAE", "meV/A^3"),
    ):
        add(metric, unit, "lower_is_better", {m: val[m][key] for m in MODELS}, summary=True)

    domains = r["matpes"]["f_mae_comp"]["domains"]
    for dom, name in (("bulk", "MatPES bulk"), ("non_bulk", "MatPES non-bulk")):
        for est, what, note in (
            ("median", "force MAE per structure, median", ""),
            ("pooled_mean_MAE", "force MAE, pooled mean", "not robust: set by a few structures"),
        ):
            e = domains[dom]["estimators"][est]
            add(
                f"{name} {what}",
                "meV/A",
                "lower_is_better",
                {m: 1e3 * e[m] for m in MODELS},
                note,
                summary=True,
            )

    mc = r["matcalc"]
    signed = "differences are taken between absolute values"
    for key, stat, metric, unit, direction, scale, note in (
        ("eform", "mean", "MatCalc formation energy MAE", "meV/atom", "lower_is_better", 1e3, ""),
        ("kvrh", "median", "MatCalc bulk modulus, median signed error", "%", "closer_to_zero", 1, signed),
        ("gvrh", "median", "MatCalc shear modulus, median signed error", "%", "closer_to_zero", 1, signed),
        ("cv_abs", "median", "MatCalc heat capacity, median abs error", "%", "lower_is_better", 1, ""),
        ("softening", "median", "MatCalc force softening, median", "%", "lower_is_better", 1, ""),
    ):
        add(
            metric,
            unit,
            direction,
            {m: scale * mc[key]["models"][m][stat] for m in MODELS},
            note,
            summary=True,
        )

    st = r["stability"]
    speed = "this work scored at the authors' step speed"
    runs = {m: st[SPEED_MATCHED if m == "ours" else m] for m in MODELS}
    add(
        "MD mean completion",
        "%",
        "higher_is_better",
        {m: runs[m]["mean_completion_pct"] for m in MODELS},
        f"{speed}; a run missing from the published files counts as zero",
        summary=True,
    )
    add(
        "MD physically diverged runs",
        "% of runs",
        "lower_is_better",
        {m: 100.0 * runs[m]["n_diverged"] / (runs[m]["n_runs"] - runs[m]["n_missing"]) for m in MODELS},
        f"{speed}; share of the runs that exist",
        summary=True,
    )

    for split, name in (("without_U", "without U"), ("with_U", "with U")):
        own = "each model on its own converged hops, as published"
        add(
            f"NEB barrier MAE, hosts {name}",
            "meV",
            "lower_is_better",
            {m: 1e3 * r["neb"][m][split]["mae"] for m in MODELS},
            own,
        )
    for split, name in (("without_U", "without U"), ("with_U", "with U")):
        common = {row["model"]: 1e3 * row["mae_common_eV"] for row in neb if row["split"] == split}
        add(f"NEB barrier MAE on common hops, hosts {name}", "meV", "lower_is_better", common, summary=True)

    # share of non-bulk atoms that sit in structures whose force MAE exceeds 10 eV/A
    tail = [
        x for x in read_csv(results / "matpes/tables/f_mae_comp_exceedance.csv") if x["domain"] == "non_bulk"
    ]
    at = min(tail, key=lambda x: abs(float(x["threshold_meV_per_A"]) - 1e4))
    add(
        "MatPES non-bulk atoms in structures above 10 eV/A",
        "%",
        "lower_is_better",
        {m: 100.0 * float(at[m]) for m in MODELS},
        f"threshold {float(at['threshold_meV_per_A']):.5g} meV/A",
    )

    three = "run for three models only"
    add(
        "Diatomic curves with one well",
        "of 68",
        "higher_is_better",
        {
            m: v["single_well"]
            for m, v in read_json(results / "diatomics/diatomics_summary.json")["models"].items()
        },
        three,
    )
    kappa = read_json(results / "kappa/kappa_summary.json")["models"]
    add("kappa_SRME", "", "lower_is_better", {m: kappa[m]["kappa_srme"] for m in kappa if m in MODELS}, three)
    wbm = read_json(results / "wbm/wbm_summary.json")["models"]
    add("WBM mean RMSD", "", "lower_is_better", {m: wbm[m]["rmsd_mean"] for m in wbm if m in MODELS}, three)
    return rows


def _cost(value: float, direction: str) -> float:
    """A metric value on a scale where lower is better. A signed bias is judged by its size."""
    if direction == "higher_is_better":
        return -value
    return abs(value) if direction == "closer_to_zero" else value


def _better(advantage: float, other: str) -> str:
    return "envtok" if advantage > 0 else other if advantage < 0 else "neither"


def noise_floor(rows: list[dict]) -> list[dict]:
    """Set the gap between the two EnvTok trainings, and the differences of the authors'
    EnvTok model from the random subsets and from DIRECT, against the spread of the random
    subsets. ``envtok_advantage_over_*`` is positive where EnvTok is the better one."""
    out = []
    for row in rows:
        cost = {m: _cost(row[m], row["direction"]) for m in MODELS if row.get(m) is not None}
        new = {
            **{k: row[k] for k in ("metric", "unit", "direction", "summary")},
            **{m: row.get(m) for m in MODELS},
        }
        gap = abs(cost["ours"] - cost["authors_envtok"])
        new["gap_two_trainings"] = gap
        seeds = [cost[s] for s in SEEDS if s in cost]
        if len(seeds) == len(SEEDS):
            sd = float(np.std(seeds, ddof=1))
            p = p_value(gap / sd, TWO_MODELS)
            new.update(
                random_mean=float(np.mean([row[s] for s in SEEDS])),
                random_sd=sd,
                two_trainings_sd=gap / sd,
                two_trainings_p=p,
                two_trainings_distinguishable=p < LEVEL,
            )
            others = [("random", float(np.mean(seeds)), AGAINST_RANDOM_MEAN)]
            if "authors_direct" in cost:
                others.append(("direct", cost["authors_direct"], TWO_MODELS))
            for other, value, standard_error in others:
                advantage = value - cost["authors_envtok"]
                p = p_value(advantage / sd, standard_error)
                new.update(
                    {
                        f"envtok_advantage_over_{other}": advantage,
                        f"envtok_advantage_over_{other}_sd": advantage / sd,
                        f"envtok_vs_{other}_p": p,
                        f"envtok_vs_{other}_better": _better(advantage, other),
                        f"envtok_vs_{other}_resolved": p < LEVEL and abs(advantage) > gap,
                    }
                )
                if other == "random":
                    # how much of EnvTok's gain over random a second training moves
                    new["gap_two_trainings_over_gain"] = gap / advantage if advantage > 0 else None
        new["note"] = row["note"]
        out.append(new)
    return out


def summary_counts(floor: list[dict]) -> dict:
    """Over the summary metrics: where the two EnvTok trainings are distinguishable, and
    where EnvTok against the random subsets and against DIRECT is resolved, with the
    direction and the names of the metrics in each class."""
    rows = [r for r in floor if r["summary"]]

    def group(test) -> dict:
        metrics = [r["metric"] for r in rows if test(r)]
        return {"n": len(metrics), "metrics": metrics}

    def against(other: str) -> dict:
        def resolved(r):
            return r[f"envtok_vs_{other}_resolved"]

        def better(r):
            return r[f"envtok_vs_{other}_better"]

        return {
            "resolved_envtok_better": group(lambda r: resolved(r) and better(r) == "envtok"),
            "resolved_envtok_worse": group(lambda r: resolved(r) and better(r) == other),
            "not_resolved_envtok_better": group(lambda r: not resolved(r) and better(r) == "envtok"),
            "not_resolved_envtok_worse": group(lambda r: not resolved(r) and better(r) == other),
        }

    return {
        "level": LEVEL,
        "degrees_of_freedom": DOF,
        "threshold_sd_one_model_against_random_mean": SD_AGAINST_RANDOM_MEAN,
        "threshold_sd_two_single_models": SD_TWO_MODELS,
        "resolved": f"p < {LEVEL} and larger than the gap between the two EnvTok trainings",
        "n_summary_metrics": len(rows),
        "summary_metrics": [r["metric"] for r in rows],
        "two_trainings": {
            "distinguishable": group(lambda r: r["two_trainings_distinguishable"]),
            "not_distinguishable": group(lambda r: not r["two_trainings_distinguishable"]),
        },
        "envtok_against_random": against("random"),
        "envtok_against_direct": against("direct"),
    }


# ------------------------------------------------------------------------ output
def _write_csv(rows: list[dict], path: Path) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


SCOREBOARD = (  # metric of the noise floor, row label, decimals
    ("OMat24 held-out energy MAE", "Held-out OMat24, energy MAE (meV/atom)", 2),
    ("OMat24 held-out force MAE", "Held-out OMat24, force MAE (meV/A)", 1),
    ("MatPES bulk force MAE per structure, median", "MatPES bulk, median force MAE (meV/A)", 1),
    ("MatPES non-bulk force MAE per structure, median", "MatPES non-bulk, median force MAE (meV/A)", 1),
    ("MatCalc formation energy MAE", "Formation energy MAE (meV/atom)", 1),
    ("MatCalc shear modulus, median signed error", "Shear modulus, median signed error (%)", 1),
    ("MatCalc force softening, median", "Force softening, median (%)", 2),
    ("MD physically diverged runs", "MD runs physically diverged (% of runs)", 2),
    ("NEB barrier MAE on common hops, hosts without U", "Li barriers on common hops, no U (meV)", 0),
    ("NEB barrier MAE on common hops, hosts with U", "Li barriers on common hops, with U (meV)", 0),
)


def _p_text(p: float) -> str:
    """A p-value to three decimals, or to as many as show on which side of LEVEL it lies."""
    if p < 0.0005:
        return "p < 0.001"
    digits = 3
    while float(f"{p:.{digits}f}") == LEVEL != p and digits < 6:
        digits += 1
    return f"p = {p:.{digits}f}"


def scoreboard(floor: list[dict]) -> str:
    """The headline metrics as a Markdown table. The last three columns give differences in
    standard deviations of the four random subsets, each with its two-sided p-value: the
    gap between the two EnvTok trainings, and whether the authors' EnvTok model is better
    or worse than the random mean and than DIRECT."""
    by = {r["metric"]: r for r in floor}
    lines = [
        "| Metric | This work | Authors, EnvTok | Authors, DIRECT | Authors, random (4 draws) | MACE-OMAT-0 "
        "| Two trainings (SD) | EnvTok against random (SD) | EnvTok against DIRECT (SD) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for metric, label, digits in SCOREBOARD:
        r = by[metric]
        cells = [f"{r[m]:.{digits}f}" for m in ("ours", "authors_envtok", "authors_direct")]
        cells.append(f"{r['random_mean']:.{digits}f} ± {r['random_sd']:.{digits}f}")
        cells.append(f"{r['mace_omat0']:.{digits}f}")
        cells.append(f"{r['two_trainings_sd']:.1f} ({_p_text(r['two_trainings_p'])})")
        for other in ("random", "direct"):
            sd = r[f"envtok_advantage_over_{other}_sd"]
            cells.append(
                f"{abs(sd):.1f} {'better' if sd > 0 else 'worse'} ({_p_text(r[f'envtok_vs_{other}_p'])})"
            )
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="results/paired")
    p.add_argument("--bootstrap", type=int, default=10_000, help="resamples per interval")
    p.add_argument("--seed", type=int, default=0)


def run(args: argparse.Namespace) -> None:
    results, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    neb, pairs, anion = neb_tables(read_csv(results / "nebdft2k/nebdft2k_hops.csv"), args.bootstrap, rng)
    wbm = wbm_tables(read_csv(results / "wbm/wbm_structures.csv"), args.bootstrap, rng)
    kappa = kappa_tables(read_csv(results / "kappa/kappa_structures.csv"), args.bootstrap, rng)
    stability = stability_tables(read_csv(results / "stability/stability_runs.csv"))
    floor = noise_floor(headline_metrics(results, neb))
    counts = summary_counts(floor)
    for name, table in (
        ("neb", neb),
        ("neb_pairs", pairs),
        ("neb_by_anion", anion),
        ("wbm_pairs", wbm),
        ("kappa_pairs", kappa),
        ("noise_floor", floor),
    ):
        _write_csv(table, out / f"{name}.csv")
    # the intervals depend on the seed and the number of resamples
    settings = {
        "seed": args.seed,
        "resamples": args.bootstrap,
        "interval": "95 % percentile bootstrap",
        "resampled": "host structures for the Li barriers, structures elsewhere",
    }
    (out / "stability.json").write_text(json.dumps(stability, indent=1) + "\n")
    (out / "settings.json").write_text(json.dumps(settings, indent=1) + "\n")
    (out / "summary.json").write_text(json.dumps(counts, indent=1) + "\n")
    (out / "scoreboard.md").write_text(scoreboard(floor))

    def tally(classes: dict) -> str:
        better, worse = classes["resolved_envtok_better"]["n"], classes["resolved_envtok_worse"]["n"]
        return f"{better + worse} ({better} with EnvTok better, {worse} with EnvTok worse)"

    print(
        f"{len(floor)} metrics -> {out}/noise_floor.csv; of the {counts['n_summary_metrics']} summary "
        f"metrics the two trainings are distinguishable on "
        f"{counts['two_trainings']['distinguishable']['n']}, "
        f"EnvTok against random is resolved on {tally(counts['envtok_against_random'])} "
        f"and against DIRECT on {tally(counts['envtok_against_direct'])}"
    )
