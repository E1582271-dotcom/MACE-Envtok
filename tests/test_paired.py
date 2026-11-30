"""Paired statistics: the estimators on inputs with known answers, and the numbers the
result files give, which the README quotes."""

import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from envtok_mace.analysis import paired

RESULTS = Path(__file__).parents[1] / "results"


def _rng():
    return np.random.default_rng(0)


def test_identical_errors_differ_by_exactly_zero():
    a = np.random.default_rng(1).random(200)
    out = paired.paired(a, a.copy(), 500, _rng())
    assert out["difference"] == 0.0 and out["ci_low"] == 0.0 and out["ci_high"] == 0.0
    assert out["first_better"] == 0 and out["ties"] == 200 and out["wilcoxon_p"] == 1.0


def test_the_paired_interval_covers_a_known_difference_and_is_narrower_than_unpaired():
    rng = np.random.default_rng(2)
    base = rng.exponential(1.0, 2000)  # item difficulty shared by both models
    a, b = base + rng.normal(0.05, 0.02, 2000), base
    out = paired.paired(a, b, 2000, _rng())
    assert out["ci_low"] < 0.05 < out["ci_high"] and out["ci_low"] > 0.0
    assert out["ci_high"] - out["ci_low"] < 0.01  # an unpaired interval would be about 0.12 wide
    assert out["first_better"] < 100 and out["wilcoxon_p"] < 1e-10


def test_exact_binomial_interval_and_mcnemar():
    low, high = paired.clopper_pearson(0, 80)
    assert low == 0.0 and high == pytest.approx(1.0 - 0.025 ** (1 / 80))
    assert paired.clopper_pearson(80, 80) == (pytest.approx(0.025 ** (1 / 80)), 1.0)
    first = np.array([True] * 6 + [False] * 74)
    second = np.zeros(80, dtype=bool)
    out = paired.mcnemar(second, first)
    assert out == {"only_first": 0, "only_second": 6, "p": pytest.approx(2 * 0.5**6)}
    assert paired.mcnemar(first, first)["p"] == 1.0


# ------------------------------------------------------- hops that share a host
def test_a_resample_of_hosts_averages_every_hop_of_the_drawn_hosts():
    values = np.array([1.0, 2.0, 3.0, 10.0, 20.0, 7.0])
    hosts = np.array(["a", "a", "a", "b", "b", "c"])
    means = paired.bootstrap_means(values, 50, _rng(), groups=hosts)
    drawn = _rng().integers(0, 3, (50, 3))  # the same draws, of the hosts a, b, c in sorted order
    by_host = [values[hosts == h] for h in ("a", "b", "c")]
    expected = [np.concatenate([by_host[j] for j in row]).mean() for row in drawn]
    assert means == pytest.approx(expected)
    # a host of its own for every value is the plain bootstrap
    alone = paired.bootstrap_means(values, 50, _rng(), groups=np.arange(6))
    assert alone == pytest.approx(paired.bootstrap_means(values, 50, _rng()))


def test_the_interval_over_hosts_is_wider_than_over_hops_when_hops_cluster():
    rng = np.random.default_rng(3)
    hosts = np.repeat(np.arange(40), 8)
    values = rng.normal(0.0, 1.0, 40)[hosts] + rng.normal(0.0, 0.05, 320)  # a host sets its hops
    low, high = paired.interval(values, 2000, _rng())
    host_low, host_high = paired.interval(values, 2000, _rng(), groups=hosts)
    assert host_high - host_low > 2.0 * (high - low)
    # the standard error over 40 independent hosts, which the hop-level interval misses
    assert host_high - host_low == pytest.approx(
        2 * 1.96 * values.reshape(40, 8).mean(1).std() / 40**0.5, rel=0.15
    )


def test_hops_are_tested_through_their_host_means():
    # one host with twelve hops on which the first model is better, five hosts with one hop each
    hosts = np.array(["big"] * 12 + [f"h{i}" for i in range(5)])
    d = np.array([-0.10 - 0.001 * i for i in range(12)] + [0.02, 0.03, 0.04, 0.05, 0.06])
    out = paired.paired_hops(d, np.zeros(17), hosts, 300, _rng())
    assert (out["n_hops"], out["n_hosts"]) == (17, 6)
    assert (out["hops_first_better"], out["hosts_first_better"]) == (12, 1)
    assert out["difference"] == pytest.approx(d.mean())
    host_means = np.array([d[:12].mean(), 0.02, 0.03, 0.04, 0.05, 0.06])
    assert out["wilcoxon_p_hosts"] == pytest.approx(stats.wilcoxon(host_means).pvalue)
    assert out["wilcoxon_p_hosts"] > 0.2 > 0.05 > stats.wilcoxon(d).pvalue  # hop by hop it looks clear
    assert "wilcoxon_p" not in out and "first_better" not in out  # no count without its level


def _hop(i, with_u, dft, **models):
    # two consecutive hops share a host structure
    row = {"edge_id": f"mp-{i // 2}_{i}_0", "chemsys": "Li-O-P" if i % 2 else "Li-P-S"}
    row["has_specific_TM"] = str(with_u)
    row["em_dft"] = str(dft)
    for m in paired.MODELS:
        pred, kept = models.get(m, (dft, True))
        row[f"em_pred_{m}"], row[f"kept_{m}"] = str(pred), str(kept)
    return row


def test_models_are_compared_on_the_hops_all_of_them_kept():
    rows = [
        _hop(0, False, 0.5, ours=(0.6, True), authors_envtok=(0.5, True)),
        _hop(1, False, 0.5, ours=(0.7, True), authors_envtok=(0.5, True)),
        # the hop this work is worst on is one the authors' model did not converge
        _hop(2, False, 0.5, ours=(3.5, True), authors_envtok=(0.5, False)),
        _hop(4, True, 0.5, ours=(0.5, True)),
        _hop(6, True, 0.5, ours=(0.5, True)),
    ]
    table, pairs, anion = paired.neb_tables(rows, 200, _rng())
    ours = next(r for r in table if r["model"] == "ours" and r["split"] == "without_U")
    assert ours["n_kept"] == 3 and ours["mae_own_hops_eV"] == pytest.approx((0.1 + 0.2 + 3.0) / 3)
    assert ours["n_common"] == 2 and ours["mae_common_eV"] == pytest.approx(0.15)
    assert ours["n_hosts_common"] == 1
    with_u = next(r for r in table if r["model"] == "ours" and r["split"] == "with_U")
    assert (with_u["n_common"], with_u["n_hosts_common"]) == (2, 2)
    duel = next(r for r in pairs if r["split"] == "without_U" and r["second"] == "authors_envtok")
    assert (duel["n_hops"], duel["n_hosts"]) == (2, 1) and duel["difference"] == pytest.approx(0.15)
    assert duel["hops_first_better"] == 0 and duel["hosts_first_better"] == 0
    # one host cannot be resampled into an interval of any width
    assert duel["ci_low"] == pytest.approx(0.15) and duel["ci_high"] == pytest.approx(0.15)
    assert {(r["anion"], r["n_hops"], r["n_hosts"]) for r in anion if r["split"] == "without_U"} == {
        ("oxide", 1, 1),
        ("sulfide", 1, 1),
    }


def test_the_intervals_of_the_barrier_tables_resample_hosts():
    # in each split two hosts with twelve hops each; every hop of a host is off by the same amount
    rows = [
        {
            **_hop(i, with_u, 0.5, ours=(0.6 if i < 12 else 0.8, True)),
            "edge_id": f"mp-{with_u}{i // 12}_{i}_0",
        }
        for with_u in (False, True)
        for i in range(24)
    ]
    table, _, anion = paired.neb_tables(rows, 200, _rng())
    by_anion = {(r["split"], r["anion"]): r for r in anion if r["model"] == "ours"}
    assert {(k, r["n_hops"], r["n_hosts"]) for k, r in by_anion.items()} == {
        (("without_U", "oxide"), 12, 2),
        (("without_U", "sulfide"), 12, 2),
        (("with_U", "oxide"), 12, 2),
        (("with_U", "sulfide"), 12, 2),
    }
    for row in (table[0], *by_anion.values()):
        assert row["model"] == "ours" and row["mae_common_eV"] == pytest.approx(0.2)
        # two draws of two hosts give 0.1, 0.2 or 0.3; draws of single hops would give an
        # interval strictly inside these ends
        assert (row["ci_low_eV"], row["ci_high_eV"]) == pytest.approx((0.1, 0.3))


# ------------------------------------------------------------------ noise floor
def test_thresholds_are_the_student_t_levels_for_four_draws():
    t = stats.t.ppf(0.975, 3)
    assert paired.DOF == 3 and paired.LEVEL == 0.05
    assert paired.SD_AGAINST_RANDOM_MEAN == pytest.approx(t * math.sqrt(1 + 1 / 4))
    assert paired.SD_TWO_MODELS == pytest.approx(t * math.sqrt(2))
    assert round(paired.SD_AGAINST_RANDOM_MEAN, 2) == 3.56 and round(paired.SD_TWO_MODELS, 2) == 4.50
    assert paired.p_value(paired.SD_AGAINST_RANDOM_MEAN, paired.AGAINST_RANDOM_MEAN) == pytest.approx(0.05)
    assert paired.p_value(-paired.SD_TWO_MODELS, paired.TWO_MODELS) == pytest.approx(0.05)
    # twice the standard deviation is left by one new random draw in six
    assert paired.p_value(2.0, paired.AGAINST_RANDOM_MEAN) == pytest.approx(0.1716, abs=1e-4)
    assert paired.p_value(3.0, paired.TWO_MODELS) == pytest.approx(2 * stats.t.sf(3 / math.sqrt(2), 3))


BASE = {"metric": "m", "unit": "", "direction": "lower_is_better", "summary": True, "note": ""}
DRAWS = dict(zip(paired.SEEDS, (10.0, 10.2, 9.8, 10.0)))  # mean 10, sd 0.1633
SD = float(np.std(list(DRAWS.values()), ddof=1))


def test_a_method_difference_is_resolved_by_its_p_value_and_the_gap_of_two_trainings():
    clear = {**BASE, **DRAWS, "ours": 8.0, "authors_envtok": 8.1, "authors_direct": 12.0, "mace_omat0": 5.0}
    # the same gain over random, but a second training of the subset moves the metric by more
    blurred = {**clear, "ours": 10.1}
    # three standard deviations from the random mean and four from DIRECT: above twice the spread,
    # below both 5 % levels
    weak = {**clear, "ours": 10.0 - 3 * SD, "authors_envtok": 10.0 - 3 * SD, "authors_direct": 10.0 + SD}
    a, b, c = paired.noise_floor([clear, blurred, weak])

    assert a["random_sd"] == pytest.approx(0.1633, abs=1e-4)
    assert a["envtok_advantage_over_random"] == pytest.approx(1.9)
    assert a["envtok_advantage_over_random_sd"] == pytest.approx(1.9 / SD)
    assert a["envtok_vs_random_p"] == pytest.approx(2 * stats.t.sf(1.9 / SD / math.sqrt(1.25), 3))
    assert a["envtok_vs_direct_p"] == pytest.approx(2 * stats.t.sf(3.9 / SD / math.sqrt(2), 3))
    assert a["two_trainings_sd"] == pytest.approx(0.1 / SD)
    assert a["two_trainings_p"] == pytest.approx(2 * stats.t.sf(0.1 / SD / math.sqrt(2), 3))
    assert a["envtok_vs_random_resolved"] and a["envtok_vs_direct_resolved"]
    assert not a["two_trainings_distinguishable"]
    assert a["gap_two_trainings_over_gain"] == pytest.approx(0.1 / 1.9)

    assert b["two_trainings_distinguishable"] and b["envtok_vs_random_p"] < 0.01
    assert not b["envtok_vs_random_resolved"]  # 1.9 gained, 2.0 between the two trainings
    assert b["envtok_vs_direct_resolved"]  # 3.9 against DIRECT is more than the 2.0

    assert c["envtok_advantage_over_random_sd"] == pytest.approx(3.0)
    assert c["envtok_vs_random_p"] == pytest.approx(0.0748, abs=1e-4) and not c["envtok_vs_random_resolved"]
    assert c["envtok_advantage_over_direct_sd"] == pytest.approx(4.0)
    assert c["envtok_vs_direct_p"] == pytest.approx(0.0663, abs=1e-4) and not c["envtok_vs_direct_resolved"]


def test_differences_are_signed_so_that_positive_means_envtok_is_better():
    worse = {**BASE, **DRAWS, "ours": 11.0, "authors_envtok": 11.0, "authors_direct": 10.5, "mace_omat0": 5.0}
    higher = {**worse, "direction": "higher_is_better"}
    low, high = paired.noise_floor([worse, higher])
    assert low["envtok_advantage_over_random_sd"] == pytest.approx(-1.0 / SD)
    assert low["envtok_advantage_over_direct_sd"] == pytest.approx(-0.5 / SD)
    assert (low["envtok_vs_random_better"], low["envtok_vs_direct_better"]) == ("random", "direct")
    assert low["envtok_vs_random_resolved"]  # resolved, and against EnvTok
    assert low["gap_two_trainings_over_gain"] is None  # there is no gain to set the gap against
    # the same numbers where higher is better
    assert high["envtok_advantage_over_random_sd"] == pytest.approx(1.0 / SD)
    assert (high["envtok_vs_random_better"], high["envtok_vs_direct_better"]) == ("envtok", "envtok")
    assert high["envtok_vs_random_p"] == pytest.approx(low["envtok_vs_random_p"])


def test_a_signed_bias_is_compared_by_its_size():
    row = {**BASE, "unit": "%", "direction": "closer_to_zero"}
    row.update(dict(zip(paired.SEEDS, (-6.0, -5.0, -5.5, -5.5))))
    row.update(ours=-4.9, authors_envtok=5.8, authors_direct=-8.0, mace_omat0=1.4)
    (out,) = paired.noise_floor([row])
    assert out["gap_two_trainings"] == pytest.approx(0.9)
    assert (
        out["envtok_advantage_over_direct"] == pytest.approx(2.2)
        and out["envtok_vs_direct_better"] == "envtok"
    )
    assert (
        out["envtok_advantage_over_random"] == pytest.approx(-0.3)
        and out["envtok_vs_random_better"] == "random"
    )
    assert out["random_mean"] == pytest.approx(-5.5)  # reported signed, as in the tables


def test_the_scoreboard_says_better_or_worse_and_gives_the_p_value():
    rows = []
    for metric, _, _ in paired.SCOREBOARD:
        rows.append({**BASE, **DRAWS, "metric": metric, "ours": 9.0, "authors_envtok": 10.5})
        rows[-1].update(authors_direct=10.5 + 5 * SD, mace_omat0=5.0)
    floor = paired.noise_floor(rows)
    header, _, first, *_ = paired.scoreboard(floor).splitlines()
    assert header.endswith("| Two trainings (SD) | EnvTok against random (SD) | EnvTok against DIRECT (SD) |")
    assert "−" not in header  # no signed header over a difference without a sign
    cells = [c.strip() for c in first.split("|")]
    p_trainings = 2 * stats.t.sf(1.5 / SD / math.sqrt(2), 3)
    p_random = 2 * stats.t.sf(0.5 / SD / math.sqrt(1.25), 3)
    assert cells[-4] == f"{1.5 / SD:.1f} (p = {p_trainings:.3f})"
    assert cells[-3] == f"{0.5 / SD:.1f} worse (p = {p_random:.3f})"
    assert cells[-2] == "5.0 better (p = 0.038)"


def test_a_p_value_that_rounds_to_the_level_is_printed_with_the_digits_that_decide():
    assert paired._p_text(0.04974) == "p = 0.0497"  # counted as below 0.05, so not printed as 0.050
    assert paired._p_text(0.05031) == "p = 0.0503"
    assert paired._p_text(0.049962) == "p = 0.04996"
    assert paired._p_text(0.05) == "p = 0.050"
    assert paired._p_text(0.0494) == "p = 0.049" and paired._p_text(0.0506) == "p = 0.051"
    assert paired._p_text(0.0004) == "p < 0.001" and paired._p_text(0.2184) == "p = 0.218"


def test_counts_run_over_the_summary_metrics_only():
    better = {**BASE, **DRAWS, "ours": 8.0, "authors_envtok": 8.1, "authors_direct": 12.0, "mace_omat0": 5.0}
    worse = {**better, "metric": "w", "ours": 11.9, "authors_envtok": 12.0, "authors_direct": 9.0}
    unclear = {**better, "metric": "u", "ours": 10.0, "authors_envtok": 9.9, "authors_direct": 10.1}
    left_out = {**better, "metric": "not counted", "summary": False}
    counts = paired.summary_counts(paired.noise_floor([better, worse, unclear, left_out]))
    assert counts["n_summary_metrics"] == 3 and "not counted" not in counts["summary_metrics"]
    for other in ("random", "direct"):
        classes = counts[f"envtok_against_{other}"]
        assert classes["resolved_envtok_better"] == {"n": 1, "metrics": ["m"]}
        assert classes["resolved_envtok_worse"] == {"n": 1, "metrics": ["w"]}
        assert classes["not_resolved_envtok_better"] == {"n": 1, "metrics": ["u"]}
        assert classes["not_resolved_envtok_worse"] == {"n": 0, "metrics": []}
    assert counts["two_trainings"]["distinguishable"]["n"] == 0
    assert counts["threshold_sd_two_single_models"] == pytest.approx(4.5007, abs=1e-4)


# -------------------------------------------------------------------- stability
def test_groups_with_one_rate_are_not_called_heterogeneous():
    same = paired.heterogeneity([20, 21, 19, 20], [80] * 4)
    spread = paired.heterogeneity([14, 15, 33, 23], [80] * 4)
    assert same["p"] > 0.9 and same["permutation_p"] > 0.9
    assert spread["chi2"] == pytest.approx(14.9146, abs=1e-3) and spread["p"] == pytest.approx(
        0.00189, abs=1e-5
    )
    assert spread["sd_between_groups"] > 2 * spread["sd_binomial"]
    # each group enters with its own number of trials
    uneven = paired.heterogeneity([14, 15, 33, 23], [80, 80, 80, 79])
    table = np.array([[14, 15, 33, 23], [66, 65, 47, 56]])
    assert uneven["chi2"] == pytest.approx(stats.chi2_contingency(table, correction=False)[0])
    assert uneven["n_per_group"] == [80, 80, 80, 79] and uneven["chi2"] != pytest.approx(spread["chi2"])
    assert uneven["permutation_p"] == pytest.approx(0.001726, abs=1e-6)


def test_the_permutation_p_value_of_unrelated_groups_is_exact():
    # with two groups it is Fisher's exact test
    two = paired.heterogeneity([5, 1], [6, 7])
    assert two["permutation_p"] == pytest.approx(stats.fisher_exact([[5, 1], [1, 6]])[1])
    # three groups: every way to place the three events among the seven trials
    events, sizes = np.array([2, 0, 1]), np.array([3, 2, 2])
    group = np.repeat(np.arange(3), sizes)

    def chi2(k):
        return stats.chi2_contingency(np.array([k, sizes - k]), correction=False)[0]

    placed = [np.bincount(group[list(c)], minlength=3) for c in itertools.combinations(range(7), 3)]
    exact = np.mean([chi2(k) >= chi2(events) - 1e-12 for k in placed])
    assert len(placed) == 35 and exact == pytest.approx(23 / 35)
    assert paired.heterogeneity(events, sizes)["permutation_p"] == pytest.approx(exact)


def test_cochran_q_on_a_case_computed_by_hand():
    # six items, three groups; group totals 5, 3, 1; item totals 2, 2, 1, 3, 1, 0
    outcomes = np.array([[1, 1, 0], [1, 1, 0], [1, 0, 0], [1, 1, 1], [1, 0, 0], [0, 0, 0]], dtype=bool)
    out = paired.cochran_q(outcomes)
    # Q = (k - 1) (k sum C^2 - N^2) / (k N - sum R^2) = 2 (3 * 35 - 81) / (3 * 9 - 19)
    assert out["cochran_q"] == pytest.approx(6.0) and out["dof"] == 2
    assert out["p"] == pytest.approx(math.exp(-3.0))
    assert out["events"] == [5, 3, 1] and out["n_items"] == 6
    assert out["sd_between_groups"] == pytest.approx(2.0)
    assert out["sd_expected"] == pytest.approx(math.sqrt(8 / 6))  # sum R (k - R) / (k (k - 1))
    assert out["cochran_q"] == pytest.approx(2 * (out["sd_between_groups"] / out["sd_expected"]) ** 2)
    # the exact null: every placement of each item's events among the three groups
    placements = [
        sorted(set(itertools.permutations(row)))
        for row in outcomes.tolist()  # an item with no or with three events has one placement
    ]
    totals = np.array([np.sum(table, axis=0) for table in itertools.product(*placements)])
    exact = np.mean(totals.std(axis=1, ddof=1) >= 2.0 - 1e-12)
    assert exact == pytest.approx(6 / 81)  # the totals 5, 3 and 1 in each of their six orders
    assert out["permutation_p"] == pytest.approx(exact)
    # the root mean square, over the same placements, of the standard deviation of the totals
    assert out["sd_expected"] == pytest.approx(math.sqrt(np.mean(totals.var(axis=1, ddof=1))))
    # groups that never differ on an item carry no evidence
    flat = paired.cochran_q(np.array([[True] * 3, [False] * 3]))
    assert flat["cochran_q"] == 0.0 and flat["p"] == 1.0 and flat["permutation_p"] == 1.0


def test_the_permutation_p_value_of_matched_groups_is_exact():
    # four groups: an item with two events has six placements, one with one or three has four
    outcomes = np.array(
        [[1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 1, 0], [1, 1, 0, 0], [0, 1, 0, 0], [1, 1, 1, 1], [1, 0, 1, 0]],
        dtype=bool,
    )
    placements = [sorted(set(itertools.permutations(row))) for row in outcomes.tolist()]
    totals = np.array([np.sum(table, axis=0) for table in itertools.product(*placements)])
    assert len(totals) == 6**3 * 4**3
    observed = outcomes.sum(axis=0)  # 6, 5, 3, 1
    exact = np.mean(totals.var(axis=1) >= observed.var() - 1e-12)
    out = paired.cochran_q(outcomes)
    assert out["permutation_p"] == pytest.approx(exact) and 0.0 < exact < 0.5
    assert out["sd_expected"] == pytest.approx(math.sqrt(np.mean(totals.var(axis=1, ddof=1))))
    # the order of the items does not matter, and an item without a difference changes nothing
    more = np.vstack([outcomes[::-1], [[False] * 4, [True] * 4]])
    assert paired.cochran_q(more)["permutation_p"] == pytest.approx(exact)
    assert paired.cochran_q(more)["cochran_q"] == pytest.approx(out["cochran_q"])


def test_exact_rank_tests_with_models_and_with_subsets_as_units():
    drawn = [14 / 80, 15 / 80, 33 / 80, 23 / 79]
    models = paired.rank_test([0.0, 6 / 80, 9 / 80], drawn)
    assert models["p_one_sided"] == pytest.approx(1 / 35) and models["p_two_sided"] == pytest.approx(2 / 35)
    subsets = paired.rank_test([6 / 80, 9 / 80], drawn)
    assert subsets["p_one_sided"] == pytest.approx(1 / 15) and subsets["p_two_sided"] == pytest.approx(2 / 15)


def _runs(model, outcomes):
    completed = {"survived": "1.0", "diverged": "0.5", "truncated": "0.8", "oom": "0.4", "missing": ""}
    return [
        {
            "model": model,
            "idx": str(i),
            "natoms": "" if o == "missing" else "100",
            "outcome": o,
            "nfs": completed[o],
        }
        for i, o in enumerate(outcomes)
    ]


def _outcomes(diverged=(), **others):
    out = ["survived"] * 10
    for i in diverged:
        out[i] = "diverged"
    for outcome, where in others.items():
        for i in where:
            out[i] = outcome
    return out


@pytest.fixture(scope="module")
def ten_runs():
    rows = (
        _runs("ours", _outcomes(diverged=range(5)))
        + _runs("authors_envtok", _outcomes(diverged=[0, 9]))
        + _runs("authors_direct", _outcomes(diverged=range(4), truncated=[4, 5], missing=[8, 9]))
        + _runs("rdm1", _outcomes(diverged=range(3)))
        + _runs("rdm2", _outcomes(diverged=range(4)))
        + _runs("rdm3", _outcomes(diverged=[0, 1, 2, 3, 4, 9]))
        + _runs("rdm4", _outcomes(diverged=range(4), missing=[9]))
        + _runs("mace_omat0", _outcomes(diverged=[0], oom=[1], truncated=[2]))
    )
    return paired.stability_tables(rows)


def test_a_missing_run_is_in_no_denominator(ten_runs):
    rdm4 = ten_runs["models"]["rdm4"]
    assert (rdm4["n_runs"], rdm4["n_missing"], rdm4["n_present"]) == (10, 1, 9)
    assert rdm4["diverged_share"] == pytest.approx(4 / 9)
    assert (rdm4["diverged_ci_low"], rdm4["diverged_ci_high"]) == pytest.approx(paired.clopper_pearson(4, 9))
    # only the mean completion counts the missing run, as zero: 4 runs at 0.5 and 5 at 1.0 over 10
    assert rdm4["mean_completion_pct"] == pytest.approx(70.0)
    draws = ten_runs["random_seeds"]
    assert draws["events"] == [3, 4, 6, 4] and draws["n_per_group"] == [10, 10, 10, 9]
    # on the nine structures all four draws ran, the third draw loses the divergence of the tenth
    matched = draws["same_structures"]
    assert matched["n_items"] == 9 and matched["events"] == [3, 4, 5, 4]


def test_two_models_are_compared_on_the_runs_both_have(ten_runs):
    # the tenth run diverged in the authors' EnvTok model; DIRECT has neither the ninth nor the tenth
    _, duel = ten_runs["pairs"]
    assert (duel["first"], duel["second"]) == ("authors_envtok", "authors_direct")
    assert duel["n_runs_in_both"] == 8 and duel["diverged"] == [1, 4]
    assert duel["fisher_p"] == pytest.approx(stats.fisher_exact([[1, 7], [4, 4]])[1])
    assert duel["fisher_p"] != pytest.approx(stats.fisher_exact([[2, 8], [4, 6]])[1])
    assert duel["mcnemar"] == {"only_first": 0, "only_second": 3, "p": pytest.approx(0.25)}
    assert ten_runs["pairs"][0]["n_runs_in_both"] == 10


def test_runs_without_a_verdict_are_reported_next_to_the_main_share(ten_runs):
    direct = ten_runs["models"]["authors_direct"]
    assert direct["diverged_share"] == pytest.approx(4 / 8)  # truncated runs count as not diverged
    assert direct["n_verdict"] == 6 and direct["diverged_share_of_verdicts"] == pytest.approx(4 / 6)
    omat = ten_runs["models"]["mace_omat0"]
    assert omat["n_verdict"] == 8 and omat["diverged_share_of_verdicts"] == pytest.approx(1 / 8)
    assert omat["diverged_of_verdicts_ci_high"] == pytest.approx(paired.clopper_pearson(1, 8)[1])


def test_models_are_ranked_by_share_and_the_envtok_subset_by_the_worse_of_its_two_trainings(ten_runs):
    ranks = ten_runs["selected_against_random"]
    draws = [3 / 10, 4 / 10, 6 / 10, 4 / 9]

    def exact(selected, alternative):
        return stats.mannwhitneyu(selected, draws, alternative=alternative, method="exact").pvalue

    # shares of the runs that exist: DIRECT, with 4 of its 8, lies above the two draws with 4 of 10
    # and of 9. As models, 20 of the 35 orderings put the three selected ones at least as low
    assert ranks["models_as_units"]["p_one_sided"] == pytest.approx(exact([5 / 10, 2 / 10, 4 / 8], "less"))
    assert ranks["models_as_units"]["p_one_sided"] == pytest.approx(20 / 35)
    # as subsets the worse training, 5 of 10, stands for EnvTok: 13 of the 15 orderings
    assert ranks["subsets_as_units"]["p_one_sided"] == pytest.approx(exact([5 / 10, 4 / 8], "less"))
    assert ranks["subsets_as_units"]["p_one_sided"] == pytest.approx(13 / 15)
    assert ranks["subsets_as_units"]["p_two_sided"] == pytest.approx(exact([5 / 10, 4 / 8], "two-sided"))


def test_hard_structures_are_counted_over_the_authors_models(ten_runs):
    hard = ten_runs["hard_structures"]
    # the first four structures diverge in 7, 5, 5 and 4 of the authors' seven models, which
    # diverge 24 times in all; this work, which diverges on five structures, is not counted
    assert hard["idx"] == [0, 1, 2, 3] and hard["natoms"] == [100] * 4
    assert hard["share_of_all_divergences"] == pytest.approx(21 / 24)
    assert hard["diverged_in_this_work"] == 4


# ------------------------------------------------- the numbers of the result files
@pytest.fixture(scope="module")
def tables():
    if not (RESULTS / "paired/neb.csv").exists():
        pytest.skip("results/paired has not been written")

    def read(name):
        with (RESULTS / "paired" / name).open() as fh:
            return list(csv.DictReader(fh))

    return read


def test_the_tables_are_those_the_code_gives_today(tables):
    hops = paired.read_csv(RESULTS / "nebdft2k/nebdft2k_hops.csv")
    rows, _, anion = paired.neb_tables(hops, 2000, _rng())
    for new, old in zip(rows, tables("neb.csv"), strict=True):
        assert new["mae_common_eV"] == pytest.approx(float(old["mae_common_eV"]), rel=1e-5)
        assert str(new["n_hosts_common"]) == old["n_hosts_common"]
    # the stored intervals are over hosts: fewer resamples of hosts land on them, to bootstrap
    # noise; resamples of hops end 0.005 eV lower for this work without U
    for new, old in zip(rows + anion, tables("neb.csv") + tables("neb_by_anion.csv"), strict=True):
        assert (new["model"], new["split"], new.get("anion")) == (
            old["model"],
            old["split"],
            old.get("anion"),
        )
        if new["model"] == "ours" and new.get("anion", "oxide") == "oxide":
            assert new["ci_low_eV"] == pytest.approx(float(old["ci_low_eV"]), abs=4e-3)
            assert new["ci_high_eV"] == pytest.approx(float(old["ci_high_eV"]), abs=4e-3)


def test_barriers_on_common_hops(tables):
    neb = {(r["model"], r["split"]): r for r in tables("neb.csv")}
    assert {(r["split"], r["n_common"], r["n_hosts_common"]) for r in neb.values()} == {
        ("without_U", "552", "243"),
        ("with_U", "936", "546"),
    }
    expected = {
        "ours": (0.1019, 0.2404),
        "authors_envtok": (0.1053, 0.2268),
        "authors_direct": (0.1019, 0.2475),
        "mace_omat0": (0.1101, 0.2496),
        "rdm1": (0.0856, 0.2324),
    }
    for model, (without, with_u) in expected.items():
        assert float(neb[model, "without_U"]["mae_common_eV"]) == pytest.approx(without, abs=5e-5)
        assert float(neb[model, "with_U"]["mae_common_eV"]) == pytest.approx(with_u, abs=5e-5)
    # scored the published way, on each model's own hops, the order is another one
    assert float(neb["ours", "without_U"]["mae_own_hops_eV"]) == pytest.approx(0.1383, abs=5e-5)
    assert float(neb["authors_envtok", "without_U"]["mae_own_hops_eV"]) == pytest.approx(0.1244, abs=5e-5)
    # intervals over hosts: wider than the 0.083 to 0.124 that resampling hops gave
    ours = neb["ours", "without_U"]
    assert float(ours["ci_low_eV"]) == pytest.approx(0.0805, abs=1.5e-3)
    assert float(ours["ci_high_eV"]) == pytest.approx(0.1297, abs=2.5e-3)

    pair = {(r["split"], r["first"], r["second"]): r for r in tables("neb_pairs.csv")}
    without = pair["without_U", "ours", "authors_envtok"]
    assert (without["n_hops"], without["n_hosts"]) == ("552", "243")
    assert (without["hops_first_better"], without["hosts_first_better"]) == ("260", "114")
    assert float(without["ci_low"]) < 0.0 < float(without["ci_high"])
    assert float(without["wilcoxon_p_hosts"]) == pytest.approx(0.2188, abs=1e-4)
    with_u = pair["with_U", "ours", "authors_envtok"]
    assert float(with_u["difference"]) == pytest.approx(0.0136, abs=5e-5)
    assert float(with_u["ci_low"]) < 0.0 < float(with_u["ci_high"])
    # hop by hop this p-value was 1e-8
    assert float(with_u["wilcoxon_p_hosts"]) == pytest.approx(2.37e-4, rel=1e-2)
    direct = pair["without_U", "ours", "authors_direct"]
    assert float(direct["wilcoxon_p_hosts"]) == pytest.approx(0.1999, abs=1e-4)  # 0.006 hop by hop
    anion = tables("neb_by_anion.csv")
    oxide = next(r for r in anion if (r["split"], r["anion"], r["model"]) == ("without_U", "oxide", "ours"))
    assert (oxide["n_hops"], oxide["n_hosts"]) == ("404", "178")


def test_wbm_and_kappa_against_the_authors_model(tables):
    wbm = next(r for r in tables("wbm_pairs.csv") if r["second"] == "authors_envtok")
    assert float(wbm["difference"]) == pytest.approx(-0.00258, abs=1e-5)
    assert float(wbm["ci_high"]) < 0.0 and float(wbm["ci_low"]) == pytest.approx(-0.0051, abs=3e-4)
    assert (wbm["matched_both_n"], wbm["matched_both_first_better"]) == ("9166", "4740")
    kappa = {r["structures"]: r for r in tables("kappa_pairs.csv") if r["second"] == "authors_envtok"}
    assert float(kappa["all"]["ci_low"]) < 0.0 < float(kappa["all"]["ci_high"])
    assert kappa["without_censored"]["n"] == "102" and float(kappa["without_censored"]["ci_high"]) < 0.0


def _assert_same(new, old):
    """Two nested results agree: the same keys and texts, and numbers to rounding."""
    if isinstance(old, dict):
        assert new.keys() == old.keys()
        for key in old:
            _assert_same(new[key], old[key])
    elif isinstance(old, list):
        assert len(new) == len(old)
        for a, b in zip(new, old):
            _assert_same(a, b)
    else:
        assert new == (pytest.approx(old, rel=1e-9) if isinstance(old, float) else old)


def test_md_stability_counts_and_tests():
    path = RESULTS / "paired/stability.json"
    if not path.exists():
        pytest.skip("results/paired has not been written")
    s = json.loads(path.read_text())
    # no number of the file depends on a seed, so the code gives it again as it stands
    _assert_same(paired.stability_tables(paired.read_csv(RESULTS / "stability/stability_runs.csv")), s)
    diverged = {m: v["n_diverged"] for m, v in s["models"].items()}
    assert [diverged[m] for m in paired.MODELS] == [0, 6, 9, 14, 15, 33, 23, 31]
    assert s["models"]["ours"]["diverged_ci_high"] == pytest.approx(0.0451, abs=1e-4)
    # one run of the fourth random model is missing from the published files
    rdm4 = s["models"]["rdm4"]
    assert (rdm4["n_missing"], rdm4["n_present"]) == (1, 79)
    assert rdm4["diverged_share"] == pytest.approx(23 / 79)
    assert rdm4["diverged_ci_high"] == pytest.approx(paired.clopper_pearson(23, 79)[1])
    assert rdm4["n_verdict"] == 58 and rdm4["diverged_share_of_verdicts"] == pytest.approx(23 / 58)
    envtok = s["models"]["authors_envtok"]
    assert envtok["diverged_share"] == pytest.approx(6 / 80)
    assert envtok["n_verdict"] == 60 and envtok["diverged_share_of_verdicts"] == pytest.approx(0.1)

    ours, direct = s["pairs"]
    assert ours["fisher_p"] == pytest.approx(0.0284, abs=1e-4) and ours["mcnemar"]["p"] == pytest.approx(
        0.03125
    )
    assert ours["n_runs_in_both"] == 80 and direct["fisher_p"] == pytest.approx(0.589, abs=1e-3)

    draws = s["random_seeds"]
    assert draws["n_per_group"] == [80, 80, 80, 79] and draws["chi2"] == pytest.approx(14.951, abs=1e-3)
    assert draws["p"] == pytest.approx(stats.chi2.sf(draws["chi2"], 3))
    assert draws["permutation_p"] == pytest.approx(0.001726, abs=1e-6)  # exact, so the same for any seed
    matched = draws["same_structures"]
    assert matched["n_items"] == 79 and matched["events"] == [14, 15, 32, 23]
    assert matched["cochran_q"] == pytest.approx(19.0909, abs=1e-3)
    assert matched["p"] == pytest.approx(stats.chi2.sf(matched["cochran_q"], 3))
    assert matched["permutation_p"] == pytest.approx(0.000185, abs=1e-6)
    assert matched["sd_between_groups"] == pytest.approx(8.367, abs=1e-3)
    assert matched["sd_expected"] == pytest.approx(3.317, abs=1e-3)

    assert len(s["hard_structures"]["idx"]) == 13 and s["hard_structures"]["diverged_in_this_work"] == 0
    # all three models of a selected subset lie below all four random draws: 1 ordering in 35;
    # with the two trainings of the EnvTok subset as one unit, 1 in 15
    ranks = s["selected_against_random"]
    assert ranks["models_as_units"]["p_one_sided"] == pytest.approx(1 / 35)
    assert ranks["models_as_units"]["p_two_sided"] == pytest.approx(2 / 35)
    assert ranks["subsets_as_units"]["p_one_sided"] == pytest.approx(1 / 15)
    assert ranks["subsets_as_units"]["p_two_sided"] == pytest.approx(2 / 15)
    # the published summary counts the one missing run as no completion
    published = json.loads((RESULTS / "stability/stability_summary.json").read_text())
    for model, row in s["models"].items():
        if "mean_completion_pct" in published[model]:
            assert row["mean_completion_pct"] == pytest.approx(
                published[model]["mean_completion_pct"], abs=0.02
            )


def test_the_noise_floor_of_the_summary_metrics(tables):
    floor = {r["metric"]: r for r in tables("noise_floor.csv")}
    force = floor["OMat24 held-out force MAE"]
    assert float(force["random_sd"]) == pytest.approx(0.722, abs=1e-3)
    assert float(force["gap_two_trainings"]) == pytest.approx(2.73, abs=5e-3)
    assert float(force["envtok_advantage_over_random"]) == pytest.approx(4.69, abs=5e-3)
    assert float(force["envtok_advantage_over_random_sd"]) == pytest.approx(6.497, abs=1e-3)
    assert float(force["envtok_vs_random_p"]) == pytest.approx(0.0101, abs=1e-4)
    assert float(force["two_trainings_p"]) == pytest.approx(0.0754, abs=1e-4)
    # where the authors' EnvTok model is the worse one, the difference is negative
    worse_than_random = {m for m, r in floor.items() if r["envtok_vs_random_better"] == "random"}
    assert {
        "MatPES non-bulk force MAE per structure, median",
        "MatCalc shear modulus, median signed error",
        "MatCalc force softening, median",
        "NEB barrier MAE on common hops, hosts without U",
    } <= worse_than_random
    for metric in worse_than_random:
        assert float(floor[metric]["envtok_advantage_over_random_sd"]) < 0.0
        assert floor[metric]["gap_two_trainings_over_gain"] == ""
    non_bulk = floor["MatPES non-bulk force MAE per structure, median"]
    assert float(non_bulk["envtok_advantage_over_direct_sd"]) == pytest.approx(-6.33, abs=5e-3)
    assert (non_bulk["envtok_vs_direct_better"], non_bulk["envtok_vs_direct_resolved"]) == ("direct", "True")
    # the diverged share of the fourth random model is over its 79 runs
    assert float(floor["MD physically diverged runs"]["rdm4"]) == pytest.approx(100 * 23 / 79, abs=1e-3)
    # activation energies are not ranked against the spread of four draws: their fit error is larger
    assert not any(m.startswith("Li activation energy") for m in floor)

    summary = [m for m, r in floor.items() if r["summary"] == "True"]
    assert len(summary) == 16 and summary[:14] == list(floor)[:14]
    assert summary[14:] == [
        "NEB barrier MAE on common hops, hosts without U",
        "NEB barrier MAE on common hops, hosts with U",
    ]
    counts = json.loads((RESULTS / "paired/summary.json").read_text())
    assert counts["summary_metrics"] == summary
    assert counts["two_trainings"]["distinguishable"]["metrics"] == [
        "OMat24 held-out energy MAE",
        "MatPES bulk force MAE, pooled mean",
    ]
    random, direct = counts["envtok_against_random"], counts["envtok_against_direct"]
    assert (random["resolved_envtok_better"]["n"], random["resolved_envtok_worse"]["n"]) == (5, 0)
    assert (direct["resolved_envtok_better"]["n"], direct["resolved_envtok_worse"]["n"]) == (5, 1)
    assert direct["resolved_envtok_worse"]["metrics"] == ["MatPES non-bulk force MAE per structure, median"]
    for classes in (random, direct):
        assert sum(c["n"] for c in classes.values()) == 16


def test_the_noise_floor_does_not_read_the_transport_fits(tables, monkeypatch):
    read = paired.read_csv

    def guarded(path):
        assert "diffusion" not in str(path)
        return read(path)

    monkeypatch.setattr(paired, "read_csv", guarded)
    neb = [{**r, "mae_common_eV": float(r["mae_common_eV"])} for r in tables("neb.csv")]
    rows = paired.headline_metrics(RESULTS, neb)
    assert len(rows) == 22
    # the summary metrics: the first fourteen and the barriers on common hops, not on own hops
    assert [r["summary"] for r in rows] == [True] * 14 + [False] * 2 + [True] * 2 + [False] * 4
    assert [r["metric"] for r in rows[14:18]] == [
        "NEB barrier MAE, hosts without U",
        "NEB barrier MAE, hosts with U",
        "NEB barrier MAE on common hops, hosts without U",
        "NEB barrier MAE on common hops, hosts with U",
    ]
    # the diverged share of the fourth random model is over the 79 runs that exist
    diverged = next(r for r in rows if r["metric"] == "MD physically diverged runs")
    assert diverged["rdm4"] == pytest.approx(100 * 23 / 79) and diverged["rdm3"] == pytest.approx(41.25)


def test_the_scoreboard_of_the_result_files():
    path = RESULTS / "paired/scoreboard.md"
    if not path.exists():
        pytest.skip("results/paired has not been written")
    rows = {
        line.split("|")[1].strip(): [c.strip() for c in line.split("|")]
        for line in path.read_text().splitlines()
    }
    force = rows["Held-out OMat24, force MAE (meV/A)"]
    assert force[-4:-1] == ["3.8 (p = 0.075)", "6.5 better (p = 0.010)", "9.0 better (p = 0.008)"]
    assert rows["MatPES non-bulk, median force MAE (meV/A)"][-3:-1] == [
        "0.7 worse (p = 0.602)",
        "6.3 worse (p = 0.021)",
    ]
    assert rows["Force softening, median (%)"][-3] == "3.3 worse (p = 0.058)"
    # resolved by a hair: 3.57 SD against the 3.56 of the 5 % level
    assert rows["MatPES bulk, median force MAE (meV/A)"][-3] == "3.6 better (p = 0.0497)"
