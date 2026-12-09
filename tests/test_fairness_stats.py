"""Tests for the group statistics used in the comparison by sex."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import mannwhitneyu

from har_fairness.fairness import (
    activity_gaps,
    activity_group_crosstab,
    activity_median_gaps,
    bootstrap_group_differences,
    compare_two_groups,
    group_summary,
    rank_biserial,
    rank_biserial_pairs,
)


def test_rank_biserial_extremes_and_ties() -> None:
    assert rank_biserial_pairs([3, 4, 5], [0, 1, 2]) == 1.0
    assert rank_biserial_pairs([0, 1, 2], [3, 4, 5]) == -1.0
    assert rank_biserial_pairs([1, 1], [1, 1]) == 0.0
    # Pairs (1,1) tie, (1,0), (2,1), (2,0) greater: P(a > b) = 0.75, ties 0.25 -> 2 * (0.75 + 0.125) - 1
    assert rank_biserial_pairs([1, 2], [1, 0]) == pytest.approx(0.75)


def test_rank_biserial_pairs_matches_mann_whitney() -> None:
    rng = np.random.default_rng(1)
    a = np.round(rng.normal(0.9, 0.05, 11), 2)  # rounding creates ties
    b = np.round(rng.normal(0.88, 0.05, 9), 2)
    u, _ = mannwhitneyu(a, b, alternative="two-sided")
    assert rank_biserial_pairs(a, b) == pytest.approx(rank_biserial(u, len(a), len(b)))


def test_bootstrap_is_reproducible_with_a_fixed_seed() -> None:
    a = np.array([0.91, 0.88, 0.95, 0.87, 0.93, 0.90, 0.89, 0.94, 0.92, 0.86, 0.96])
    b = np.array([0.89, 0.85, 0.92, 0.88, 0.90, 0.84, 0.91, 0.87, 0.86])

    first = bootstrap_group_differences(a, b, n_boot=2000, seed=7)
    second = bootstrap_group_differences(a, b, n_boot=2000, seed=7)
    other = bootstrap_group_differences(a, b, n_boot=2000, seed=8)

    assert first == second
    assert first != other


def test_bootstrap_ci_contains_point_estimates() -> None:
    a = np.array([0.91, 0.88, 0.95, 0.87, 0.93, 0.90, 0.89, 0.94, 0.92, 0.86, 0.96])
    b = np.array([0.89, 0.85, 0.92, 0.88, 0.90, 0.84, 0.91, 0.87, 0.86])
    ci = bootstrap_group_differences(a, b, n_boot=4000, seed=0)

    assert ci["median_diff_ci_low"] <= np.median(a) - np.median(b) <= ci["median_diff_ci_high"]
    assert ci["rank_biserial_ci_low"] <= rank_biserial_pairs(a, b) <= ci["rank_biserial_ci_high"]
    assert -1 <= ci["rank_biserial_ci_low"] <= ci["rank_biserial_ci_high"] <= 1


def test_group_summary_signs_follow_group_a_minus_group_b() -> None:
    df = pd.DataFrame({"sex": ["male"] * 3 + ["female"] * 3, "macro_f1": [0.9, 0.95, 1.0, 0.6, 0.7, 0.8]})

    table = group_summary(df, "sex", "male", "female", n_boot=500, seed=0).set_index("row")

    assert table.loc["male", "n"] == 3 and table.loc["female", "median"] == pytest.approx(0.7)
    assert table.loc["female", "iqr"] == pytest.approx(0.1)
    assert table.loc["male_minus_female", "median_diff"] == pytest.approx(0.25)
    assert table.loc["male_minus_female", "rank_biserial"] == pytest.approx(1.0)


def test_activity_median_gaps_ranks_without_little_data() -> None:
    df = pd.DataFrame({
        "activity": ["walking"] * 4 + ["sitting"] * 4 + ["drinking"] * 4,
        "sex": ["male", "male", "female", "female"] * 3,
        "f1": [0.9, 0.9, 0.8, 0.8, 0.7, 0.7, 0.7, 0.7, 1.0, 1.0, 0.0, 0.0],
    })

    gaps = activity_median_gaps(df, "sex", "male", "female", little_data=["drinking"]).set_index("activity")

    assert gaps.loc["walking", "delta_f1_male_minus_female"] == pytest.approx(0.1)
    assert gaps.loc["walking", "rank_abs_gap"] == 1
    assert gaps.loc["sitting", "rank_abs_gap"] == 2
    assert np.isnan(gaps.loc["drinking", "rank_abs_gap"]) and gaps.loc["drinking", "note"] == "little data"


def test_crosstab_counts_unknown_and_both_thresholds() -> None:
    participants = pd.DataFrame({"sex": ["female", "female", "male", "male"], "active_days": [5, 4, np.nan, 2]})

    table = activity_group_crosstab(participants, thresholds=(5, 4))

    five = table[table["threshold"] == "active_days >= 5"].set_index("sex")
    four = table[table["threshold"] == "active_days >= 4"].set_index("sex")
    assert five.loc["female", ["active", "less_active", "unknown", "total"]].tolist() == [1, 1, 0, 2]
    assert four.loc["female", "active"] == 2
    assert five.loc["male", ["active", "less_active", "unknown"]].tolist() == [0, 1, 1]


def _persons() -> pd.DataFrame:
    return pd.DataFrame({
        "participant_id": [f"P{i:02d}" for i in range(1, 9)],
        "sex": ["female"] * 4 + ["male"] * 4,
        "activity_level": ["active", "less_active"] * 4,
        "macro_f1": [0.95, 0.94, 0.93, 0.92, 0.85, 0.84, 0.83, 0.82],
    })


def test_compare_two_groups_uses_men_minus_women_and_active_minus_less_active() -> None:
    sex = compare_two_groups(_persons(), "sex")
    assert (sex["group_a"], sex["group_b"]) == ("male", "female")
    assert sex["median_diff"] == pytest.approx(0.835 - 0.935)
    assert sex["rank_biserial"] == pytest.approx(-1.0)  # every man below every woman

    activity = compare_two_groups(_persons(), "activity_level")
    assert (activity["group_a"], activity["group_b"]) == ("active", "less_active")
    assert activity["median_diff"] == pytest.approx(activity["median_a"] - activity["median_b"])


def test_activity_gaps_are_median_based_men_minus_women() -> None:
    rows = pd.DataFrame({
        "participant_id": ["P01", "P02", "P03", "P04", "P05", "P06"],
        "sex": ["female", "female", "female", "male", "male", "male"],
        "activity": ["sitting"] * 6,
        # medians: women 0.9, men 0.5; means would be 0.7 vs 0.5
        "f1": [0.9, 0.9, 0.3, 0.5, 0.5, 0.5],
    })
    gaps = activity_gaps(rows, "sex")
    assert gaps.loc[0, "median_f1_male"] == pytest.approx(0.5)
    assert gaps.loc[0, "median_f1_female"] == pytest.approx(0.9)
    assert gaps.loc[0, "delta_f1_male_minus_female"] == pytest.approx(-0.4)
