"""Group comparisons of per-person recognition scores."""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import mannwhitneyu

GROUP_COLUMNS = ("sex", "activity_level")


def add_groups(scores: pd.DataFrame, participants: pd.DataFrame, active_threshold_days: int) -> pd.DataFrame:
    """Join participant metadata and add ``activity_level`` (active / less_active).

    A person is "active" if ``active_days >= active_threshold_days``. Participants
    without metadata are dropped with a message.
    """
    merged = scores.merge(participants, on="participant_id", how="left", validate="many_to_one")
    missing = sorted(merged.loc[merged["sex"].isna(), "participant_id"].unique())
    if missing:
        print(f"[warn] no metadata for {missing}; they are left out of group comparisons")
        merged = merged.dropna(subset=["sex"])
    # Missing active_days -> no activity level (NaN), so these people are left out of the
    # activity-level comparison instead of silently counting as "less_active".
    merged["activity_level"] = np.where(
        merged["active_days"].isna(), None,
        np.where(merged["active_days"] >= active_threshold_days, "active", "less_active"),
    )
    n_unknown = int(merged["active_days"].isna().sum())
    if n_unknown:
        people = sorted(merged.loc[merged["active_days"].isna(), "participant_id"].unique())
        print(f"[warn] no active_days for {people}; left out of activity-level comparisons and OLS")
    return merged


def rank_biserial(u_statistic: float, n_a: int, n_b: int) -> float:
    """Rank-biserial correlation from the Mann-Whitney U of group a.

    r = 2U / (n_a * n_b) - 1, in [-1, 1]. Positive: group a tends to have higher values.
    """
    return 2 * u_statistic / (n_a * n_b) - 1


def compare_two_groups(df: pd.DataFrame, group_col: str, value_col: str = "macro_f1") -> dict:
    """Two-sided Mann-Whitney U test and rank-biserial effect size between two groups.

    The groups are taken in sorted order (e.g. female vs. male, active vs. less_active).
    """
    levels = sorted(df[group_col].dropna().unique())
    if len(levels) != 2:
        raise ValueError(f"{group_col} needs exactly two groups, found {levels}")
    a = df.loc[df[group_col] == levels[0], value_col].to_numpy()
    b = df.loc[df[group_col] == levels[1], value_col].to_numpy()
    u, p = mannwhitneyu(a, b, alternative="two-sided")
    return {
        "grouping": group_col, "metric": value_col,
        "group_a": levels[0], "group_b": levels[1],
        "n_a": len(a), "n_b": len(b),
        "median_a": float(np.median(a)), "median_b": float(np.median(b)),
        "U": float(u), "p_value": float(p),
        "rank_biserial": rank_biserial(float(u), len(a), len(b)),
    }


def compare_groups(per_person: pd.DataFrame, value_col: str = "macro_f1") -> pd.DataFrame:
    """Run ``compare_two_groups`` for sex and activity level."""
    return pd.DataFrame([compare_two_groups(per_person, g, value_col) for g in GROUP_COLUMNS])


def activity_gaps(per_person_activity: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Mean F1 per activity and group, plus the gap between the two groups.

    ``per_person_activity`` must already contain the group column (see ``add_groups``).
    The gap is group_a minus group_b in sorted order; rows are sorted by absolute gap.
    """
    table = per_person_activity.pivot_table(index="activity", columns=group_col, values="f1", aggfunc="mean")
    counts = per_person_activity.pivot_table(index="activity", columns=group_col, values="f1", aggfunc="count")
    levels = sorted(table.columns)
    table.columns = [f"mean_f1_{c}" for c in table.columns]
    for c in levels:
        table[f"n_{c}"] = counts[c]
    if len(levels) == 2:
        table["gap"] = table[f"mean_f1_{levels[0]}"] - table[f"mean_f1_{levels[1]}"]
        table = table.reindex(table["gap"].abs().sort_values(ascending=False).index)
    return table.reset_index()


def fit_ols(per_person: pd.DataFrame, formula: str = "macro_f1 ~ C(sex) + active_days + height_cm"):
    """Fit an OLS model of per-person macro-F1 on sex, active days and height.

    If the sex coefficient shrinks once height is in the model, height is a likely
    confounder. Returns the fitted statsmodels result.
    """
    return smf.ols(formula, data=per_person).fit()


def ols_table(result) -> pd.DataFrame:
    """Coefficient table (estimate, SE, t, p, 95% CI) of a fitted OLS result."""
    ci = result.conf_int()
    return pd.DataFrame({
        "term": result.params.index,
        "estimate": result.params.values,
        "std_error": result.bse.values,
        "t": result.tvalues.values,
        "p_value": result.pvalues.values,
        "ci_low": ci[0].values,
        "ci_high": ci[1].values,
    })
