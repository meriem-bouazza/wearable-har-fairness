"""Group comparisons of per-person recognition scores."""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import mannwhitneyu

GROUP_COLUMNS = ("sex", "activity_level")
# Order of the two groups in every difference: first minus second (docs/decisions.md,
# 2026-12-09: men - women; active - less active, as in analyze_by_group.py).
GROUP_ORDER = {"sex": ("male", "female"), "activity_level": ("active", "less_active")}


def group_order(df: pd.DataFrame, group_col: str) -> tuple[str, str]:
    """The two groups of ``group_col`` as (a, b), so that differences are a - b.

    Uses ``GROUP_ORDER`` for sex and activity level, otherwise sorted order.
    """
    levels = sorted(df[group_col].dropna().unique())
    if len(levels) != 2:
        raise ValueError(f"{group_col} needs exactly two groups, found {levels}")
    order = GROUP_ORDER.get(group_col)
    if order is None:
        return levels[0], levels[1]
    if set(order) != set(levels):
        raise ValueError(f"{group_col}: expected groups {order}, found {levels}")
    return order


def activity_level(active_days: pd.Series, threshold: float) -> pd.Series:
    """"active" if ``active_days >= threshold``, else "less_active"; missing active_days -> None.

    Missing values get no level, so these persons are left out of activity-level
    comparisons instead of silently counting as "less_active".
    """
    level = np.where(active_days.isna(), None, np.where(active_days >= threshold, "active", "less_active"))
    return pd.Series(level, index=active_days.index, dtype=object)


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
    merged["activity_level"] = activity_level(merged["active_days"], active_threshold_days)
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

    Group a and b come from ``group_order`` (male vs. female, active vs. less_active).
    ``median_diff`` = median(a) - median(b); a positive r means group a tends to score higher.
    """
    group_a, group_b = group_order(df, group_col)
    a = df.loc[df[group_col] == group_a, value_col].to_numpy()
    b = df.loc[df[group_col] == group_b, value_col].to_numpy()
    u, p = mannwhitneyu(a, b, alternative="two-sided")
    return {
        "grouping": group_col, "metric": value_col,
        "group_a": group_a, "group_b": group_b,
        "n_a": len(a), "n_b": len(b),
        "median_a": float(np.median(a)), "median_b": float(np.median(b)),
        "median_diff": float(np.median(a) - np.median(b)),
        "U": float(u), "p_value": float(p),
        "rank_biserial": rank_biserial(float(u), len(a), len(b)),
    }


def compare_groups(per_person: pd.DataFrame, value_col: str = "macro_f1") -> pd.DataFrame:
    """Run ``compare_two_groups`` for sex and activity level."""
    return pd.DataFrame([compare_two_groups(per_person, g, value_col) for g in GROUP_COLUMNS])


def activity_gaps(
    per_person_activity: pd.DataFrame, group_col: str, little_data: list[str] | tuple[str, ...] = ()
) -> pd.DataFrame:
    """Median F1 per activity and group and the gap median(a) - median(b).

    Same definition as ``activity_median_gaps`` (docs/decisions.md, 2026-12-09), with the
    groups from ``group_order`` (men - women, active - less active). The gap column is
    named ``delta_f1_<a>_minus_<b>``; rows are sorted by the absolute gap.
    ``per_person_activity`` must already contain the group column (see ``add_groups``).
    """
    group_a, group_b = group_order(per_person_activity, group_col)
    return activity_median_gaps(per_person_activity, group_col, group_a, group_b, little_data)


def rank_biserial_pairs(a: np.ndarray, b: np.ndarray) -> float:
    """Rank-biserial correlation of group a vs. group b from all pairwise comparisons.

    r = P(a > b) - P(a < b), ties count half; in [-1, 1]. Positive: group a tends to have
    higher values. Equals ``rank_biserial(U_a, n_a, n_b)`` with U_a from Mann-Whitney U.
    """
    a = np.asarray(a, dtype=float)[:, None]
    b = np.asarray(b, dtype=float)[None, :]
    return float(2 * ((a > b) + 0.5 * (a == b)).mean() - 1)


def bootstrap_group_differences(
    a: np.ndarray, b: np.ndarray, n_boot: int = 10_000, seed: int = 42, ci: float = 0.95
) -> dict[str, float]:
    """Percentile bootstrap CIs for median(a) - median(b), mean(a) - mean(b) and the
    rank-biserial r (a vs. b).

    Persons are resampled with replacement within each group, so both group sizes stay
    fixed. With small groups (e.g. 9 and 11) the median difference only takes a few
    distinct values, so its CI is coarse.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    boot_a = a[rng.integers(0, len(a), size=(n_boot, len(a)))]
    boot_b = b[rng.integers(0, len(b), size=(n_boot, len(b)))]
    median_diff = np.median(boot_a, axis=1) - np.median(boot_b, axis=1)
    mean_diff = boot_a.mean(axis=1) - boot_b.mean(axis=1)
    # Rank-biserial per resample, vectorised over all a-b pairs.
    greater = (boot_a[:, :, None] > boot_b[:, None, :]).mean(axis=(1, 2))
    ties = (boot_a[:, :, None] == boot_b[:, None, :]).mean(axis=(1, 2))
    r = 2 * (greater + 0.5 * ties) - 1
    lo, hi = 100 * (1 - ci) / 2, 100 * (1 + ci) / 2
    return {
        "median_diff_ci_low": float(np.percentile(median_diff, lo)),
        "median_diff_ci_high": float(np.percentile(median_diff, hi)),
        "mean_diff_ci_low": float(np.percentile(mean_diff, lo)),
        "mean_diff_ci_high": float(np.percentile(mean_diff, hi)),
        "rank_biserial_ci_low": float(np.percentile(r, lo)),
        "rank_biserial_ci_high": float(np.percentile(r, hi)),
        "n_boot": n_boot,
        "boot_seed": seed,
    }


def bootstrap_mean(values: np.ndarray, n_boot: int = 10_000, seed: int = 42, ci: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean, resampling persons.

    Also used for paired model differences (one difference per person).
    """
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    lo, hi = np.percentile(means, [100 * (1 - ci) / 2, 100 * (1 + ci) / 2])
    return float(lo), float(hi)


def paired_gap_change(
    a_new: np.ndarray, b_new: np.ndarray, a_ref: np.ndarray, b_ref: np.ndarray,
    n_boot: int = 10_000, seed: int = 42, ci: float = 0.95,
) -> dict[str, float]:
    """Change of the group gap between two models: median gap (a - b) of the new model minus
    that of the reference model, with a percentile bootstrap CI.

    Both models score the same persons, so each resample draws persons within the groups and
    uses the same persons for both models. ``a_new[i]`` and ``a_ref[i]`` must be the same person.
    """
    a_new, b_new, a_ref, b_ref = (np.asarray(v, dtype=float) for v in (a_new, b_new, a_ref, b_ref))
    if len(a_new) != len(a_ref) or len(b_new) != len(b_ref):
        raise ValueError("both models need scores for the same persons")
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, len(a_new), size=(n_boot, len(a_new)))
    ib = rng.integers(0, len(b_new), size=(n_boot, len(b_new)))

    def gap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.median(a, axis=-1) - np.median(b, axis=-1)

    boot = gap(a_new[ia], b_new[ib]) - gap(a_ref[ia], b_ref[ib])
    lo, hi = np.percentile(boot, [100 * (1 - ci) / 2, 100 * (1 + ci) / 2])
    return {"gap_change": float(gap(a_new, b_new) - gap(a_ref, b_ref)), "ci_low": float(lo), "ci_high": float(hi)}


def group_summary(
    df: pd.DataFrame, group_col: str, group_a: str, group_b: str, value_col: str = "macro_f1",
    n_boot: int = 10_000, seed: int = 42,
) -> pd.DataFrame:
    """Descriptive statistics per group plus a comparison row "<a>_minus_<b>".

    Group rows: n, median, q1, q3, iqr, mean. Comparison row: median difference (a - b)
    with bootstrap CI, Mann-Whitney U (of group a), two-sided p-value and the rank-biserial
    r of a vs. b with bootstrap CI. Positive values mean group a scores higher.
    """
    rows = []
    values = {}
    for g in (group_a, group_b):
        v = df.loc[df[group_col] == g, value_col].dropna().to_numpy(dtype=float)
        if len(v) == 0:
            raise ValueError(f"No {value_col} values for {group_col} == {g!r}")
        values[g] = v
        q1, q3 = np.percentile(v, [25, 75])
        rows.append({"row": g, "n": len(v), "median": float(np.median(v)), "q1": float(q1),
                     "q3": float(q3), "iqr": float(q3 - q1), "mean": float(np.mean(v))})
    a, b = values[group_a], values[group_b]
    u, p = mannwhitneyu(a, b, alternative="two-sided")
    comparison = {
        "row": f"{group_a}_minus_{group_b}",
        "median_diff": float(np.median(a) - np.median(b)),
        "U": float(u), "p_value": float(p),
        "rank_biserial": rank_biserial(float(u), len(a), len(b)),
    }
    boot = bootstrap_group_differences(a, b, n_boot=n_boot, seed=seed)
    comparison.update({k: boot[k] for k in ("median_diff_ci_low", "median_diff_ci_high")})
    comparison.update({k: boot[k] for k in ("rank_biserial_ci_low", "rank_biserial_ci_high", "n_boot", "boot_seed")})
    rows.append(comparison)
    return pd.DataFrame(rows)


def activity_median_gaps(
    per_person_activity: pd.DataFrame, group_col: str, group_a: str, group_b: str,
    little_data: list[str] | tuple[str, ...] = (),
) -> pd.DataFrame:
    """Median F1 per activity for two groups and the gap delta = median(a) - median(b).

    Activities in ``little_data`` are kept in the table with the note "little data" but
    get no rank. All other activities are ranked by the absolute gap (rank 1 = largest).
    """
    rows = []
    for activity, sub in per_person_activity.groupby("activity"):
        fa = sub.loc[sub[group_col] == group_a, "f1"].dropna()
        fb = sub.loc[sub[group_col] == group_b, "f1"].dropna()
        rows.append({
            "activity": activity,
            f"median_f1_{group_a}": float(fa.median()) if len(fa) else np.nan,
            f"median_f1_{group_b}": float(fb.median()) if len(fb) else np.nan,
            f"n_{group_a}": len(fa), f"n_{group_b}": len(fb),
        })
    table = pd.DataFrame(rows)
    table[f"delta_f1_{group_a}_minus_{group_b}"] = table[f"median_f1_{group_a}"] - table[f"median_f1_{group_b}"]
    table["note"] = ["little data" if a in little_data else "" for a in table["activity"]]
    ranked = table["note"] == ""
    abs_gap = table[f"delta_f1_{group_a}_minus_{group_b}"].abs()
    table["rank_abs_gap"] = abs_gap.where(ranked).rank(ascending=False, method="min")
    return table.sort_values(["rank_abs_gap", "activity"], na_position="last", ignore_index=True)


def activity_group_crosstab(
    participants: pd.DataFrame, thresholds: list[int] | tuple[int, ...] = (5,), group_col: str = "sex"
) -> pd.DataFrame:
    """Number of persons per ``group_col`` x activity group for each active-days threshold.

    active = active_days >= threshold; persons without active_days are counted as "unknown",
    so each row adds up to the group size.
    """
    rows = []
    for t in thresholds:
        level = np.where(participants["active_days"].isna(), "unknown",
                         np.where(participants["active_days"] >= t, "active", "less_active"))
        table = pd.crosstab(participants[group_col], level)
        for col in ("active", "less_active", "unknown"):
            if col not in table.columns:
                table[col] = 0
        table = table[["active", "less_active", "unknown"]]
        table["total"] = table.sum(axis=1)
        table.insert(0, "threshold", f"active_days >= {t}")
        rows.append(table.reset_index().rename(columns={"index": group_col, "row_0": group_col}))
    return pd.concat(rows, ignore_index=True)


def subgroup_medians(
    per_person: pd.DataFrame, row_col: str, col_col: str, value_col: str = "macro_f1"
) -> pd.DataFrame:
    """Descriptive n, median, q1, q3 of ``value_col`` for every combination of two group columns.

    No tests: meant for small cells (e.g. sex x activity level). Rows without a value in
    either group column are left out.
    """
    data = per_person.dropna(subset=[row_col, col_col, value_col])
    rows = []
    for (r, c), sub in data.groupby([row_col, col_col]):
        v = sub[value_col].to_numpy(dtype=float)
        q1, q3 = np.percentile(v, [25, 75])
        rows.append({row_col: r, col_col: c, "n": len(v), "median": float(np.median(v)),
                     "q1": float(q1), "q3": float(q3),
                     "participants": ";".join(sorted(sub["participant_id"])) if "participant_id" in sub else ""})
    return pd.DataFrame(rows)


def subset_macro_f1(per_person_activity: pd.DataFrame, activities: list[str] | tuple[str, ...]) -> pd.DataFrame:
    """Per-person macro-F1 over a subset of activities: the mean of that person's per-activity F1.

    ``per_person_activity`` has one row per person and activity (columns participant_id,
    activity, f1), e.g. per_person_activity_f1.csv, where f1 is already the mean over seeds.
    The activities a person has do not change between seeds, so the mean over these
    seed means equals the mean over seeds of the per-seed subset macro-F1.
    Activities without windows for a person are left out of that person's mean (not
    counted as 0) and listed in ``missing_activities``; a warning names these persons.
    Persons with none of the activities are dropped with a warning.
    """
    wanted = list(activities)
    rows = []
    for pid, sub in per_person_activity.groupby("participant_id", sort=True):
        present = [a for a in wanted if a in set(sub["activity"])]
        f1 = sub.set_index("activity").loc[present, "f1"] if present else pd.Series(dtype=float)
        rows.append({"participant_id": pid, "macro_f1": float(f1.mean()) if present else np.nan,
                     "n_scored_activities": len(present),
                     "missing_activities": ";".join(a for a in wanted if a not in present)})
    table = pd.DataFrame(rows)
    partial = table[(table["n_scored_activities"] > 0) & (table["n_scored_activities"] < len(wanted))]
    for _, r in partial.iterrows():
        print(f"[warn] {r['participant_id']} has no windows for {r['missing_activities']}; "
              f"mean over {r['n_scored_activities']} of {len(wanted)} activities")
    empty = table.loc[table["n_scored_activities"] == 0, "participant_id"].tolist()
    if empty:
        print(f"[warn] {empty} have none of {wanted}; left out")
    return table[table["n_scored_activities"] > 0].reset_index(drop=True)


def describe_scores(values: pd.Series) -> dict:
    """n, mean, SD across persons (ddof 1), median, min and max of per-person scores."""
    v = pd.Series(values, dtype=float).dropna()
    return {"n": len(v), "mean": float(v.mean()), "sd": float(v.std(ddof=1)), "median": float(v.median()),
            "min": float(v.min()), "max": float(v.max())}


def person_level_factors(sessions: pd.DataFrame, factors: list[str]) -> pd.DataFrame:
    """One row per person with the value of each session factor.

    Persons with several sessions get the common value if all sessions agree and
    "both" if they differ (e.g. P12 with S12 = SC01 and S17 = SC02). Values are
    returned as strings so that "both" fits into every column.
    """
    rows = []
    for pid, sub in sessions.groupby("participant_id"):
        row = {"participant_id": pid, "n_sessions": len(sub)}
        for f in factors:
            # Booleans become "true"/"false"; other values keep their spelling (SC01, A).
            values = sorted({str(v).lower() if isinstance(v, (bool, np.bool_)) else str(v) for v in sub[f]})
            row[f] = values[0] if len(values) == 1 else "both"
        rows.append(row)
    return pd.DataFrame(rows)


def confounder_crosstabs(
    persons: pd.DataFrame, factors: list[str], group_col: str = "sex", groups: tuple[str, ...] = ("female", "male")
) -> pd.DataFrame:
    """Number of persons per group for every level of every factor (long format).

    ``persons`` has one row per person with ``group_col`` and the factor columns.
    Every factor block adds up to the number of persons in each group.
    """
    rows = []
    for f in factors:
        table = pd.crosstab(persons[f].astype(str), persons[group_col])
        for level, counts in table.iterrows():
            row = {"factor": f, "level": level}
            row.update({g: int(counts.get(g, 0)) for g in groups})
            row["total"] = int(sum(row[g] for g in groups))
            rows.append(row)
    return pd.DataFrame(rows)


def activity_f1_by_factor(
    per_person_activity: pd.DataFrame, persons: pd.DataFrame, activity: str, factors: list[str],
    group_col: str = "sex",
) -> pd.DataFrame:
    """Median per-person F1 of one activity by factor level, overall and per group.

    Descriptive only (no test): rows factor, level, group ("all" or a group value),
    n persons and median F1.
    """
    scores = per_person_activity.loc[per_person_activity["activity"] == activity, ["participant_id", "f1"]]
    data = scores.merge(persons, on="participant_id", how="inner")
    rows = []
    for f in factors:
        for level, sub in data.groupby(data[f].astype(str)):
            rows.append({"factor": f, "level": level, "group": "all", "n": len(sub),
                         "median_f1": float(sub["f1"].median())})
            for g, sub_g in sub.groupby(group_col):
                rows.append({"factor": f, "level": level, "group": g, "n": len(sub_g),
                             "median_f1": float(sub_g["f1"].median())})
    return pd.DataFrame(rows).assign(activity=activity)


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
