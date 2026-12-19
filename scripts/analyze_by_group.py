"""Compare recognition accuracy between two groups from existing LOSO results (no training).

Groupings:
    --group sex                     women vs. men; differences are men - women
    --group activity --threshold T  active (active_days >= T) vs. less_active; differences are
                                    active - less_active (main analysis T = 5, counter-check T = 4)

Outcomes:
    --outcome main (default)        per-person macro-F1 over 8 activities (per_person_f1.csv)
    --outcome hard                  second outcome: per-person macro-F1 over sitting, stairs_up,
                                    stairs_down, walking, i.e. the mean of these per-activity F1 from
                                    per_person_activity_f1.csv (same 9-class model, mean over seeds).
                                    Outputs get the prefix "hard_" (e.g. hard_sex_summary.csv) plus
                                    hard_per_person_f1.csv and hard_outcome_summary.csv (hard vs. main).
                                    Only summary, boxplot, equivalence/power and sensitivity are written;
                                    per-activity gaps, crosstabs and confounders are the same as for main.

Reads per_person_f1.csv and per_person_activity_f1.csv written by run_pipeline.py, joins them
with data/metadata/participants.csv and writes into the same results folder, with the prefix
"sex" or "activity<T>" (e.g. activity5):
    <prefix>_summary.csv          n, median, IQR, mean per group; median difference and rank-biserial
                                  (first - second / first vs. second) with bootstrap 95 % CIs; Mann-Whitney U
    <prefix>_boxplot.png          per-person macro-F1 per group (300 dpi)
    <prefix>_activity_gap.csv     median F1 per activity and group, delta = first - second
    <prefix>_activity_gap.png     the same as bar chart (300 dpi)
    <prefix>_equivalence_power.csv  equivalence check (+-0.03, 90 % bootstrap CI), minimal detectable
                                  effect of Mann-Whitney U at the observed n, persons per group needed
                                  to show equivalence (simulations, see har_fairness.power)
    <prefix>_power_curve.csv, <prefix>_equivalence_n_grid.csv  the full simulation grids
With data/metadata/sessions.csv:
    <prefix>_confounders.csv      persons per group x scenario, sensor set, slipped thigh sensor, handedness
                                  (for activity level also x sex)
    <prefix>_sensitivity.csv      group comparison and sitting gap without persons with a slipped thigh sensor
Only for sex:
    sex_activity_crosstab.csv     persons per sex x activity group (active_days >= 5 and >= 4)
    sitting_by_session_factors.csv  median sitting F1 by scenario and sensor set (overall and per sex; needs sessions.csv)
Only for activity level:
    activity<T>_sex_crosstab.csv  persons per sex x activity level at this threshold
    activity<T>_subgroups.csv     median macro-F1 of the four sex x activity-level subgroups with n
                                  (descriptive only, no tests)

The confounder parts need data/metadata/sessions.csv (local file, format:
data/metadata/sessions_example.csv); without it they are skipped. Only sessions with windows in
the run (loso_sessions.csv in the results folder) count for scenario, sensor set and thigh_slipped.

Usage:
    uv run python scripts/analyze_by_group.py --group sex
    uv run python scripts/analyze_by_group.py --group activity --threshold 5
    uv run python scripts/analyze_by_group.py --group activity --threshold 4 --skip-power
    uv run python scripts/analyze_by_group.py --group sex --results-dir results/<run>
    uv run python scripts/analyze_by_group.py --group sex --outcome hard
"""

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # only write image files, never open windows

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from har_fairness import fairness, plots, power  # noqa: E402
from har_fairness.config import load_config  # noqa: E402
from har_fairness.load_data import load_participants, load_sessions, normalize_participant_id  # noqa: E402

BOOTSTRAP_REPS = 10_000
BOOTSTRAP_SEED = 42
CROSSTAB_THRESHOLDS = (5, 4)      # main split and counter-check
METADATA_COLUMNS = ["sex", "age", "height_cm", "handedness", "active_days", "activity_level"]
SEXES = ("female", "male")

# Equivalence and power (decisions.md, 2026-12-07)
EQUIVALENCE_MARGIN = 0.03         # macro-F1, first - second group
EQUIVALENCE_CI = 0.90             # 90 % CI = two one-sided tests at alpha 0.05 (TOST logic)
ALPHA = 0.05
POWER_TARGET = 0.8
SIM_SEED = 42
MW_DELTAS = np.round(np.arange(0, 0.2001, 0.0025), 4)  # true shifts for the Mann-Whitney power curve
MW_SIMS = 4000
EQ_N_GRID = tuple(range(10, 301, 10))  # persons per group, coarse grid (refined in steps of 2)
EQ_FINE_STEP = 2
EQ_SIMS = 500
EQ_BOOT = 1000

# Second outcome (decisions.md, 2026-12-09): per-person macro-F1 over the harder activities
HARD_ACTIVITIES = ("sitting", "stairs_up", "stairs_down", "walking")

# Confounders (decisions.md, 2026-12-07)
SESSION_FACTORS = ["scenario", "sensor_set", "thigh_slipped"]
KEEP_DESPITE_SLIP = {"P06"}       # slipped thigh, but windows after the slip are already cut


@dataclass(frozen=True)
class Grouping:
    """One two-group comparison: column, the groups and how they are named in outputs."""

    prefix: str                   # file prefix, e.g. "sex" or "activity5"
    column: str                   # group column in the joined tables
    groups: tuple[str, str]       # order in tables and plots (second minus first in the plot)
    first: str                    # differences are first - second
    second: str
    first_label: str              # plural nouns for notes, e.g. "men"
    second_label: str
    noun: str                     # e.g. "sex" or "activity level"
    title: str                    # e.g. "sex" or "activity level (active_days ≥ 5)"
    delta_text: str               # e.g. "men − women"
    threshold: int | None = None


def make_grouping(group: str, threshold: int | None) -> Grouping:
    if group == "sex":
        return Grouping(prefix="sex", column="sex", groups=("female", "male"), first="male", second="female",
                        first_label="men", second_label="women", noun="sex", title="sex",
                        delta_text="men − women")
    if threshold is None:
        raise SystemExit("--group activity needs --threshold (e.g. 5, counter-check 4)")
    return Grouping(prefix=f"activity{threshold}", column="activity_level", groups=("less_active", "active"),
                    first="active", second="less_active", first_label="active", second_label="less active",
                    noun="activity level", title=f"activity level (active_days ≥ {threshold})",
                    delta_text="active − less active", threshold=threshold)


def read_results(results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the per-person and per-person-activity scores, without old metadata columns."""
    paths = [results_dir / "per_person_f1.csv", results_dir / "per_person_activity_f1.csv"]
    for path in paths:
        if not path.is_file():
            raise SystemExit(f"{path} not found. Run the baseline first: uv run python scripts/run_pipeline.py")
    frames = []
    for path in paths:
        df = pd.read_csv(path, dtype={"participant_id": str})
        df["participant_id"] = df["participant_id"].map(normalize_participant_id)
        frames.append(df.drop(columns=[c for c in METADATA_COLUMNS if c in df.columns]))
    return frames[0], frames[1]


def join_groups(scores: pd.DataFrame, participants: pd.DataFrame, g: Grouping) -> pd.DataFrame:
    """Add sex (and for activity level: active_days, activity_level); keep only persons in both groups.

    Warns about persons without the needed metadata.
    """
    columns = ["participant_id", "sex"] + (["active_days"] if g.threshold is not None else [])
    merged = scores.merge(participants[columns], on="participant_id", how="left", validate="many_to_one")
    no_sex = sorted(merged.loc[merged["sex"].isna(), "participant_id"].unique())
    if no_sex:
        print(f"[warn] no sex in participants.csv for {no_sex}; left out of the comparison")
    unknown = sorted(set(merged["sex"].dropna()) - set(SEXES))
    if unknown:
        print(f"[warn] sex values other than {SEXES} are left out: {unknown}")
    merged = merged[merged["sex"].isin(SEXES)]
    if g.threshold is not None:
        merged = merged.assign(activity_level=fairness.activity_level(merged["active_days"], g.threshold))
        no_days = sorted(merged.loc[merged["activity_level"].isna(), "participant_id"].unique())
        if no_days:
            print(f"[warn] no active_days in participants.csv for {no_days}; left out of the comparison")
    return merged[merged[g.column].isin(g.groups)]


def pooled_note(results_dir: Path, little_data: list[str], g: Grouping) -> str | None:
    """One-line note with the pooled F1 of little-data activities, if overall_class_f1.csv exists."""
    path = results_dir / "overall_class_f1.csv"
    if not little_data or not path.is_file():
        return None
    pooled = pd.read_csv(path)
    parts = [f"{r['activity']}: pooled F1 = {r['f1']:.2f} over all persons ({r['support']} windows)"
             for _, r in pooled[pooled["activity"].isin(little_data)].iterrows()]
    return "; ".join(parts) + f"; little data, not split by {g.noun}" if parts else None


def equivalence_and_power(per_person: pd.DataFrame, results_dir: Path, g: Grouping) -> pd.DataFrame:
    """Equivalence check, minimal detectable effect and n needed for equivalence; writes CSVs."""
    a = per_person.loc[per_person[g.column] == g.first, "macro_f1"].to_numpy()
    b = per_person.loc[per_person[g.column] == g.second, "macro_f1"].to_numpy()
    residuals = power.centered_residuals(a, b)
    pooled_sd = float(np.std(residuals, ddof=1))
    rows = []

    eq = power.equivalence_check(a, b, EQUIVALENCE_MARGIN, n_boot=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED,
                                 ci=EQUIVALENCE_CI)
    for _, r in eq.iterrows():
        rows.append({"section": "equivalence", "quantity": r["statistic"], "value": r.get("estimate"),
                     "ci_low": r.get("ci_low"), "ci_high": r.get("ci_high"), "result": r["result"],
                     "details": f"margin +-{EQUIVALENCE_MARGIN}, {EQUIVALENCE_CI:.0%} bootstrap CI strictly inside, "
                                f"{BOOTSTRAP_REPS} resamples within groups, seed {BOOTSTRAP_SEED}; "
                                f"n = {len(a)} {g.first_label}, {len(b)} {g.second_label}"})

    curve = power.simulate_mw_power(residuals, len(a), len(b), MW_DELTAS, n_sim=MW_SIMS, seed=SIM_SEED, alpha=ALPHA)
    curve.to_csv(results_dir / f"{g.prefix}_power_curve.csv", index=False)
    mde = power.minimal_detectable_effect(curve, POWER_TARGET)
    sim_note = (f"two-sided Mann-Whitney U, alpha {ALPHA}, power {POWER_TARGET}, n = {len(a)} vs {len(b)}, "
                f"{MW_SIMS} simulations per shift, seed {SIM_SEED}; residuals around each group median, "
                f"pooled SD {pooled_sd:.3f}")
    power_at_0 = float(curve.loc[curve["delta"] == 0, "power"].iloc[0])
    if mde is None:
        rows.append({"section": "minimal_detectable_effect", "quantity": "delta_f1", "result": "not reached",
                     "details": sim_note})
    else:
        rows.append({"section": "minimal_detectable_effect", "quantity": "delta_f1", "value": mde["delta"],
                     "result": f"power {mde['power']:.3f} (MC SE {mde['mc_se']:.3f})", "details": sim_note})
        rows.append({"section": "minimal_detectable_effect", "quantity": "rank_biserial", "value": mde["expected_rank_biserial"],
                     "result": "expected r at that shift", "details": sim_note})
    rows.append({"section": "minimal_detectable_effect", "quantity": "type_I_error_at_delta_0", "value": power_at_0,
                 "result": "check: should be close to alpha", "details": sim_note})

    grid, needed = power.required_n_for_equivalence(
        residuals, EQUIVALENCE_MARGIN, target=POWER_TARGET, coarse=EQ_N_GRID, fine_step=EQ_FINE_STEP,
        n_sim=EQ_SIMS, n_boot=EQ_BOOT, seed=SIM_SEED)
    grid.to_csv(results_dir / f"{g.prefix}_equivalence_n_grid.csv", index=False)
    for stat in ("both", "median", "mean"):
        n_needed = needed[stat]
        hit = grid[grid["n_per_group"] == n_needed]
        rows.append({
            "section": "required_n_per_group", "quantity": f"equivalence_{stat}",
            "value": n_needed, "result": "not reached in grid" if n_needed is None else
            f"power {hit[f'power_{stat}'].iloc[0]:.3f} (MC SE {hit[f'mc_se_{stat}'].iloc[0]:.3f})",
            "details": f"true difference 0, margin +-{EQUIVALENCE_MARGIN}, {EQUIVALENCE_CI:.0%} bootstrap CI "
                       f"({EQ_BOOT} resamples), {EQ_SIMS} simulations per n, grid {EQ_N_GRID[0]}-{EQ_N_GRID[-1]} "
                       f"refined in steps of {EQ_FINE_STEP}, seed {SIM_SEED}; residuals around each group median, "
                       f"pooled SD {pooled_sd:.3f}"})
    table = pd.DataFrame(rows)
    table.to_csv(results_dir / f"{g.prefix}_equivalence_power.csv", index=False)
    return table


def sessions_with_windows(sessions: pd.DataFrame, results_dir: Path) -> pd.DataFrame:
    """Rows of sessions.csv that contributed windows to the LOSO run (loso_sessions.csv in results_dir).

    A recorded session without windows (e.g. S28 of P03, failed synchronisation) must not turn a
    person into "both". Result folders without loso_sessions.csv keep all sessions, with a note.
    """
    path = results_dir / "loso_sessions.csv"
    if not path.is_file():
        print(f"[note] {path} not found: all sessions of sessions.csv are used for the session factors")
        return sessions
    run = pd.read_csv(path)
    return sessions[sessions["session_id"].isin(run.loc[run["n_windows"] > 0, "session_id"])].reset_index(drop=True)


def person_factors(sessions: pd.DataFrame, participants: pd.DataFrame, g: Grouping) -> pd.DataFrame:
    """One row per person: sex, handedness, the session factors (\"both\" if sessions differ)
    and, for activity level, the person's activity level at the threshold."""
    factors = fairness.person_level_factors(sessions, SESSION_FACTORS)
    persons = factors.merge(participants[["participant_id", "sex", "handedness", "active_days"]],
                            on="participant_id", how="inner")
    if g.threshold is not None:
        persons["activity_level"] = fairness.activity_level(persons["active_days"], g.threshold)
    return persons.drop(columns="active_days")


def sensitivity(per_person: pd.DataFrame, per_activity: pd.DataFrame, persons: pd.DataFrame, g: Grouping) -> pd.DataFrame:
    """Group comparison and sitting gap for all persons and without persons with a slipped thigh sensor."""
    first, second = g.first, g.second
    slipped = set(persons.loc[persons["thigh_slipped"] != "false", "participant_id"]) - KEEP_DESPITE_SLIP
    subsets = {"all_persons": set(), "without_thigh_slipped": slipped}
    rows = []
    for name, excluded in subsets.items():
        pp = per_person[~per_person["participant_id"].isin(excluded)]
        pa = per_activity[~per_activity["participant_id"].isin(excluded)]
        s = fairness.group_summary(pp, g.column, first, second, n_boot=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED).set_index("row")
        comp = s.loc[f"{first}_minus_{second}"]
        gaps = fairness.activity_median_gaps(pa, g.column, first, second).set_index("activity")
        rows.append({
            "subset": name, "excluded_persons": ";".join(sorted(excluded)),
            f"n_{second}": int(s.loc[second, "n"]), f"n_{first}": int(s.loc[first, "n"]),
            f"median_{second}": s.loc[second, "median"], f"median_{first}": s.loc[first, "median"],
            f"median_diff_{first}_minus_{second}": comp["median_diff"],
            "median_diff_ci_low": comp["median_diff_ci_low"], "median_diff_ci_high": comp["median_diff_ci_high"],
            "U": comp["U"], "p_value": comp["p_value"],
            "rank_biserial": comp["rank_biserial"],
            "rank_biserial_ci_low": comp["rank_biserial_ci_low"], "rank_biserial_ci_high": comp["rank_biserial_ci_high"],
            f"sitting_median_{second}": gaps.loc["sitting", f"median_f1_{second}"],
            f"sitting_median_{first}": gaps.loc["sitting", f"median_f1_{first}"],
            f"sitting_delta_{first}_minus_{second}": gaps.loc["sitting", f"delta_f1_{first}_minus_{second}"],
            "note": "" if not excluded else
            "scores of the remaining persons come from LOSO models trained with all persons (no retraining); "
            "this only tests whether the excluded persons drive the comparison, not whether their training "
            "data distort the model. P06 kept (windows after the slip cut)",
        })
    return pd.DataFrame(rows)


def hard_outcome(per_person: pd.DataFrame, per_activity: pd.DataFrame, results_dir: Path) -> pd.DataFrame:
    """Second outcome: per-person macro-F1 over HARD_ACTIVITIES; writes hard_per_person_f1.csv and
    hard_outcome_summary.csv (hard vs. main outcome). Returns per_person with macro_f1 replaced."""
    hard = fairness.subset_macro_f1(per_activity, HARD_ACTIVITIES)
    table = hard.rename(columns={"macro_f1": "macro_f1_hard", "n_scored_activities": "n_hard_activities",
                                 "missing_activities": "missing_hard_activities"})
    table = table.merge(per_person[["participant_id", "macro_f1"]].rename(columns={"macro_f1": "macro_f1_main"}),
                        on="participant_id", how="left", validate="one_to_one")
    table.to_csv(results_dir / "hard_per_person_f1.csv", index=False)
    stats = pd.DataFrame([
        {"outcome": f"hard ({', '.join(HARD_ACTIVITIES)})", **fairness.describe_scores(table["macro_f1_hard"])},
        {"outcome": "main (macro-F1 per person, per_person_f1.csv)", **fairness.describe_scores(table["macro_f1_main"])},
    ])
    stats["note"] = "per person: mean over seeds; SD across persons"
    stats.to_csv(results_dir / "hard_outcome_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print("\nSecond outcome vs. main outcome (per-person scores):")
        print(stats.drop(columns="note").to_string(index=False))
    out = per_person.drop(columns=["macro_f1", "macro_f1_sd_seeds", "n_scored_activities", "missing_activities"],
                          errors="ignore")
    return out.merge(hard, on="participant_id", how="inner", validate="one_to_one")


def run(group: str, threshold: int | None = None, config: Path | None = None, results_dir: Path | None = None,
        participants_path: Path | None = None, sessions_path: Path | None = None, skip_power: bool = False,
        outcome: str = "main") -> None:
    g = make_grouping(group, threshold)
    hard = outcome == "hard"
    if hard:
        g = replace(g, prefix=f"hard_{g.prefix}")
    elif outcome != "main":
        raise SystemExit(f"unknown outcome {outcome!r} (main or hard)")
    cfg = load_config(config)
    results_dir = results_dir or Path(cfg["results_dir"]) / "real"
    participants = load_participants(participants_path or cfg["metadata_path"])
    little_data = list(cfg.get("macro_f1_excluded_activities") or [])

    per_person, per_activity = read_results(results_dir)
    print(f"{len(per_person)} persons in {results_dir / 'per_person_f1.csv'}")
    if hard:
        per_person = hard_outcome(per_person, per_activity, results_dir)
    not_in_results = sorted(set(participants["participant_id"]) - set(per_person["participant_id"]))
    if not_in_results:
        print(f"[note] in participants.csv but not in the results: {not_in_results}")
    per_person = join_groups(per_person, participants, g)
    per_activity = join_groups(per_activity, participants, g)

    # 1. Per-person macro-F1: descriptives, Mann-Whitney U, rank-biserial, bootstrap CIs
    summary = fairness.group_summary(per_person, g.column, g.first, g.second, n_boot=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED)
    summary = summary.set_index("row").loc[[*g.groups, f"{g.first}_minus_{g.second}"]].reset_index()
    summary.to_csv(results_dir / f"{g.prefix}_summary.csv", index=False)

    n = {grp: int((per_person[g.column] == grp).sum()) for grp in g.groups}
    n_activities = (per_person["n_scored_activities"].max() if "n_scored_activities" in per_person
                    else per_activity["activity"].nunique())
    threshold_note = "" if g.threshold is None else f" Active = active_days ≥ {g.threshold}."
    if hard:
        plots.plot_poster_group_boxplot(
            per_person, results_dir / f"{g.prefix}_boxplot.png", group_col=g.column, groups=g.groups,
            ylabel="Macro-F1 per person, hard activities",
            title=f"Hard activities by {g.noun}",
            note=f"Each point is one person (mean over seeds). Macro-F1 over {', '.join(HARD_ACTIVITIES)} "
                 f"(second outcome; same 9-class model).{threshold_note}",
        )
    else:
        plots.plot_poster_group_boxplot(
            per_person, results_dir / f"{g.prefix}_boxplot.png", group_col=g.column, groups=g.groups,
            ylabel="Macro-F1 per person (LOSO)",
            title=f"Recognition accuracy by {g.noun}",
            note=f"Each point is one person (mean over seeds). Macro-F1 over {n_activities} activities"
                 f"{', without ' + ', '.join(little_data) if little_data else ''}.{threshold_note}",
        )

    # 2. F1 per activity: median per group and delta = first - second (main outcome only:
    #    the per-activity F1 are the same for both outcomes)
    gaps = crosstab = subgroups = None
    if not hard:
        gaps = fairness.activity_median_gaps(per_activity, g.column, g.first, g.second, little_data=little_data)
        missing_little = [a for a in little_data if a not in set(gaps["activity"])]
        if missing_little:  # not scored per person, so not in the per-activity results
            gaps = pd.concat([gaps, pd.DataFrame({"activity": missing_little, "note": "little data"})], ignore_index=True)
        gaps = gaps[["activity", f"median_f1_{g.second}", f"median_f1_{g.first}", f"n_{g.second}", f"n_{g.first}",
                     f"delta_f1_{g.first}_minus_{g.second}", "rank_abs_gap", "note"]]
        gaps.to_csv(results_dir / f"{g.prefix}_activity_gap.csv", index=False)
        plots.plot_poster_activity_gap(
            gaps, results_dir / f"{g.prefix}_activity_gap.png", groups=g.groups,
            title=f"F1 per activity by {g.noun} (Δ = {g.delta_text})",
            note=pooled_note(results_dir, little_data, g),
        )

    # 3. Overlap of sex and activity level (and, for activity level, the four subgroups); main outcome
    #    only, because the groups are the same for both outcomes
    if not hard:
        in_results = participants[participants["participant_id"].isin(per_person["participant_id"])]
        if g.column == "sex":
            crosstab = fairness.activity_group_crosstab(participants[participants["sex"].isin(SEXES)], CROSSTAB_THRESHOLDS)
            crosstab.to_csv(results_dir / "sex_activity_crosstab.csv", index=False)
        else:
            crosstab = fairness.activity_group_crosstab(in_results[in_results["sex"].isin(SEXES)], (g.threshold,))
            crosstab.to_csv(results_dir / f"{g.prefix}_sex_crosstab.csv", index=False)
            subgroups = fairness.subgroup_medians(per_person, "sex", "activity_level")
            subgroups["note"] = "descriptive only, no tests (small cells)"
            subgroups.to_csv(results_dir / f"{g.prefix}_subgroups.csv", index=False)

    # 4. Equivalence and power
    eq_power = None if skip_power else equivalence_and_power(per_person, results_dir, g)

    # 5. Confounders: crosstabs, sensitivity without slipped thigh sensor; sitting by session factors (sex only).
    #    For the second outcome only the sensitivity analysis (the groups are the same).
    confounders = sens = sitting = None
    sessions_path = sessions_path or Path(cfg["metadata_path"]).parent / "sessions.csv"
    if sessions_path.is_file():
        sessions = sessions_with_windows(load_sessions(sessions_path), results_dir)
        persons = person_factors(sessions, participants, g)
        persons = persons[persons["participant_id"].isin(per_person["participant_id"])]
        if not hard:
            factors = [*SESSION_FACTORS, "handedness"] + (["sex"] if g.column != "sex" else [])
            confounders = fairness.confounder_crosstabs(persons, factors, group_col=g.column, groups=g.groups)
            confounders.to_csv(results_dir / f"{g.prefix}_confounders.csv", index=False)
            both = persons[(persons[SESSION_FACTORS] == "both").any(axis=1)]
            for _, row in both.iterrows():
                diff = [f for f in SESSION_FACTORS if row[f] == "both"]
                print(f"[note] {row['participant_id']} has {row['n_sessions']} sessions; counted once, as 'both' for {diff}")
        sens = sensitivity(per_person, per_activity, persons, g)
        sens.to_csv(results_dir / f"{g.prefix}_sensitivity.csv", index=False)
        if g.column == "sex" and not hard:
            sitting = fairness.activity_f1_by_factor(per_activity, persons, "sitting", ["scenario", "sensor_set"])
            sitting.to_csv(results_dir / "sitting_by_session_factors.csv", index=False)
    else:
        print(f"[skip] {sessions_path} not found: no confounder tables (format: data/metadata/sessions_example.csv)")

    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        outcome_text = f"over {', '.join(HARD_ACTIVITIES)} " if hard else ""
        print(f"\nPer-person macro-F1 {outcome_text}by {g.title} (differences: {g.first_label} - {g.second_label}):")
        print(summary.to_string(index=False))
        if gaps is not None:
            print(f"\nF1 per activity (median over persons, delta = {g.first_label} - {g.second_label}):")
            print(gaps.to_string(index=False))
        if crosstab is not None:
            print("\nPersons per sex and activity group:")
            print(crosstab.to_string(index=False))
        for title, table in (("Subgroups sex x activity level (descriptive)", subgroups),
                             ("Equivalence and power", eq_power), ("Confounders (persons)", confounders),
                             ("Sensitivity", sens), ("Sitting F1 by session factor (median)", sitting)):
            if table is not None:
                print(f"\n{title}:")
                print(table.drop(columns=[c for c in ("details", "note") if c in table]).to_string(index=False))
    counts = ", ".join(f"{plots.POSTER_STYLE[grp]['label'].lower()} {n[grp]}" for grp in g.groups)
    print(f"\nn: {counts}. Saved {g.prefix}_* files to {results_dir}")


def build_parser(groups: tuple[str, ...] = ("sex", "activity")) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    if len(groups) > 1:
        parser.add_argument("--group", choices=groups, required=True, help="grouping to compare")
        parser.add_argument("--threshold", type=int, default=None,
                            help="active = active_days >= threshold (only for --group activity)")
    parser.add_argument("--config", type=Path, default=None, help="path to config.yaml")
    parser.add_argument("--results-dir", type=Path, default=None, help="results folder (default: results/real)")
    parser.add_argument("--participants", type=Path, default=None, help="participants.csv (default: from config)")
    parser.add_argument("--sessions", type=Path, default=None,
                        help="sessions.csv (default: sessions.csv next to participants.csv)")
    parser.add_argument("--skip-power", action="store_true", help="skip equivalence check and power simulations")
    parser.add_argument("--outcome", choices=("main", "hard"), default="main",
                        help="main: per-person macro-F1 (8 activities); hard: second outcome over "
                             f"{', '.join(HARD_ACTIVITIES)}, outputs with prefix hard_")
    return parser


def main(argv: list[str] | None = None, group: str | None = None) -> None:
    """Command line entry; ``group`` fixes the grouping (used by analyze_by_sex.py)."""
    args = build_parser(("sex",) if group else ("sex", "activity")).parse_args(argv)
    group = group or args.group
    threshold = getattr(args, "threshold", None)
    if group == "sex" and threshold is not None:
        raise SystemExit("--threshold only applies to --group activity")
    run(group, threshold, config=args.config, results_dir=args.results_dir, participants_path=args.participants,
        sessions_path=args.sessions, skip_power=args.skip_power, outcome=args.outcome)


if __name__ == "__main__":
    main()
