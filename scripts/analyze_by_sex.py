"""Compare recognition accuracy by sex from existing LOSO results (no training).

Reads per_person_f1.csv and per_person_activity_f1.csv written by run_pipeline.py,
joins them with data/metadata/participants.csv and writes into the same results folder:
    sex_summary.csv          n, median, IQR, mean per group; median difference and rank-biserial
                             (men - women / men vs. women) with bootstrap 95 % CIs; Mann-Whitney U
    sex_boxplot.png          per-person macro-F1, women vs. men (300 dpi)
    sex_activity_gap.csv     median F1 per activity and group, delta = men - women
    sex_activity_gap.png     the same as bar chart (300 dpi)
    sex_activity_crosstab.csv  persons per sex x activity group (active_days >= 5 and >= 4)
    sex_equivalence_power.csv  equivalence check (+-0.03, 90 % bootstrap CI), minimal detectable
                             effect of Mann-Whitney U at the observed n, persons per group needed
                             to show equivalence (simulations, see har_fairness.power)
    sex_power_curve.csv, sex_equivalence_n_grid.csv  the full simulation grids
    sex_confounders.csv      persons per sex x scenario, sensor set, slipped thigh sensor, handedness
    sex_sensitivity.csv      group comparison and sitting gap without persons with a slipped thigh sensor
    sitting_by_session_factors.csv  median sitting F1 by scenario and sensor set (overall and per sex)

The confounder parts need data/metadata/sessions.csv (local file, format:
data/metadata/sessions_example.csv); without it they are skipped.

Usage:
    uv run python scripts/analyze_by_sex.py                       # results/real
    uv run python scripts/analyze_by_sex.py --results-dir results/<run>
    uv run python scripts/analyze_by_sex.py --skip-power          # without the slow simulations
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # only write image files, never open windows

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from har_fairness import fairness, plots, power  # noqa: E402
from har_fairness.config import load_config  # noqa: E402
from har_fairness.load_data import load_participants, load_sessions, normalize_participant_id  # noqa: E402

GROUPS = ("female", "male")      # order in tables and plots: women first
FIRST, SECOND = "male", "female"  # differences are men - women (positive = men score higher)
BOOTSTRAP_REPS = 10_000
BOOTSTRAP_SEED = 42
CROSSTAB_THRESHOLDS = (5, 4)      # main split and counter-check
METADATA_COLUMNS = ["sex", "age", "height_cm", "handedness", "active_days", "activity_level"]

# Equivalence and power (decisions.md, 2026-12-07)
EQUIVALENCE_MARGIN = 0.03         # macro-F1, men - women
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

# Confounders (decisions.md, 2026-12-07)
SESSION_FACTORS = ["scenario", "sensor_set", "thigh_slipped"]
KEEP_DESPITE_SLIP = {"P06"}       # slipped thigh, but windows after the slip are already cut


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


def join_sex(scores: pd.DataFrame, participants: pd.DataFrame) -> pd.DataFrame:
    """Add sex from participants.csv; warn about persons without sex or not in the results."""
    merged = scores.merge(participants[["participant_id", "sex"]], on="participant_id", how="left",
                          validate="many_to_one")
    no_sex = sorted(merged.loc[merged["sex"].isna(), "participant_id"].unique())
    if no_sex:
        print(f"[warn] no sex in participants.csv for {no_sex}; left out of the comparison")
    unknown = sorted(set(merged["sex"].dropna()) - set(GROUPS))
    if unknown:
        print(f"[warn] sex values other than {GROUPS} are left out: {unknown}")
    return merged[merged["sex"].isin(GROUPS)]


def pooled_note(results_dir: Path, little_data: list[str]) -> str | None:
    """One-line note with the pooled F1 of little-data activities, if overall_class_f1.csv exists."""
    path = results_dir / "overall_class_f1.csv"
    if not little_data or not path.is_file():
        return None
    pooled = pd.read_csv(path)
    parts = [f"{r['activity']}: pooled F1 = {r['f1']:.2f} over all persons ({r['support']} windows)"
             for _, r in pooled[pooled["activity"].isin(little_data)].iterrows()]
    return "; ".join(parts) + "; little data, not split by sex" if parts else None


def equivalence_and_power(per_person: pd.DataFrame, results_dir: Path) -> pd.DataFrame:
    """Equivalence check, minimal detectable effect and n needed for equivalence; writes CSVs."""
    a = per_person.loc[per_person["sex"] == FIRST, "macro_f1"].to_numpy()
    b = per_person.loc[per_person["sex"] == SECOND, "macro_f1"].to_numpy()
    residuals = power.centered_residuals(a, b)
    pooled_sd = float(np.std(residuals, ddof=1))
    rows = []

    eq = power.equivalence_check(a, b, EQUIVALENCE_MARGIN, n_boot=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED,
                                 ci=EQUIVALENCE_CI)
    for _, r in eq.iterrows():
        rows.append({"section": "equivalence", "quantity": r["statistic"], "value": r.get("estimate"),
                     "ci_low": r.get("ci_low"), "ci_high": r.get("ci_high"), "result": r["result"],
                     "details": f"margin +-{EQUIVALENCE_MARGIN}, {EQUIVALENCE_CI:.0%} bootstrap CI strictly inside, "
                                f"{BOOTSTRAP_REPS} resamples within groups, seed {BOOTSTRAP_SEED}; n = {len(a)} men, {len(b)} women"})

    curve = power.simulate_mw_power(residuals, len(a), len(b), MW_DELTAS, n_sim=MW_SIMS, seed=SIM_SEED, alpha=ALPHA)
    curve.to_csv(results_dir / "sex_power_curve.csv", index=False)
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
    grid.to_csv(results_dir / "sex_equivalence_n_grid.csv", index=False)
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
    table.to_csv(results_dir / "sex_equivalence_power.csv", index=False)
    return table


def person_factors(sessions: pd.DataFrame, participants: pd.DataFrame) -> pd.DataFrame:
    """One row per person: sex, handedness and the session factors (\"both\" if sessions differ)."""
    factors = fairness.person_level_factors(sessions, SESSION_FACTORS)
    return factors.merge(participants[["participant_id", "sex", "handedness"]], on="participant_id", how="inner")


def sensitivity(per_person: pd.DataFrame, per_activity: pd.DataFrame, persons: pd.DataFrame) -> pd.DataFrame:
    """Group comparison and sitting gap for all persons and without persons with a slipped thigh sensor."""
    slipped = set(persons.loc[persons["thigh_slipped"] != "false", "participant_id"]) - KEEP_DESPITE_SLIP
    subsets = {"all_persons": set(), "without_thigh_slipped": slipped}
    rows = []
    for name, excluded in subsets.items():
        pp = per_person[~per_person["participant_id"].isin(excluded)]
        pa = per_activity[~per_activity["participant_id"].isin(excluded)]
        s = fairness.group_summary(pp, "sex", FIRST, SECOND, n_boot=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED).set_index("row")
        comp = s.loc[f"{FIRST}_minus_{SECOND}"]
        gaps = fairness.activity_median_gaps(pa, "sex", FIRST, SECOND).set_index("activity")
        rows.append({
            "subset": name, "excluded_persons": ";".join(sorted(excluded)),
            f"n_{SECOND}": int(s.loc[SECOND, "n"]), f"n_{FIRST}": int(s.loc[FIRST, "n"]),
            f"median_{SECOND}": s.loc[SECOND, "median"], f"median_{FIRST}": s.loc[FIRST, "median"],
            f"median_diff_{FIRST}_minus_{SECOND}": comp["median_diff"],
            "median_diff_ci_low": comp["median_diff_ci_low"], "median_diff_ci_high": comp["median_diff_ci_high"],
            "U": comp["U"], "p_value": comp["p_value"],
            "rank_biserial": comp["rank_biserial"],
            "rank_biserial_ci_low": comp["rank_biserial_ci_low"], "rank_biserial_ci_high": comp["rank_biserial_ci_high"],
            f"sitting_median_{SECOND}": gaps.loc["sitting", f"median_f1_{SECOND}"],
            f"sitting_median_{FIRST}": gaps.loc["sitting", f"median_f1_{FIRST}"],
            f"sitting_delta_{FIRST}_minus_{SECOND}": gaps.loc["sitting", f"delta_f1_{FIRST}_minus_{SECOND}"],
            "note": "" if not excluded else
            "scores of the remaining persons come from LOSO models trained with all persons (no retraining); "
            "this only tests whether the excluded persons drive the comparison, not whether their training "
            "data distort the model. P06 kept (windows after the slip cut)",
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None, help="path to config.yaml")
    parser.add_argument("--results-dir", type=Path, default=None, help="results folder (default: results/real)")
    parser.add_argument("--participants", type=Path, default=None, help="participants.csv (default: from config)")
    parser.add_argument("--sessions", type=Path, default=None,
                        help="sessions.csv (default: sessions.csv next to participants.csv)")
    parser.add_argument("--skip-power", action="store_true", help="skip equivalence check and power simulations")
    args = parser.parse_args()

    cfg = load_config(args.config)
    results_dir = args.results_dir or Path(cfg["results_dir"]) / "real"
    participants = load_participants(args.participants or cfg["metadata_path"])
    little_data = list(cfg.get("macro_f1_excluded_activities") or [])

    per_person, per_activity = read_results(results_dir)
    print(f"{len(per_person)} persons in {results_dir / 'per_person_f1.csv'}")
    not_in_results = sorted(set(participants["participant_id"]) - set(per_person["participant_id"]))
    if not_in_results:
        print(f"[note] in participants.csv but not in the results: {not_in_results}")
    per_person = join_sex(per_person, participants)
    per_activity = join_sex(per_activity, participants)

    # 1. Per-person macro-F1: descriptives, Mann-Whitney U, rank-biserial, bootstrap CIs
    summary = fairness.group_summary(per_person, "sex", FIRST, SECOND, n_boot=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED)
    summary = summary.set_index("row").loc[[*GROUPS, f"{FIRST}_minus_{SECOND}"]].reset_index()
    summary.to_csv(results_dir / "sex_summary.csv", index=False)

    n = {g: int((per_person["sex"] == g).sum()) for g in GROUPS}
    n_activities = (per_person["n_scored_activities"].max() if "n_scored_activities" in per_person
                    else per_activity["activity"].nunique())
    plots.plot_poster_group_boxplot(
        per_person, results_dir / "sex_boxplot.png", groups=GROUPS,
        ylabel="Macro-F1 per person (LOSO)",
        title="Recognition accuracy by sex",
        note=f"Each point is one person (mean over seeds). Macro-F1 over {n_activities} activities"
             f"{', without ' + ', '.join(little_data) if little_data else ''}.",
    )

    # 2. F1 per activity: median per group and delta = men - women
    gaps = fairness.activity_median_gaps(per_activity, "sex", FIRST, SECOND, little_data=little_data)
    missing_little = [a for a in little_data if a not in set(gaps["activity"])]
    if missing_little:  # not scored per person, so not in the per-activity results
        gaps = pd.concat([gaps, pd.DataFrame({"activity": missing_little, "note": "little data"})], ignore_index=True)
    gaps = gaps[["activity", f"median_f1_{SECOND}", f"median_f1_{FIRST}", f"n_{SECOND}", f"n_{FIRST}",
                 f"delta_f1_{FIRST}_minus_{SECOND}", "rank_abs_gap", "note"]]
    gaps.to_csv(results_dir / "sex_activity_gap.csv", index=False)
    plots.plot_poster_activity_gap(
        gaps, results_dir / "sex_activity_gap.png", groups=GROUPS,
        title="F1 per activity by sex (Δ = men − women)",
        note=pooled_note(results_dir, little_data),
    )

    # 3. Overlap of sex and activity group
    crosstab = fairness.activity_group_crosstab(participants[participants["sex"].isin(GROUPS)], CROSSTAB_THRESHOLDS)
    crosstab.to_csv(results_dir / "sex_activity_crosstab.csv", index=False)

    # 4. Equivalence and power
    eq_power = None if args.skip_power else equivalence_and_power(per_person, results_dir)

    # 5. Confounders: crosstabs, sensitivity without slipped thigh sensor, sitting by session factors
    sessions_path = args.sessions or Path(cfg["metadata_path"]).parent / "sessions.csv"
    confounders = sens = sitting = None
    if sessions_path.is_file():
        persons = person_factors(load_sessions(sessions_path), participants)
        persons = persons[persons["participant_id"].isin(per_person["participant_id"])]
        confounders = fairness.confounder_crosstabs(persons, [*SESSION_FACTORS, "handedness"], groups=GROUPS)
        confounders.to_csv(results_dir / "sex_confounders.csv", index=False)
        both = persons[(persons[SESSION_FACTORS] == "both").any(axis=1)]
        for _, row in both.iterrows():
            diff = [f for f in SESSION_FACTORS if row[f] == "both"]
            print(f"[note] {row['participant_id']} has {row['n_sessions']} sessions; counted once, as 'both' for {diff}")
        sens = sensitivity(per_person, per_activity, persons)
        sens.to_csv(results_dir / "sex_sensitivity.csv", index=False)
        sitting = fairness.activity_f1_by_factor(per_activity, persons, "sitting", ["scenario", "sensor_set"])
        sitting.to_csv(results_dir / "sitting_by_session_factors.csv", index=False)
    else:
        print(f"[skip] {sessions_path} not found: no confounder tables (format: data/metadata/sessions_example.csv)")

    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print("\nPer-person macro-F1 by sex (differences: men - women):")
        print(summary.to_string(index=False))
        print("\nF1 per activity (median over persons, delta = men - women):")
        print(gaps.to_string(index=False))
        print("\nPersons per sex and activity group:")
        print(crosstab.to_string(index=False))
        for title, table in (("Equivalence and power", eq_power), ("Confounders (persons)", confounders),
                             ("Sensitivity", sens), ("Sitting F1 by session factor (median)", sitting)):
            if table is not None:
                print(f"\n{title}:")
                print(table.drop(columns=[c for c in ("details", "note") if c in table]).to_string(index=False))
    print(f"\nn: women {n['female']}, men {n['male']}. Saved sex_* files to {results_dir}")


if __name__ == "__main__":
    main()
