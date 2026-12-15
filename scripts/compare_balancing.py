"""Does balanced training reduce the group gaps? (#24, sub-question 3)

Runs the random forest with LOSO on the same windows and seeds
    - unbalanced (the baseline),
    - balanced by windows (main run): every person stays in training, windows of the group with
      more windows are downsampled,
    - balanced by participants (counter-check): random persons of the larger group are dropped,
each balanced variant once for sex and once for activity level. Only the training sets are
balanced; every test person is scored on all of their windows. Gaps are men - women and
active - less active (median per-person macro-F1).

Writes into results/balancing/ (or --run-name):
    balancing_comparison.csv   one row per grouping and training variant: gap with 95 % bootstrap CI,
                               SD of the gap over seeds, mean per-person macro-F1, and the paired
                               changes balanced - unbalanced (gap and macro-F1) with 95 % CIs
    balancing_activity_gaps.csv  median F1 gap per activity (exploratory)
    balancing_comparison.png   gap and macro-F1 before and after balancing
    <variant>/                 per_person_f1.csv, per_person_f1_per_seed.csv,
                               per_person_activity_f1.csv, overall_class_f1.csv

Usage:
    uv run python scripts/compare_balancing.py
    uv run python scripts/compare_balancing.py --synthetic    # fake data, tests the script only
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # only write image files, never open windows

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import LeaveOneGroupOut  # noqa: E402

from har_fairness import fairness, plots  # noqa: E402
from har_fairness.balanced import make_balancer, run_balanced_loso  # noqa: E402
from har_fairness.config import load_config  # noqa: E402
from har_fairness.features import extract_features  # noqa: E402
from har_fairness.load_data import load_all_recordings, load_participants, make_synthetic_dataset  # noqa: E402
from har_fairness.train_eval import run_loso, run_over_seeds  # noqa: E402
from har_fairness.windowing import window_recordings  # noqa: E402

VARIANTS = {"unbalanced": "Unbalanced", "windows": "Balanced by windows (main)",
            "participants": "Balanced by persons (check)"}


def training_size(meta: pd.DataFrame, group_col: str, variant: str, seeds: list[int]) -> tuple[float, float]:
    """Mean number of training windows and persons per fold (over folds and seeds)."""
    people = meta["participant_id"].to_numpy()
    folds = list(LeaveOneGroupOut().split(people, groups=people))
    sizes = []
    for seed in seeds:
        balance = None if variant == "unbalanced" else make_balancer(meta[group_col].to_numpy(), people, variant, seed)
        for train, test in folds:
            idx = train if balance is None else balance(train, str(people[test][0]))
            sizes.append((len(idx), len(np.unique(people[idx]))))
    windows, persons = np.mean(sizes, axis=0)
    return float(windows), float(persons)


def compare_to_unbalanced(balanced: pd.DataFrame, unbalanced: pd.DataFrame, group_col: str) -> dict:
    """Paired changes (balanced - unbalanced, same persons): group gap and mean macro-F1, with 95 % CIs.

    ``abs_gap_change`` < 0 means that the gap moved towards 0.
    """
    new = balanced.set_index("participant_id").sort_index()
    ref = unbalanced.set_index("participant_id").sort_index()
    if not new.index.equals(ref.index):
        raise ValueError("balanced and unbalanced runs were not scored on the same persons")
    first, second = fairness.GROUP_ORDER[group_col]
    a, b = ref[group_col] == first, ref[group_col] == second
    scores = [t.loc[m, "macro_f1"].to_numpy() for t in (new, ref) for m in (a, b)]
    change = fairness.paired_gap_change(*scores)
    gap_new, gap_ref = (np.median(x) - np.median(y) for x, y in (scores[:2], scores[2:]))
    diff = new["macro_f1"] - ref["macro_f1"]
    low, high = fairness.bootstrap_mean(diff)
    return {"gap_change": change["gap_change"], "gap_change_ci_low": change["ci_low"],
            "gap_change_ci_high": change["ci_high"], "abs_gap_change": abs(gap_new) - abs(gap_ref),
            "macro_f1_change": diff.mean(), "macro_f1_change_ci_low": low, "macro_f1_change_ci_high": high}


def describe_run(per_person: pd.DataFrame, per_seed: pd.DataFrame, group_col: str) -> dict:
    """Gap with CI, spread of the gap over seeds, and mean per-person macro-F1 with CI."""
    first, second = fairness.GROUP_ORDER[group_col]
    s = fairness.group_summary(per_person, group_col, first, second).set_index("row")
    comp = s.loc[f"{first}_minus_{second}"]
    seed_scores = per_seed.merge(per_person[["participant_id", group_col]], on="participant_id")
    medians = seed_scores.groupby(["seed", group_col])["macro_f1"].median().unstack()
    low, high = fairness.bootstrap_mean(per_person["macro_f1"])
    return {"n_first": int(s.loc[first, "n"]), "n_second": int(s.loc[second, "n"]),
            "median_first": s.loc[first, "median"], "median_second": s.loc[second, "median"],
            "gap": comp["median_diff"], "gap_ci_low": comp["median_diff_ci_low"],
            "gap_ci_high": comp["median_diff_ci_high"], "rank_biserial": comp["rank_biserial"],
            "p_value": comp["p_value"], "gap_sd_seeds": (medians[first] - medians[second]).std(),
            "macro_f1_mean": per_person["macro_f1"].mean(), "macro_f1_ci_low": low, "macro_f1_ci_high": high}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None, help="path to config.yaml")
    parser.add_argument("--run-name", default=None, help="results subfolder (default: balancing)")
    parser.add_argument("--synthetic", action="store_true", help="use synthetic data (tests the script only)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out = Path(cfg["results_dir"]) / (args.run_name or ("balancing_synthetic" if args.synthetic else "balancing"))
    out.mkdir(parents=True, exist_ok=True)
    threshold, seeds, trees = cfg["active_threshold_days"], list(cfg["seeds"]), cfg["n_estimators"]
    if args.synthetic:
        recordings, participants = make_synthetic_dataset(cfg)
    else:
        participants = load_participants(cfg["metadata_path"])
        recordings = load_all_recordings(cfg)

    windows, meta, channels = window_recordings(recordings, cfg)
    X = extract_features(windows, channels, cfg["sampling_rate_hz"], norm_only_joints=cfg.get("norm_only_joints") or [])
    persons = fairness.add_groups(meta[["participant_id"]].drop_duplicates(), participants, threshold)
    group_map = persons.set_index("participant_id")
    unknown = {p for p in meta["participant_id"].unique()
               if p not in group_map.index or group_map.loc[p, list(fairness.GROUP_COLUMNS)].isna().any()}
    if unknown:  # the comparison needs the same persons in every run
        raise SystemExit(f"sex or active_days missing in participants.csv for: {sorted(unknown)}")
    for col in fairness.GROUP_COLUMNS:
        meta[col] = meta["participant_id"].map(group_map[col])
    y, groups = meta["label"].to_numpy(), meta["participant_id"].to_numpy()
    little_data = list(cfg.get("macro_f1_excluded_activities") or [])
    score_labels = sorted(set(y) - set(little_data))
    print(f"{len(persons)} persons, {len(y)} windows, {X.shape[1]} features; seeds {seeds}")

    def save(runs: dict[str, pd.DataFrame], name: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        folder = out / name
        folder.mkdir(exist_ok=True)
        cols = ["participant_id", *fairness.GROUP_COLUMNS]
        person = runs["per_person"].merge(persons[cols], on="participant_id")
        activity = runs["per_activity"].merge(persons[cols], on="participant_id")
        person.to_csv(folder / "per_person_f1.csv", index=False)
        activity.to_csv(folder / "per_person_activity_f1.csv", index=False)
        runs["per_seed_person"].to_csv(folder / "per_person_f1_per_seed.csv", index=False)
        runs["class_f1"].to_csv(folder / "overall_class_f1.csv", index=False)
        return person, activity, runs["per_seed_person"]

    baseline = save(run_over_seeds(
        lambda seed: run_loso(X, y, groups, n_estimators=trees, random_state=seed, score_labels=score_labels),
        seeds, y, little_data), "unbalanced")

    rows, activity_rows = [], []
    for col in fairness.GROUP_COLUMNS:
        first, second = fairness.GROUP_ORDER[col]
        for variant, label in VARIANTS.items():
            if variant == "unbalanced":
                person, activity, per_seed = baseline
            else:
                person, activity, per_seed = save(run_over_seeds(
                    lambda seed: run_balanced_loso(X, meta, col, balance_on=variant, n_estimators=trees,
                                                   random_state=seed, score_labels=score_labels),
                    seeds, y, little_data), f"{col}_{variant}")
            n_windows, n_persons = training_size(meta, col, variant, seeds)
            row = {"grouping": col, "gap_direction": f"{first} - {second}", "training": variant, "label": label,
                   "train_windows_mean": n_windows, "train_persons_mean": n_persons,
                   **describe_run(person, per_seed, col)}
            if variant != "unbalanced":
                row.update(compare_to_unbalanced(person, baseline[0], col))
            rows.append(row)
            activity_rows.append(fairness.activity_gaps(activity, col, little_data).assign(grouping=col, training=variant))
            print(f"{col}, {variant}: gap {row['gap']:+.3f}, macro-F1 {row['macro_f1_mean']:.3f}", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(out / "balancing_comparison.csv", index=False)
    pd.concat(activity_rows, ignore_index=True).to_csv(out / "balancing_activity_gaps.csv", index=False)

    wide = pd.DataFrame({"label": list(VARIANTS.values())})
    panels = []
    for col, name, direction in (("sex", "sex", "men − women"), ("activity_level", "activity", "active − less active")):
        part = table[table["grouping"] == col].reset_index(drop=True)
        for c in ("gap", "macro_f1_mean"):
            stem = c.removesuffix("_mean")
            wide[[f"{col}_{c}", f"{col}_{c}_low", f"{col}_{c}_high"]] = part[[c, f"{stem}_ci_low", f"{stem}_ci_high"]]
        panels += [
            {"value": f"{col}_gap", "low": f"{col}_gap_low", "high": f"{col}_gap_high", "zero": "yes",
             "title": f"Balanced for {name}: gap", "xlabel": f"Median F1, {direction}"},
            {"value": f"{col}_macro_f1_mean", "low": f"{col}_macro_f1_mean_low", "high": f"{col}_macro_f1_mean_high",
             "title": f"Balanced for {name}: accuracy", "xlabel": "Mean macro-F1 per person"},
        ]
    n = persons[list(fairness.GROUP_COLUMNS)].apply(pd.Series.value_counts)
    plots.plot_model_comparison(
        wide, panels, out / "balancing_comparison.png",
        note=f"{'SYNTHETIC DATA. ' if args.synthetic else ''}Lines: 95 % bootstrap CIs over persons. "
             f"{n.loc['female', 'sex']:.0f} women, {n.loc['male', 'sex']:.0f} men; "
             f"{n.loc['active', 'activity_level']:.0f} active (active_days ≥ {threshold}), "
             f"{n.loc['less_active', 'activity_level']:.0f} less active. Random forest, LOSO, {len(seeds)} seeds; "
             f"macro-F1 over {len(score_labels)} activities.",
    )
    with pd.option_context("display.width", 200, "display.max_columns", 40, "display.float_format", "{:.3f}".format):
        print("\n" + table.drop(columns=["label", "gap_direction"]).T.to_string(header=False))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
