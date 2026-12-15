"""Run the full analysis: load -> windows -> features -> LOSO -> fairness -> results/.

Usage:
    uv run python scripts/run_pipeline.py --synthetic    # fake data, tests the pipeline
    uv run python scripts/run_pipeline.py --load-only    # real data: load + windowing summary only
    uv run python scripts/run_pipeline.py                # real data, needs data/metadata/participants.csv

Check runs override single config values and write to their own folder, e.g.
    uv run python scripts/run_pipeline.py --skip-balanced --run-name check_without_P06 \
        --set "excluded_participants=[P02, P06]"
"""

import argparse
import time
from pathlib import Path
from typing import Any

import matplotlib
import yaml

matplotlib.use("Agg")  # only write image files, never open windows

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from har_fairness import fairness, plots  # noqa: E402
from har_fairness.balanced import run_balanced_loso  # noqa: E402
from har_fairness.config import PATH_KEYS, load_config  # noqa: E402
from har_fairness.features import extract_features  # noqa: E402
from har_fairness.load_data import (  # noqa: E402
    load_all_recordings,
    load_participants,
    make_synthetic_dataset,
    parse_trial_id,
)
from har_fairness.train_eval import most_confused_pairs, run_loso, run_over_seeds  # noqa: E402
from har_fairness.windowing import window_recordings  # noqa: E402

GROUP_INFO_COLUMNS = ["participant_id", "sex", "activity_level", "active_days", "height_cm"]


def loso_sessions(meta: pd.DataFrame) -> pd.DataFrame:
    """One row per session whose windows went into the LOSO run (every window is predicted once
    per seed): session_id, trial_id, participant_id, n_windows. Lets later analyses take the
    sessions per person from the run itself (e.g. scenario and sensor set in analyze_confounders.py).
    """
    s = meta.groupby(["participant_id", "trial_id"]).size().rename("n_windows").reset_index()
    s.insert(0, "session_id", [parse_trial_id(t)["session"] for t in s["trial_id"]])
    return s.sort_values(["participant_id", "session_id"]).reset_index(drop=True)


def loso_predictions(meta: pd.DataFrame, predictions_by_seed: dict[int, np.ndarray]) -> pd.DataFrame:
    """Per-window LOSO predictions, one row per window and seed.

    Columns: participant_id, session_id, trial_id, window_index (0-based position of the window
    within its session, in time order), start_s, end_s (seconds since the first sync flip), seed,
    true_label, predicted_label. Each window is predicted by the model of the fold that held out
    its person. Lets confusions be checked per person after the run.
    """
    base = meta[["participant_id", "trial_id", "start_s", "end_s", "label"]].reset_index(drop=True)
    base.insert(1, "session_id", [parse_trial_id(t)["session"] for t in base["trial_id"]])
    base.insert(3, "window_index", base.groupby("trial_id").cumcount())
    base = base.rename(columns={"label": "true_label"})
    parts = []
    for seed, predicted in predictions_by_seed.items():
        if len(predicted) != len(base):
            raise ValueError(f"seed {seed}: {len(predicted)} predictions for {len(base)} windows")
        parts.append(base.assign(seed=seed, predicted_label=np.asarray(predicted)))
    columns = ["participant_id", "session_id", "trial_id", "window_index", "start_s", "end_s", "seed",
               "true_label", "predicted_label"]
    return pd.concat(parts, ignore_index=True)[columns]


def recording_summary(recordings: list[dict[str, Any]], meta: pd.DataFrame, joints: list[str]) -> pd.DataFrame:
    """One row per trial: duration, labeled share, NaN share per joint, valid windows."""
    rows = []
    windows_per_trial = meta.groupby("trial_id").size()
    for rec in recordings:
        sig = rec["signals"]
        row = {
            "trial_id": rec["trial_id"],
            "participant_id": rec["participant_id"],
            "duration_s": round(float(sig["time_s"].iloc[-1]), 1),
            "labeled_share": round(float(pd.notna(rec["sample_labels"]).mean()), 3),
        }
        for joint in joints:
            cols = [c for c in sig.columns if c.startswith(f"{joint}_")]
            row[f"nan_share_{joint}"] = round(float(sig[cols].isna().any(axis=1).mean()), 3)
        row["valid_windows"] = int(windows_per_trial.get(rec["trial_id"], 0))
        row["sync_warnings"] = len(rec["sync_warnings"])
        rows.append(row)
    return pd.DataFrame(rows)


def apply_overrides(cfg: dict[str, Any], overrides: list[str]) -> None:
    """Change config values from ``KEY=VALUE`` strings; VALUE is parsed as YAML (e.g. "[P02, P06]")."""
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep or key not in cfg:
            raise SystemExit(f"--set expects KEY=VALUE with an existing config key, got {item!r}")
        if key in PATH_KEYS:
            raise SystemExit(f"--set cannot change the path {key!r}; use --config instead")
        cfg[key] = yaml.safe_load(value)
        print(f"[override] {key} = {cfg[key]!r}")


def loso_summary(
    per_person: pd.DataFrame, class_f1: pd.DataFrame, score_labels: list[str], seeds: list[int]
) -> pd.DataFrame:
    """One row: spread of the per-person macro-F1 (each already the mean over seeds) across
    persons, the SD across seeds within persons, and the pooled F1 of every activity left
    out of the macro-F1 (mean and SD over seeds)."""
    f1 = per_person["macro_f1"]
    row = {
        "n_persons": len(f1), "n_scored_activities": len(score_labels), "n_seeds": len(seeds),
        "macro_f1_mean": f1.mean(), "macro_f1_sd_across_persons": f1.std(), "macro_f1_median": f1.median(),
        "macro_f1_iqr": f1.quantile(0.75) - f1.quantile(0.25), "macro_f1_min": f1.min(), "macro_f1_max": f1.max(),
        "sd_across_seeds_mean": per_person["macro_f1_sd_seeds"].mean(),
        "sd_across_seeds_max": per_person["macro_f1_sd_seeds"].max(),
        "persons_with_missing_activities": int((per_person["missing_activities"] != "").sum()),
    }
    for _, cls in class_f1[~class_f1["activity"].isin(score_labels)].iterrows():
        row[f"pooled_f1_{cls['activity']}_mean"] = cls["f1"]
        row[f"pooled_f1_{cls['activity']}_sd_seeds"] = cls["f1_sd_seeds"]
    return pd.DataFrame([row])


def save_group_outputs(
    per_person: pd.DataFrame, per_activity: pd.DataFrame, out_dir: Path, prefix: str,
    little_data: list[str] | tuple[str, ...] = (),
) -> pd.DataFrame:
    """Save tests, activity gaps and plots for one LOSO run; return the test table."""
    tests = fairness.compare_groups(per_person)
    tests.to_csv(out_dir / f"{prefix}group_tests.csv", index=False)
    for group_col in fairness.GROUP_COLUMNS:
        fairness.activity_gaps(per_activity, group_col, little_data).to_csv(
            out_dir / f"{prefix}activity_gaps_{group_col}.csv", index=False
        )
        plots.plot_person_f1_boxplot(per_person, group_col, out_dir / f"{prefix}box_macro_f1_{group_col}.png")
        plots.plot_activity_f1_by_group(per_activity, group_col, out_dir / f"{prefix}bar_activity_f1_{group_col}.png")
    return tests


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None, help="path to config.yaml")
    parser.add_argument("--synthetic", action="store_true", help="use synthetic data instead of the real recordings")
    parser.add_argument("--n-participants", type=int, default=12, help="number of synthetic participants")
    parser.add_argument("--load-only", action="store_true", help="real data: only load + window and print a summary")
    parser.add_argument("--skip-balanced", action="store_true", help="skip the balanced-training experiment")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override one config value for this run (YAML value, repeatable)")
    parser.add_argument("--run-name", default=None,
                        help="results subfolder (default: synthetic or real)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    apply_overrides(cfg, args.set)
    out_dir = Path(cfg["results_dir"]) / (args.run_name or ("synthetic" if args.synthetic else "real"))
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. Load
    if args.synthetic:
        recordings, participants = make_synthetic_dataset(cfg, n_participants=args.n_participants)
    else:
        print(f"Loading recordings from {cfg['raw_data_dir']} ...")
        recordings = load_all_recordings(cfg)
        participants = None if args.load_only else load_participants(cfg["metadata_path"])
    print(f"{len(recordings)} recordings from {len({r['participant_id'] for r in recordings})} participants")

    # 2. Windows
    windows, meta, channels = window_recordings(recordings, cfg)
    print(f"{len(windows)} windows of shape {windows.shape[1:]} | labels: {meta['label'].value_counts().to_dict()}")
    summary = recording_summary(recordings, meta, cfg["joints"])
    summary.to_csv(out_dir / "recording_summary.csv", index=False)
    meta.groupby(["participant_id", "label"]).size().unstack(fill_value=0).to_csv(out_dir / "windows_per_participant.csv")
    if args.load_only:
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(summary.to_string(index=False))
            print("\nWindows per participant and activity:")
            print(meta.groupby(["participant_id", "label"]).size().unstack(fill_value=0).to_string())
        print(f"\nSaved summaries to {out_dir} ({time.time() - t0:.0f}s)")
        return

    # 3. Features
    norm_only = cfg.get("norm_only_joints") or []
    X = extract_features(windows, channels, cfg["sampling_rate_hz"], norm_only_joints=norm_only)
    print(f"Feature matrix: {X.shape} (norm-only joints: {norm_only or 'none'})")

    # 4. LOSO baseline, once per seed. Per-person scores use an explicit activity list without
    #    the macro_f1_excluded_activities (those are still trained and predicted) and only the
    #    activities the person still has; per person, macro-F1 is the mean over the seeds.
    little_data = cfg.get("macro_f1_excluded_activities") or []
    score_labels = sorted(set(meta["label"]) - set(little_data))
    seeds = list(cfg["seeds"])
    print(f"Per-person macro-F1 over {len(score_labels)} activities: {score_labels}; seeds: {seeds}")
    y = meta["label"].to_numpy()
    groups = meta["participant_id"].to_numpy()
    predictions_by_seed: dict[int, np.ndarray] = {}

    def run_one(seed: int):
        out = run_loso(X, y, groups, n_estimators=cfg["n_estimators"], random_state=seed, score_labels=score_labels)
        predictions_by_seed[seed] = out[2]  # kept for loso_predictions.csv
        return out

    runs = run_over_seeds(run_one, seeds, y, little_data)
    per_person, per_activity, class_f1 = runs["per_person"], runs["per_activity"], runs["class_f1"]
    class_f1.to_csv(out_dir / "overall_class_f1.csv", index=False)
    runs["per_seed_person"].to_csv(out_dir / "per_person_f1_per_seed.csv", index=False)
    summary_row = loso_summary(per_person, class_f1, score_labels, seeds)
    summary_row.to_csv(out_dir / "loso_summary.csv", index=False)
    per_person = fairness.add_groups(per_person, participants, cfg["active_threshold_days"])
    per_activity = per_activity.merge(per_person[GROUP_INFO_COLUMNS], on="participant_id", how="inner")
    per_person.to_csv(out_dir / "per_person_f1.csv", index=False)
    per_activity.to_csv(out_dir / "per_person_activity_f1.csv", index=False)
    loso_sessions(meta).to_csv(out_dir / "loso_sessions.csv", index=False)
    loso_predictions(meta, predictions_by_seed).to_csv(out_dir / "loso_predictions.csv", index=False)
    r = summary_row.iloc[0]
    print(f"LOSO done. Per-person macro-F1 ({len(score_labels)} activities, mean over {len(seeds)} seeds, "
          f"n = {int(r['n_persons'])}): mean {r['macro_f1_mean']:.3f}, SD across persons "
          f"{r['macro_f1_sd_across_persons']:.3f}, median {r['macro_f1_median']:.3f}, "
          f"min {r['macro_f1_min']:.3f}, max {r['macro_f1_max']:.3f}; SD across seeds within a person: "
          f"mean {r['sd_across_seeds_mean']:.4f}, max {r['sd_across_seeds_max']:.4f}")
    for _, row in per_person[per_person["missing_activities"] != ""].iterrows():
        print(f"[note] {row['participant_id']} has no windows of: {row['missing_activities']} (not in their macro-F1)")
    confusion = runs["confusion"]
    confusion.to_csv(out_dir / "confusion_matrix.csv")
    confused = most_confused_pairs(confusion)
    confused.to_csv(out_dir / "most_confused_pairs.csv", index=False)
    plots.plot_confusion_matrix(
        confusion, out_dir / "confusion_matrix.png",
        title=f"LOSO confusion matrix, all persons (% of true windows, mean over {len(seeds)} seeds)",
        note={a: "little data" for a in little_data},
    )
    print("Most confused activities (share of the true activity's windows, mean over seeds):")
    for _, pair in confused.head(5).iterrows():
        print(f"  {pair['true']} -> {pair['predicted']}: {pair['share_of_true']:.1%} ({pair['windows']:.1f} windows)")
    for _, cls in class_f1[class_f1["note"] != ""].iterrows():
        print(f"{cls['activity']}: F1 over all persons = {cls['f1']:.3f} (SD over seeds {cls['f1_sd_seeds']:.3f}, "
              f"{cls['support']} windows, {cls['note']})")

    # 5. Fairness: group tests, activity gaps, OLS
    tests = save_group_outputs(per_person, per_activity, out_dir, prefix="", little_data=little_data)
    print(tests[["grouping", "group_a", "group_b", "median_a", "median_b", "median_diff", "p_value",
                 "rank_biserial"]].to_string(index=False))
    ols = fairness.fit_ols(per_person)
    fairness.ols_table(ols).to_csv(out_dir / "ols_coefficients.csv", index=False)
    (out_dir / "ols_summary.txt").write_text(str(ols.summary()), encoding="utf-8")
    # Same model without height: if the sex coefficient shrinks once height is added, height confounds it.
    ols_no_height = fairness.fit_ols(per_person, formula="macro_f1 ~ C(sex) + active_days")
    fairness.ols_table(ols_no_height).to_csv(out_dir / "ols_coefficients_no_height.csv", index=False)
    sex_term = "C(sex)[T.male]"
    if sex_term in ols.params and sex_term in ols_no_height.params:
        print(f"OLS sex coefficient (male vs female): {ols_no_height.params[sex_term]:+.3f} without height, "
              f"{ols.params[sex_term]:+.3f} with height")

    # 6. Balanced training (one run per grouping variable)
    if not args.skip_balanced:
        group_map = per_person.set_index("participant_id")
        for group_col in fairness.GROUP_COLUMNS:
            meta_g = meta.assign(**{group_col: meta["participant_id"].map(group_map[group_col])})
            bal_runs = run_over_seeds(
                lambda seed: run_balanced_loso(
                    X, meta_g, group_col, balance_on=cfg["balance_on"],
                    n_estimators=cfg["n_estimators"], random_state=seed, score_labels=score_labels,
                ),
                seeds, y[meta_g[group_col].notna().to_numpy()], little_data,
            )
            bal_person, bal_activity = bal_runs["per_person"], bal_runs["per_activity"]
            bal_person = fairness.add_groups(bal_person, participants, cfg["active_threshold_days"])
            bal_activity = bal_activity.merge(bal_person[GROUP_INFO_COLUMNS], on="participant_id", how="inner")
            prefix = f"balanced_{group_col}_"
            bal_person.to_csv(out_dir / f"{prefix}per_person_f1.csv", index=False)
            bal_activity.to_csv(out_dir / f"{prefix}per_person_activity_f1.csv", index=False)
            bal_test = fairness.compare_two_groups(bal_person, group_col)
            base_test = tests.set_index("grouping").loc[group_col]
            print(
                f"Balanced on {group_col}: median gap {base_test['median_diff']:+.3f} -> "
                f"{bal_test['median_diff']:+.3f} ({bal_test['group_a']} - {bal_test['group_b']})"
            )
            pd.DataFrame([bal_test]).to_csv(out_dir / f"{prefix}group_test.csv", index=False)
            plots.plot_person_f1_boxplot(
                bal_person, group_col, out_dir / f"{prefix}box_macro_f1.png",
                title=f"Per-person macro-F1 by {group_col}\n(training balanced on {group_col})",
            )

    print(f"Results saved to {out_dir} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
