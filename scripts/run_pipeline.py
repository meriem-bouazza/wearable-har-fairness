"""Run the full analysis: load -> windows -> features -> LOSO -> fairness -> results/.

Usage:
    uv run python scripts/run_pipeline.py --synthetic    # fake data, tests the pipeline
    uv run python scripts/run_pipeline.py --load-only    # real data: load + windowing summary only
    uv run python scripts/run_pipeline.py                # real data, needs data/metadata/participants.csv
"""

import argparse
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # only write image files, never open windows

import pandas as pd  # noqa: E402

from har_fairness import fairness, plots  # noqa: E402
from har_fairness.balanced import run_balanced_loso  # noqa: E402
from har_fairness.config import load_config  # noqa: E402
from har_fairness.features import extract_features  # noqa: E402
from har_fairness.load_data import load_all_recordings, load_participants, make_synthetic_dataset  # noqa: E402
from har_fairness.train_eval import run_loso  # noqa: E402
from har_fairness.windowing import window_recordings  # noqa: E402

GROUP_INFO_COLUMNS = ["participant_id", "sex", "activity_level", "active_days", "height_cm"]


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


def save_group_outputs(
    per_person: pd.DataFrame, per_activity: pd.DataFrame, out_dir: Path, prefix: str
) -> pd.DataFrame:
    """Save tests, activity gaps and plots for one LOSO run; return the test table."""
    tests = fairness.compare_groups(per_person)
    tests.to_csv(out_dir / f"{prefix}group_tests.csv", index=False)
    for group_col in fairness.GROUP_COLUMNS:
        fairness.activity_gaps(per_activity, group_col).to_csv(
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
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(cfg["results_dir"]) / ("synthetic" if args.synthetic else "real")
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
    X = extract_features(windows, channels, cfg["sampling_rate_hz"])
    print(f"Feature matrix: {X.shape}")

    # 4. LOSO baseline
    per_person, per_activity, _ = run_loso(
        X, meta["label"].to_numpy(), meta["participant_id"].to_numpy(),
        n_estimators=cfg["n_estimators"], random_state=cfg["random_state"],
    )
    per_person = fairness.add_groups(per_person, participants, cfg["active_threshold_days"])
    per_activity = per_activity.merge(per_person[GROUP_INFO_COLUMNS], on="participant_id", how="inner")
    per_person.to_csv(out_dir / "per_person_f1.csv", index=False)
    per_activity.to_csv(out_dir / "per_person_activity_f1.csv", index=False)
    print(f"LOSO done. Median macro-F1 = {per_person['macro_f1'].median():.3f}")

    # 5. Fairness: group tests, activity gaps, OLS
    tests = save_group_outputs(per_person, per_activity, out_dir, prefix="")
    print(tests[["grouping", "group_a", "group_b", "median_a", "median_b", "p_value", "rank_biserial"]].to_string(index=False))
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
            bal_person, bal_activity, _ = run_balanced_loso(
                X, meta_g, group_col, balance_on=cfg["balance_on"],
                n_estimators=cfg["n_estimators"], random_state=cfg["random_state"],
            )
            bal_person = fairness.add_groups(bal_person, participants, cfg["active_threshold_days"])
            bal_activity = bal_activity.merge(bal_person[GROUP_INFO_COLUMNS], on="participant_id", how="inner")
            prefix = f"balanced_{group_col}_"
            bal_person.to_csv(out_dir / f"{prefix}per_person_f1.csv", index=False)
            bal_activity.to_csv(out_dir / f"{prefix}per_person_activity_f1.csv", index=False)
            bal_test = fairness.compare_two_groups(bal_person, group_col)
            base_test = tests.set_index("grouping").loc[group_col]
            print(
                f"Balanced on {group_col}: median gap {base_test['median_a'] - base_test['median_b']:+.3f} -> "
                f"{bal_test['median_a'] - bal_test['median_b']:+.3f} ({bal_test['group_a']} - {bal_test['group_b']})"
            )
            pd.DataFrame([bal_test]).to_csv(out_dir / f"{prefix}group_test.csv", index=False)
            plots.plot_person_f1_boxplot(
                bal_person, group_col, out_dir / f"{prefix}box_macro_f1.png",
                title=f"Per-person macro-F1 by {group_col}\n(training balanced on {group_col})",
            )

    print(f"Results saved to {out_dir} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
