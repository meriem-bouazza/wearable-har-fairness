"""Do accuracy and group gaps depend on the model? (#28)

Runs LOSO for every model in har_fairness.models on the same windows and features
(StandardScaler fitted on each training fold) and compares the groups by sex and activity
level for each model with analyze_by_group.py. Random forest and HistGradientBoosting run
once per seed of config.yaml; the other models are deterministic and run once.

Writes into results/model_comparison/ (or --run-name):
    model_comparison.csv      one row per model: mean per-person macro-F1 with 95 % bootstrap CI,
                              drinking F1 (pooled), runtime of one LOSO run, median gap by sex
                              (men - women) and activity level (active - less active) with CI
    model_vs_reference.csv    paired differences to the random forest (same persons): mean macro-F1
                              and change of both group gaps, with 95 % bootstrap CIs
    model_comparison.png      macro-F1 and both gaps per model with CIs
    <model>/                  per_person_f1.csv, per_person_activity_f1.csv, overall_class_f1.csv,
                              confusion_matrix.csv and the outputs of analyze_by_group.py
                              (its printed tables are in group_analysis.txt)

Usage:
    uv run python scripts/compare_models.py
    uv run python scripts/compare_models.py --models random_forest svm_rbf --run-name model_test
    uv run python scripts/compare_models.py --synthetic    # fake data, tests the script only
"""

import argparse
import contextlib
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # only write image files, never open windows

import analyze_by_group  # noqa: E402  (same folder)
import pandas as pd  # noqa: E402

from har_fairness import fairness, plots  # noqa: E402
from har_fairness.config import load_config  # noqa: E402
from har_fairness.features import extract_features  # noqa: E402
from har_fairness.load_data import load_all_recordings, load_participants, make_synthetic_dataset  # noqa: E402
from har_fairness.models import MODELS, REFERENCE_MODEL  # noqa: E402
from har_fairness.train_eval import run_loso, run_over_seeds  # noqa: E402
from har_fairness.windowing import window_recordings  # noqa: E402

N_BOOT = analyze_by_group.BOOTSTRAP_REPS
BOOT_SEED = analyze_by_group.BOOTSTRAP_SEED
GAP_NAMES = {"sex": "gap_sex", "activity_level": "gap_activity"}


def run_model(name: str, X: pd.DataFrame, y, groups, cfg: dict, score_labels: list[str],
              little_data: list[str], out_dir: Path) -> dict:
    """LOSO for one model; saves the scores and returns the accuracy part of its table row."""
    spec = MODELS[name]
    seeds = list(cfg["seeds"]) if spec.uses_seeds else [cfg["seeds"][0]]
    seconds = []

    def run_one(seed: int):
        t0 = time.perf_counter()
        result = run_loso(X, y, groups, score_labels=score_labels,
                          model_fn=lambda: spec.pipeline(seed, cfg["n_estimators"]))
        seconds.append(time.perf_counter() - t0)
        return result

    runs = run_over_seeds(run_one, seeds, y, little_data)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs["per_person"].to_csv(out_dir / "per_person_f1.csv", index=False)
    runs["per_activity"].to_csv(out_dir / "per_person_activity_f1.csv", index=False)
    runs["class_f1"].to_csv(out_dir / "overall_class_f1.csv", index=False)
    runs["confusion"].to_csv(out_dir / "confusion_matrix.csv")

    f1 = runs["per_person"]["macro_f1"]
    low, high = fairness.bootstrap_mean(f1, n_boot=N_BOOT, seed=BOOT_SEED)
    row = {"model": name, "label": spec.label, "n_persons": len(f1), "n_windows": len(y), "n_runs": len(seeds),
           "macro_f1_mean": f1.mean(), "macro_f1_ci_low": low, "macro_f1_ci_high": high,
           "macro_f1_median": f1.median(), "macro_f1_sd_across_persons": f1.std(),
           "sd_across_seeds_mean": runs["per_person"]["macro_f1_sd_seeds"].mean()}
    pooled = runs["class_f1"].set_index("activity")["f1"]
    for activity in little_data:
        row[f"{activity}_f1"] = pooled.get(activity)
    row["seconds_per_loso_run"] = sum(seconds) / len(seconds)
    return row


def group_gaps(out_dir: Path, participants_path: Path, sessions_path: Path | None, threshold: int,
               config: Path | None) -> dict:
    """Run analyze_by_group.py for sex and activity level; returns median gaps with CIs."""
    row = {}
    with open(out_dir / "group_analysis.txt", "w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
        for group, limit in (("sex", None), ("activity", threshold)):
            analyze_by_group.run(group, limit, config=config, results_dir=out_dir, skip_power=True,
                                 participants_path=participants_path, sessions_path=sessions_path)
    for group, limit in (("sex", None), ("activity", threshold)):
        g = analyze_by_group.make_grouping(group, limit)
        summary = pd.read_csv(out_dir / f"{g.prefix}_summary.csv").set_index("row")
        comp = summary.loc[f"{g.first}_minus_{g.second}"]
        key = GAP_NAMES[g.column]
        row.update({f"n_{g.first}": int(summary.loc[g.first, "n"]), f"n_{g.second}": int(summary.loc[g.second, "n"]),
                    key: comp["median_diff"], f"{key}_ci_low": comp["median_diff_ci_low"],
                    f"{key}_ci_high": comp["median_diff_ci_high"], f"{key}_rank_biserial": comp["rank_biserial"],
                    f"{key}_p_value": comp["p_value"]})
    return row


def compare_to_reference(scores: dict[str, pd.DataFrame], reference: str = REFERENCE_MODEL) -> pd.DataFrame:
    """Paired differences of every model to the reference model (model - reference).

    ``scores`` holds one table per model with participant_id, macro_f1, sex and activity_level.
    """
    ref = scores[reference].set_index("participant_id").sort_index()
    rows = []
    for name, table in scores.items():
        if name == reference:
            continue
        new = table.set_index("participant_id").sort_index()
        if not new.index.equals(ref.index):
            raise ValueError(f"{name} and {reference} were not scored on the same persons")
        diff = new["macro_f1"] - ref["macro_f1"]
        low, high = fairness.bootstrap_mean(diff, n_boot=N_BOOT, seed=BOOT_SEED)
        row = {"model": name, "reference": reference, "n_persons": len(diff), "macro_f1_diff": diff.mean(),
               "macro_f1_diff_ci_low": low, "macro_f1_diff_ci_high": high}
        for column, key in GAP_NAMES.items():
            first, second = fairness.GROUP_ORDER[column]
            a, b = ref[column] == first, ref[column] == second
            change = fairness.paired_gap_change(new.loc[a, "macro_f1"], new.loc[b, "macro_f1"],
                                                ref.loc[a, "macro_f1"], ref.loc[b, "macro_f1"],
                                                n_boot=N_BOOT, seed=BOOT_SEED)
            row.update({f"{key}_change": change["gap_change"], f"{key}_change_ci_low": change["ci_low"],
                        f"{key}_change_ci_high": change["ci_high"]})
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None, help="path to config.yaml")
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS), help="models to run")
    parser.add_argument("--run-name", default=None, help="results subfolder (default: model_comparison)")
    parser.add_argument("--synthetic", action="store_true", help="use synthetic data (tests the script only)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    default_name = "model_comparison_synthetic" if args.synthetic else "model_comparison"
    out = Path(cfg["results_dir"]) / (args.run_name or default_name)
    out.mkdir(parents=True, exist_ok=True)
    threshold = cfg["active_threshold_days"]

    if args.synthetic:
        recordings, participants = make_synthetic_dataset(cfg)
        participants_path = out / "synthetic_participants.csv"
        participants.to_csv(participants_path, index=False)
        sessions_path = out / "no_sessions.csv"  # does not exist: skip the confounder tables
    else:
        participants_path, sessions_path = cfg["metadata_path"], None
        participants = load_participants(participants_path)
        recordings = load_all_recordings(cfg)

    windows, meta, channels = window_recordings(recordings, cfg)
    X = extract_features(windows, channels, cfg["sampling_rate_hz"], norm_only_joints=cfg.get("norm_only_joints") or [])
    y = meta["label"].to_numpy()
    groups = meta["participant_id"].to_numpy()
    little_data = list(cfg.get("macro_f1_excluded_activities") or [])
    score_labels = sorted(set(y) - set(little_data))
    print(f"{len(set(groups))} persons, {len(y)} windows, {X.shape[1]} features; seeds {cfg['seeds']}")

    rows, scores = [], {}
    for name in args.models:
        row = run_model(name, X, y, groups, cfg, score_labels, little_data, out / name)
        row.update(group_gaps(out / name, participants_path, sessions_path, threshold, args.config))
        rows.append(row)
        per_person = pd.read_csv(out / name / "per_person_f1.csv", dtype={"participant_id": str})
        scores[name] = fairness.add_groups(per_person, participants, threshold)
        print(f"{row['label']}: macro-F1 {row['macro_f1_mean']:.3f}, gap by sex {row['gap_sex']:+.3f}, "
              f"by activity level {row['gap_activity']:+.3f}, {row['seconds_per_loso_run']:.1f} s per LOSO run "
              f"({row['n_runs']} runs)", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(out / "model_comparison.csv", index=False)
    n = table.iloc[0]
    plots.plot_model_comparison(
        table,
        [{"value": "macro_f1_mean", "low": "macro_f1_ci_low", "high": "macro_f1_ci_high",
          "title": "Accuracy", "xlabel": "Mean macro-F1 per person"},
         {"value": "gap_sex", "low": "gap_sex_ci_low", "high": "gap_sex_ci_high", "zero": "yes",
          "title": "Gap by sex", "xlabel": "Median macro-F1, men − women"},
         {"value": "gap_activity", "low": "gap_activity_ci_low", "high": "gap_activity_ci_high", "zero": "yes",
          "title": "Gap by activity level", "xlabel": "Median macro-F1, active − less active"}],
        out / "model_comparison.png",
        note=f"{'SYNTHETIC DATA. ' if args.synthetic else ''}Lines: 95 % bootstrap CIs over persons. "
             f"{n['n_female']} women, {n['n_male']} men; {n['n_active']} active (active_days ≥ {threshold}), "
             f"{n['n_less_active']} less active. Macro-F1 over {len(score_labels)} activities, LOSO.",
    )
    with pd.option_context("display.width", 200, "display.max_columns", 40, "display.float_format", "{:.3f}".format):
        print("\n" + table.drop(columns=["model"]).T.to_string(header=False))
        if REFERENCE_MODEL in scores and len(scores) > 1:
            paired = compare_to_reference(scores)
            paired.to_csv(out / "model_vs_reference.csv", index=False)
            print(f"\nPaired differences to {REFERENCE_MODEL} (95 % CI):")
            print(paired.drop(columns=["reference", "n_persons"]).set_index("model").T.to_string())
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
