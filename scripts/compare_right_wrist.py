"""Does the missing right wrist explain the drinking errors? (#16)

Runs LOSO twice on the same windows of the persons that have right_wrist data:
once with all four joints and once without the right_wrist features (3 joints, as in
the main model). Both runs use the same seeds as config.yaml. Reports drinking F1 and
recall, drinking <-> sitting confusion, per-person macro-F1 and drinking recall by
handedness.

    uv run python scripts/compare_right_wrist.py
    uv run python scripts/compare_right_wrist.py --exclude P02 P03 P04 --out results/right_wrist
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from har_fairness.config import load_config  # noqa: E402
from har_fairness.features import extract_features  # noqa: E402
from har_fairness.load_data import load_all_recordings, load_participants  # noqa: E402
from har_fairness.train_eval import confusion_counts, run_loso  # noqa: E402
from har_fairness.windowing import window_recordings  # noqa: E402

ALL_JOINTS = ["left_wrist", "right_wrist", "torso", "right_thigh"]


def summarise(name, y, groups, preds_per_seed, per_person_per_seed, labels):
    """One row of overall numbers plus per-person drinking recall for one joint set."""
    conf = sum(confusion_counts(y, p, labels) for p in preds_per_seed) / len(preds_per_seed)
    drink_f1 = np.mean([f1_score(y, p, labels=["drinking"], average="macro", zero_division=0) for p in preds_per_seed])
    drink_rec = np.mean([recall_score(y, p, labels=["drinking"], average="macro", zero_division=0) for p in preds_per_seed])
    macro = pd.concat(per_person_per_seed).groupby("participant_id")["macro_f1"].mean()
    n_drink = conf.loc["drinking"].sum()
    n_sit = conf.loc["sitting"].sum()
    row = {
        "model": name,
        "n_persons": len(macro),
        "n_windows": len(y),
        "macro_f1_mean": macro.mean(),
        "macro_f1_median": macro.median(),
        "drinking_f1": drink_f1,
        "drinking_recall": drink_rec,
        "drinking_windows": int(n_drink),
        "drinking_as_sitting_share": conf.loc["drinking", "sitting"] / n_drink,
        "sitting_as_drinking_share": conf.loc["sitting", "drinking"] / n_sit,
    }
    is_drink = y == "drinking"
    person_recall = pd.DataFrame({
        "participant_id": groups[is_drink],
        "hit": np.mean([p[is_drink] == "drinking" for p in preds_per_seed], axis=0),
    }).groupby("participant_id")["hit"].agg(drinking_recall="mean", drinking_windows="size")
    person_recall["macro_f1"] = macro
    person_recall["model"] = name
    return row, person_recall.reset_index(), conf


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exclude", nargs="+", default=["P02", "P03", "P04"],
                        help="participants left out (default: test person P02 and P03, P04 without right_wrist)")
    parser.add_argument("--out", default=None, help="output folder (default: <results_dir>/right_wrist)")
    args = parser.parse_args()

    cfg = load_config()
    cfg["excluded_participants"] = args.exclude
    cfg["joints"] = ALL_JOINTS
    out = Path(args.out or Path(cfg["results_dir"]) / "right_wrist")
    out.mkdir(parents=True, exist_ok=True)

    recordings = load_all_recordings(cfg)
    windows, meta, channels = window_recordings(recordings, cfg)
    X = extract_features(windows, channels, cfg["sampling_rate_hz"], norm_only_joints=cfg.get("norm_only_joints") or [])
    y = meta["label"].to_numpy()
    groups = meta["participant_id"].to_numpy()
    labels = sorted(set(y))
    little = cfg.get("macro_f1_excluded_activities") or []
    score_labels = sorted(set(y) - set(little))
    print(f"{len(np.unique(groups))} persons, {len(y)} windows, {X.shape[1]} features (4 joints); seeds {cfg['seeds']}")

    feature_sets = {
        "3 joints (no right_wrist)": [c for c in X.columns if not c.startswith("right_wrist_")],
        "4 joints": list(X.columns),
    }
    rows, persons, confs = [], [], {}
    for name, cols in feature_sets.items():
        preds, per_person = [], []
        for seed in cfg["seeds"]:
            pp, _, p = run_loso(X[cols], y, groups, n_estimators=cfg["n_estimators"], random_state=seed,
                                score_labels=score_labels)
            preds.append(p)
            per_person.append(pp)
        row, person, conf = summarise(name, y, groups, preds, per_person, labels)
        rows.append(row)
        persons.append(person)
        confs[name] = conf
        print(f"{name}: {len(cols)} features, drinking F1 {row['drinking_f1']:.3f}, recall {row['drinking_recall']:.3f}")

    summary = pd.DataFrame(rows)
    participants = load_participants(cfg["metadata_path"])[["participant_id", "handedness"]]
    per_person = pd.concat(persons).merge(participants, on="participant_id", how="left")
    by_hand = (per_person.groupby(["model", "handedness"])
               .agg(n_persons=("participant_id", "nunique"), drinking_windows=("drinking_windows", "sum"),
                    drinking_recall_mean=("drinking_recall", "mean"),
                    drinking_recall_median=("drinking_recall", "median"))
               .reset_index())

    summary.to_csv(out / "summary.csv", index=False)
    per_person.to_csv(out / "per_person.csv", index=False)
    by_hand.to_csv(out / "drinking_recall_by_handedness.csv", index=False)
    for name, conf in confs.items():
        conf.to_csv(out / f"confusion_{'4' if name.startswith('4') else '3'}_joints.csv")

    with pd.option_context("display.width", 200, "display.precision", 3):
        print("\n" + summary.to_string(index=False))
        print("\nDrinking recall by handedness (mean over persons):")
        print(by_hand.to_string(index=False))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
