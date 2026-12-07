"""Tests for norm-only features and the explicit activity list of the per-person macro-F1."""

import numpy as np
import pandas as pd

from har_fairness.features import extract_features
from har_fairness.train_eval import (
    confusion_counts, most_confused_pairs, overall_class_f1, person_scores, run_over_seeds,
)

CHANNELS = [f"{joint}_{sensor}_{axis}_{unit}" for joint in ("torso", "right_thigh")
            for sensor, unit in (("acc", "g"), ("gyro", "dps")) for axis in "xyz"]


def test_norm_only_joint_keeps_only_magnitude_features() -> None:
    windows = np.random.default_rng(0).normal(size=(3, 20, len(CHANNELS)))

    features = extract_features(windows, CHANNELS, 10.0, norm_only_joints=["right_thigh"])
    thigh_channels = {c.split("__")[0] for c in features.columns if c.startswith("right_thigh_")}
    torso_channels = {c.split("__")[0] for c in features.columns if c.startswith("torso_")}

    assert thigh_channels == {"right_thigh_acc_mag_g", "right_thigh_gyro_mag_dps"}
    assert len(torso_channels) == 8  # 2 sensors x (3 axes + magnitude)


def test_norm_only_features_do_not_change_when_the_sensor_is_rotated() -> None:
    rng = np.random.default_rng(1)
    windows = rng.normal(size=(2, 20, len(CHANNELS)))
    rotated = windows.copy()
    rotated[:, :, 6:9] = windows[:, :, [7, 6, 8]] * [1, -1, 1]  # thigh acc: 90 degrees about z
    rotated[:, :, 9:12] = windows[:, :, [10, 9, 11]] * [1, -1, 1]  # thigh gyro: same rotation

    a = extract_features(windows, CHANNELS, 10.0, norm_only_joints=["right_thigh"])
    b = extract_features(rotated, CHANNELS, 10.0, norm_only_joints=["right_thigh"])

    thigh = [c for c in a.columns if c.startswith("right_thigh_")]
    np.testing.assert_allclose(a[thigh], b[thigh])


def test_person_macro_f1_uses_only_the_scored_activities() -> None:
    y_true = np.array(["walking", "walking", "sitting", "sitting", "drinking"], dtype=object)
    y_pred = np.array(["walking", "walking", "sitting", "sitting", "sitting"], dtype=object)

    person, activities = person_scores("P01", y_true, y_pred, score_labels=["sitting", "walking"])

    # walking F1 = 1; sitting: precision 2/3, recall 1 -> F1 0.8. drinking (F1 0) is not averaged.
    np.testing.assert_allclose(person["macro_f1"], (1.0 + 0.8) / 2)
    assert {a["activity"] for a in activities} == {"sitting", "walking"}


def test_overall_class_f1_marks_little_data() -> None:
    y = np.array(["walking", "drinking", "drinking"], dtype=object)

    table = overall_class_f1(y, y, little_data=["drinking"])

    assert dict(zip(table["activity"], table["note"])) == {"drinking": "little data", "walking": ""}
    assert dict(zip(table["activity"], table["support"])) == {"drinking": 2, "walking": 1}


def test_person_macro_f1_uses_only_activities_present_for_that_person() -> None:
    # stairs_up is a scored activity, but this person has no stairs_up windows left.
    y_true = np.array(["walking", "walking", "sitting", "sitting"], dtype=object)
    y_pred = np.array(["walking", "stairs_up", "sitting", "sitting"], dtype=object)

    person, activities = person_scores("P06", y_true, y_pred, score_labels=["sitting", "stairs_up", "walking"])

    # walking: precision 1, recall 1/2 -> 2/3; sitting: 1. stairs_up is not averaged as a 0.
    np.testing.assert_allclose(person["macro_f1"], (2 / 3 + 1.0) / 2)
    assert person["n_scored_activities"] == 2
    assert person["missing_activities"] == "stairs_up"
    assert {a["activity"] for a in activities} == {"sitting", "walking"}


def test_run_over_seeds_averages_per_person() -> None:
    y = np.array(["walking", "sitting"], dtype=object)

    def run_one(seed: int):
        person = pd.DataFrame([{"participant_id": "P01", "macro_f1": 0.8 + 0.1 * seed, "accuracy": 1.0,
                                "n_windows": 2, "n_scored_activities": 2, "missing_activities": ""}])
        activity = pd.DataFrame([{"participant_id": "P01", "activity": "walking", "f1": 0.5 + 0.1 * seed,
                                  "support": 1}])
        return person, activity, y

    out = run_over_seeds(run_one, [0, 1, 2], y)

    np.testing.assert_allclose(out["per_person"]["macro_f1"], 0.9)
    np.testing.assert_allclose(out["per_person"]["macro_f1_sd_seeds"], 0.1)
    np.testing.assert_allclose(out["per_activity"]["f1"], 0.6)
    assert len(out["per_seed_person"]) == 3


def test_confusion_counts_and_most_confused_pairs() -> None:
    y_true = np.array(["a", "a", "a", "a", "b", "b", "c"])
    y_pred = np.array(["a", "a", "b", "c", "b", "a", "c"])
    confusion = confusion_counts(y_true, y_pred, ["a", "b", "c"])
    assert confusion.loc["a"].tolist() == [2, 1, 1]
    assert confusion.to_numpy().sum() == len(y_true)
    pairs = most_confused_pairs(confusion)
    # b -> a is 1 of 2 b windows (50 %), larger than a -> b and a -> c (1 of 4 each)
    assert (pairs.iloc[0]["true"], pairs.iloc[0]["predicted"]) == ("b", "a")
    assert pairs.iloc[0]["share_of_true"] == 0.5
    assert len(pairs) == 3


def test_run_over_seeds_confusion_is_mean_over_seeds() -> None:
    y = np.array(["a", "a", "b", "b"])
    preds = {0: np.array(["a", "b", "b", "b"]), 1: np.array(["a", "a", "b", "b"])}

    def run_one(seed):
        person = pd.DataFrame([{"participant_id": "P01", "macro_f1": 0.5, "accuracy": 0.5, "n_windows": 4,
                                "n_scored_activities": 2, "missing_activities": ""}])
        activity = pd.DataFrame([{"participant_id": "P01", "activity": "a", "f1": 0.5, "support": 2}])
        return person, activity, preds[seed]

    confusion = run_over_seeds(run_one, [0, 1], y)["confusion"]
    assert confusion.loc["a", "b"] == 0.5
    assert confusion.loc["a", "a"] == 1.5
