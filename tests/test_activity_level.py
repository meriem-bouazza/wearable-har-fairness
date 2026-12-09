"""Tests for the grouping by activity level (active_days threshold) and analyze_by_group.py."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from har_fairness.fairness import activity_level, add_groups, group_summary, subgroup_medians

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_by_group  # noqa: E402


def test_activity_level_threshold_is_inclusive_and_missing_stays_missing() -> None:
    days = pd.Series([7, 5, 4, 0, np.nan])

    assert activity_level(days, 5).tolist() == ["active", "active", "less_active", "less_active", None]
    assert activity_level(days, 4).tolist() == ["active", "active", "active", "less_active", None]


def test_add_groups_uses_the_same_activity_level() -> None:
    scores = pd.DataFrame({"participant_id": ["P01", "P02", "P03"], "macro_f1": [0.9, 0.8, 0.7]})
    participants = pd.DataFrame({"participant_id": ["P01", "P02", "P03"], "sex": ["female", "male", "male"],
                                 "active_days": [5, 4, np.nan]})

    merged = add_groups(scores, participants, active_threshold_days=5)

    assert merged["activity_level"].tolist() == activity_level(participants["active_days"], 5).tolist()


def test_group_summary_sign_is_active_minus_less_active() -> None:
    df = pd.DataFrame({"activity_level": ["active"] * 3 + ["less_active"] * 3,
                       "macro_f1": [0.95, 0.9, 1.0, 0.8, 0.7, 0.6]})

    table = group_summary(df, "activity_level", "active", "less_active", n_boot=500, seed=0).set_index("row")

    assert table.loc["active_minus_less_active", "median_diff"] == pytest.approx(0.25)
    assert table.loc["active_minus_less_active", "rank_biserial"] == pytest.approx(1.0)


def test_subgroup_medians_counts_every_cell() -> None:
    df = pd.DataFrame({
        "participant_id": ["P01", "P02", "P03", "P04", "P05"],
        "sex": ["female", "female", "male", "male", "male"],
        "activity_level": ["active", "less_active", "active", "active", None],
        "macro_f1": [0.9, 0.8, 0.7, 0.9, 0.5],
    })

    table = subgroup_medians(df, "sex", "activity_level").set_index(["sex", "activity_level"])

    assert table["n"].sum() == 4  # P05 has no activity level
    assert table.loc[("male", "active"), "median"] == pytest.approx(0.8)
    assert table.loc[("male", "active"), "participants"] == "P03;P04"
    assert ("male", "less_active") not in table.index


def test_make_grouping_directions_and_prefix() -> None:
    sex = analyze_by_group.make_grouping("sex", None)
    act = analyze_by_group.make_grouping("activity", 4)

    assert (sex.prefix, sex.first, sex.second) == ("sex", "male", "female")
    assert (act.prefix, act.first, act.second, act.column) == ("activity4", "active", "less_active", "activity_level")
    with pytest.raises(SystemExit):
        analyze_by_group.make_grouping("activity", None)


def test_analyze_by_group_activity_writes_prefixed_files(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    ids = [f"P{i:02d}" for i in range(1, 9)]
    active_days = [6, 5, 5, 4, 3, 2, 1, np.nan]  # P08 without active_days
    participants = pd.DataFrame({
        "participant_id": ids, "sex": ["female", "male"] * 4, "age": 22, "height_cm": 170,
        "handedness": "right", "active_days": active_days,
    })
    participants.to_csv(tmp_path / "participants.csv", index=False)
    pd.DataFrame({"participant_id": ids, "macro_f1": rng.uniform(0.8, 1.0, len(ids)),
                  "n_scored_activities": 2}).to_csv(tmp_path / "per_person_f1.csv", index=False)
    pd.DataFrame({"participant_id": np.repeat(ids, 2), "activity": ["sitting", "walking"] * len(ids),
                  "f1": rng.uniform(0.6, 1.0, 2 * len(ids))}).to_csv(tmp_path / "per_person_activity_f1.csv", index=False)

    analyze_by_group.run("activity", 5, results_dir=tmp_path, participants_path=tmp_path / "participants.csv",
                         skip_power=True)

    summary = pd.read_csv(tmp_path / "activity5_summary.csv").set_index("row")
    assert summary.loc["active", "n"] == 3 and summary.loc["less_active", "n"] == 4  # P08 left out
    assert "active_minus_less_active" in summary.index
    gaps = pd.read_csv(tmp_path / "activity5_activity_gap.csv")
    assert "delta_f1_active_minus_less_active" in gaps.columns
    assert pd.read_csv(tmp_path / "activity5_subgroups.csv")["n"].sum() == 7
    crosstab = pd.read_csv(tmp_path / "activity5_sex_crosstab.csv")
    assert crosstab["threshold"].unique().tolist() == ["active_days >= 5"]
    for name in ("activity5_boxplot.png", "activity5_activity_gap.png"):
        assert (tmp_path / name).is_file()
    assert not list(tmp_path.glob("sex_*"))
