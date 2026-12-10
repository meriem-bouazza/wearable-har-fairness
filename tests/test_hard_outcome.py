"""Tests for the second outcome (macro-F1 over the harder activities) and --outcome."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from har_fairness.fairness import describe_scores, subset_macro_f1

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_by_group  # noqa: E402

HARD = analyze_by_group.HARD_ACTIVITIES


def test_hard_activities_match_the_decision() -> None:
    assert HARD == ("sitting", "stairs_up", "stairs_down", "walking")


def test_subset_macro_f1_is_the_mean_over_the_listed_activities() -> None:
    pa = pd.DataFrame({
        "participant_id": ["P01"] * 5,
        "activity": ["sitting", "stairs_up", "stairs_down", "walking", "running"],
        "f1": [0.6, 0.8, 0.9, 1.0, 0.0],  # running is not part of the subset
    })

    table = subset_macro_f1(pa, HARD).set_index("participant_id")

    assert table.loc["P01", "macro_f1"] == pytest.approx(0.825)
    assert table.loc["P01", "n_scored_activities"] == 4
    assert table.loc["P01", "missing_activities"] == ""


def test_subset_macro_f1_mean_of_seed_means_equals_mean_over_seeds() -> None:
    # Per-seed F1 for two activities; the stored F1 is the mean over seeds.
    seeds = pd.DataFrame({"sitting": [0.6, 0.8, 0.7], "walking": [1.0, 0.9, 0.95]})
    stored = pd.DataFrame({"participant_id": "P01", "activity": ["sitting", "walking"], "f1": seeds.mean().to_numpy()})

    table = subset_macro_f1(stored, ["sitting", "walking"])

    assert table.loc[0, "macro_f1"] == pytest.approx(seeds.mean(axis=1).mean())


def test_subset_macro_f1_missing_activity_is_not_zero_and_warns(capsys: pytest.CaptureFixture) -> None:
    pa = pd.DataFrame({
        "participant_id": ["P01"] * 3 + ["P02"] * 4 + ["P03"],
        "activity": ["sitting", "stairs_up", "walking", "sitting", "stairs_up", "stairs_down", "walking", "running"],
        "f1": [0.6, 0.9, 0.9, 0.5, 0.5, 0.5, 0.5, 1.0],
    })

    table = subset_macro_f1(pa, HARD).set_index("participant_id")
    out = capsys.readouterr().out

    assert table.loc["P01", "macro_f1"] == pytest.approx(0.8)  # mean over 3, not (0.6 + 0.9 + 0.9 + 0) / 4
    assert table.loc["P01", "n_scored_activities"] == 3
    assert table.loc["P01", "missing_activities"] == "stairs_down"
    assert "P03" not in table.index  # none of the hard activities
    assert "P01 has no windows for stairs_down" in out and "P03" in out


def test_describe_scores() -> None:
    stats = describe_scores(pd.Series([0.8, 0.9, 1.0, np.nan]))

    assert stats["n"] == 3 and stats["median"] == pytest.approx(0.9)
    assert stats["sd"] == pytest.approx(0.1) and stats["min"] == 0.8 and stats["max"] == 1.0


def _fake_results(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    ids = [f"P{i:02d}" for i in range(1, 9)]
    pd.DataFrame({
        "participant_id": ids, "sex": ["female", "male"] * 4, "age": 22, "height_cm": 170,
        "handedness": "right", "active_days": [6, 5, 5, 4, 3, 2, 1, 0],
    }).to_csv(tmp_path / "participants.csv", index=False)
    activities = ["running", "sitting", "stairs_down", "stairs_up", "walking"]
    pa = pd.DataFrame({"participant_id": np.repeat(ids, len(activities)), "activity": activities * len(ids),
                       "f1": rng.uniform(0.5, 1.0, len(ids) * len(activities))})
    pa = pa[~((pa["participant_id"] == "P02") & (pa["activity"] == "stairs_down"))]  # one missing activity
    pa.to_csv(tmp_path / "per_person_activity_f1.csv", index=False)
    main = pa[pa["activity"] != "drinking"].groupby("participant_id")["f1"].mean()
    pd.DataFrame({"participant_id": main.index, "macro_f1": main.to_numpy(), "macro_f1_sd_seeds": 0.01,
                  "n_scored_activities": 5}).to_csv(tmp_path / "per_person_f1.csv", index=False)


def test_outcome_hard_writes_prefixed_files_and_uses_the_hard_score(tmp_path: Path) -> None:
    _fake_results(tmp_path)

    analyze_by_group.run("sex", None, results_dir=tmp_path, participants_path=tmp_path / "participants.csv",
                         skip_power=True, outcome="hard")

    hard = pd.read_csv(tmp_path / "hard_per_person_f1.csv").set_index("participant_id")
    assert hard.loc["P02", "n_hard_activities"] == 3 and hard.loc["P02", "missing_hard_activities"] == "stairs_down"
    summary = pd.read_csv(tmp_path / "hard_sex_summary.csv").set_index("row")
    women = hard.loc[["P01", "P03", "P05", "P07"], "macro_f1_hard"]
    assert summary.loc["female", "median"] == pytest.approx(women.median())
    stats = pd.read_csv(tmp_path / "hard_outcome_summary.csv")
    assert stats["n"].tolist() == [8, 8]
    assert (tmp_path / "hard_sex_boxplot.png").is_file()
    # Not repeated for the second outcome, and no main-outcome file is touched
    assert not list(tmp_path.glob("hard_sex_activity_gap*")) and not list(tmp_path.glob("sex_*"))


def test_outcome_main_is_the_default_and_unchanged(tmp_path: Path) -> None:
    _fake_results(tmp_path)

    analyze_by_group.main(["--group", "activity", "--threshold", "5", "--results-dir", str(tmp_path),
                           "--participants", str(tmp_path / "participants.csv"), "--skip-power"])

    summary = pd.read_csv(tmp_path / "activity5_summary.csv").set_index("row")
    main = pd.read_csv(tmp_path / "per_person_f1.csv").set_index("participant_id")["macro_f1"]
    assert summary.loc["active", "median"] == pytest.approx(main.loc[["P01", "P02", "P03"]].median())
    assert not list(tmp_path.glob("hard_*"))
    with pytest.raises(SystemExit):
        analyze_by_group.run("sex", outcome="other")
