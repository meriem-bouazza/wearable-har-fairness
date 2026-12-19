"""Tests for the influence analysis (#34) and the session coding it shares with analyze_by_group.py."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_by_group as abg  # noqa: E402
import influence_analysis as ia  # noqa: E402


def _sessions() -> pd.DataFrame:
    return pd.DataFrame({"session_id": ["S03", "S28", "S12", "S17"], "participant_id": ["P03", "P03", "P12", "P12"],
                         "scenario": ["SC01", "SC01", "SC01", "SC02"], "sensor_set": ["A", "B", "A", "B"],
                         "thigh_slipped": [False] * 4})


def _factors(sessions: pd.DataFrame) -> pd.Series:
    participants = pd.DataFrame({"participant_id": ["P03", "P12"], "sex": ["male", "female"],
                                 "handedness": ["right"] * 2, "active_days": [5, 3]})
    persons = abg.person_factors(sessions, participants, abg.make_grouping("sex", None))
    return persons.set_index("participant_id")["sensor_set"]


@pytest.mark.parametrize("with_zero_row", [True, False])
def test_sessions_without_windows_do_not_count_for_the_sensor_set(tmp_path: Path, with_zero_row: bool) -> None:
    run = pd.DataFrame({"session_id": ["S03", "S12", "S17"], "n_windows": [256, 100, 100]})
    if with_zero_row:
        run.loc[len(run)] = ["S28", 0]
    run.to_csv(tmp_path / "loso_sessions.csv", index=False)

    assert _factors(_sessions())["P03"] == "both"  # the old coding
    assert _factors(abg.sessions_with_windows(_sessions(), tmp_path)).to_dict() == {"P03": "A", "P12": "both"}


def test_all_sessions_are_kept_with_a_note_if_the_run_has_no_session_list(tmp_path: Path, capsys) -> None:
    assert len(abg.sessions_with_windows(_sessions(), tmp_path)) == 4
    assert "not found" in capsys.readouterr().out


def test_influence_gaps_leave_out_exactly_one_person() -> None:
    ids = [f"P{i:02d}" for i in range(1, 9)]
    participants = pd.DataFrame({"participant_id": ids, "sex": ["female", "male"] * 4,
                                 "active_days": [5, 5, 4, 4, 1, 1, 6, 6], "height_cm": 170, "age": 25, "handedness": "right"})
    scores = pd.DataFrame({"participant_id": ids, "macro_f1": [0.5, 0.91, 0.92, 0.90, 0.94, 0.92, 0.96, 0.95]})

    gaps = ia.influence_gaps(scores, participants).query("comparison == 'sex'").set_index("left_out")
    assert len(gaps) == 9
    assert gaps.loc["none", "mean_gap"] == pytest.approx(0.92 - 0.83)
    assert gaps.loc["P01", "mean_gap"] == pytest.approx(0.92 - 0.94)  # the low score of P01 made the mean gap positive
    assert gaps.loc["P01", ["n_first", "n_second"]].tolist() == [4, 3]


def test_conclusion_changes_lists_only_differences_from_the_full_data() -> None:
    base = {"comparison": "sex", "median_gap": -0.01, "median_ci_low": -0.04, "median_ci_high": 0.1,
            "mean_gap": 0.03, "mean_ci_low": -0.02, "mean_ci_high": 0.08}
    gaps = pd.DataFrame([{**base, "left_out": "none"}, {**base, "left_out": "P01"},
                         {**base, "left_out": "P02", "mean_gap": -0.01}])
    model = {"model": "mixed", "term": "active_days", "estimate": 0.02, "ci_low": 0.001, "ci_high": 0.04, "p_value": 0.03}
    models = pd.DataFrame([{**model, "left_out": "none"}, {**model, "left_out": "P01", "ci_low": -0.01, "p_value": 0.2},
                           {**model, "left_out": "P02"}])

    changes = ia.conclusion_changes(gaps, models)
    assert changes[["left_out", "conclusion"]].values.tolist() == [
        ["P02", "mean gap > 0"], ["P01", "CI excludes 0"], ["P01", "p < 0.05"]]
    assert not np.any(changes["all_persons"] == changes["without_person"])
