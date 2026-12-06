"""Tests for participant ID normalisation (P1 -> P01) in raw trial IDs and participants.csv."""

from pathlib import Path

import pytest

from har_fairness.load_data import load_participants, normalize_participant_id, parse_trial_id

HEADER = "participant_id,sex,age,height_cm,handedness,active_days\n"


@pytest.mark.parametrize("raw", ["P1", "p1", "1", 1, " P01 ", "P001", "P01"])
def test_normalize_participant_id(raw: str | int) -> None:
    assert normalize_participant_id(raw) == "P01"


def test_normalize_keeps_large_numbers_and_rejects_garbage() -> None:
    assert normalize_participant_id("P123") == "P123"
    for bad in ["", "Test", "P", "S01", "P1a"]:
        with pytest.raises(ValueError):
            normalize_participant_id(bad)


def test_parse_trial_id_normalises_participant() -> None:
    assert parse_trial_id("20261117_P3_S03_SC01")["participant"] == "P03"
    assert parse_trial_id("20261117_P03_S03_SC01") == {
        "date": "20261117", "participant": "P03", "session": "S03", "scenario": "SC01",
    }


def test_load_participants_normalises_ids(tmp_path: Path) -> None:
    csv = tmp_path / "participants.csv"
    csv.write_text(HEADER + "P1,Female,22,165,right,5\n12,male,24,182,right,\n", encoding="utf-8")

    df = load_participants(csv)

    assert list(df["participant_id"]) == ["P01", "P12"]
    assert list(df["sex"]) == ["female", "male"]


def test_load_participants_rejects_duplicates_after_normalisation(tmp_path: Path) -> None:
    csv = tmp_path / "participants.csv"
    csv.write_text(HEADER + "P1,female,22,165,right,5\nP01,male,24,182,right,2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate"):
        load_participants(csv)
