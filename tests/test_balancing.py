"""Tests for balanced training and its comparison (#24)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from har_fairness.balanced import make_balancer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_balancing  # noqa: E402

# 2 women with 10 and 20 windows, 4 men with 15 windows each
PEOPLE = np.repeat(["P01", "P02", "P03", "P04", "P05", "P06"], [10, 20, 15, 15, 15, 15])
SEX = np.where(np.isin(PEOPLE, ["P01", "P02"]), "female", "male")
TRAIN = np.flatnonzero(PEOPLE != "P06")  # P06 is held out


def test_balance_by_windows_gives_equal_windows_and_keeps_all_persons() -> None:
    idx = make_balancer(SEX, PEOPLE, "windows", 0)(TRAIN, "P06")
    assert np.sum(SEX[idx] == "female") == np.sum(SEX[idx] == "male") == 30
    assert set(PEOPLE[idx]) == {"P01", "P02", "P03", "P04", "P05"}
    assert len(np.unique(idx)) == len(idx)


def test_balance_by_participants_gives_equal_persons_with_all_their_windows() -> None:
    idx = make_balancer(SEX, PEOPLE, "participants", 0)(TRAIN, "P06")
    chosen = set(PEOPLE[idx])
    assert {"P01", "P02"} <= chosen and len(chosen) == 4 and "P06" not in chosen
    assert all(np.sum(PEOPLE[idx] == p) == np.sum(PEOPLE == p) for p in chosen)


def test_balancer_is_reproducible_and_depends_on_the_seed() -> None:
    first, again, other = (make_balancer(SEX, PEOPLE, "windows", s)(TRAIN, "P06") for s in (0, 0, 1))
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


def test_training_size() -> None:
    meta = pd.DataFrame({"participant_id": PEOPLE, "sex": SEX})
    assert compare_balancing.training_size(meta, "sex", "unbalanced", [0]) == (75.0, 5.0)
    assert compare_balancing.training_size(meta, "sex", "windows", [0])[0] < 75


def test_compare_to_unbalanced_reports_a_smaller_gap() -> None:
    ref = pd.DataFrame({"participant_id": ["P01", "P02", "P03", "P04"], "sex": ["male", "male", "female", "female"],
                        "macro_f1": [0.80, 0.80, 0.90, 0.90]})
    new = ref.assign(macro_f1=[0.84, 0.84, 0.90, 0.90]).iloc[::-1]  # gap -0.10 -> -0.06
    row = compare_balancing.compare_to_unbalanced(new, ref, "sex")
    assert row["gap_change"] == pytest.approx(0.04)
    assert row["abs_gap_change"] == pytest.approx(-0.04)
    assert row["macro_f1_change"] == pytest.approx(0.02)
