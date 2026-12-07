"""Tests for the equivalence check, the power simulations and the confounder tables."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from har_fairness.fairness import confounder_crosstabs, person_level_factors
from har_fairness.load_data import load_sessions
from har_fairness.power import (
    centered_residuals,
    equivalence_check,
    expected_rank_biserial,
    minimal_detectable_effect,
    simulate_equivalence_power,
    simulate_mw_power,
)

RNG = np.random.default_rng(0)
A = 0.92 + RNG.normal(0, 0.01, 40)
B = 0.92 + RNG.normal(0, 0.01, 40)


def test_equivalence_inside_and_outside_the_margin() -> None:
    inside = equivalence_check(A, B, margin=0.03, n_boot=2000, seed=1).set_index("statistic")
    outside = equivalence_check(A + 0.05, B, margin=0.03, n_boot=2000, seed=1).set_index("statistic")

    assert inside.loc["both", "result"] == "equivalent"
    assert outside.loc["median_diff", "result"] == "not shown"
    assert outside.loc["both", "result"] == "not shown"


def test_equivalence_bounds_are_strict() -> None:
    # Constant groups: every bootstrap difference is exactly 0.03, so the CI touches the margin.
    table = equivalence_check(np.full(5, 0.93), np.full(5, 0.90), margin=0.03, n_boot=200, seed=0)
    assert np.allclose(table.loc[0, ["ci_low", "ci_high"]].astype(float), 0.03)
    assert (table["result"] == "not shown").all()


def test_mw_power_is_reproducible_and_holds_alpha_at_zero_shift() -> None:
    residuals = centered_residuals(A[:11], B[:9])
    first = simulate_mw_power(residuals, 11, 9, np.array([0.0, 0.02]), n_sim=800, seed=3)
    second = simulate_mw_power(residuals, 11, 9, np.array([0.0, 0.02]), n_sim=800, seed=3)

    pd.testing.assert_frame_equal(first, second)
    assert first.loc[0, "power"] == pytest.approx(0.05, abs=0.03)  # type I error
    assert first.loc[1, "power"] > first.loc[0, "power"]


def test_minimal_detectable_effect_picks_first_shift_reaching_target() -> None:
    curve = pd.DataFrame({"delta": [0.0, 0.01, 0.02, 0.03], "power": [0.05, 0.5, 0.81, 0.9]})
    assert minimal_detectable_effect(curve, 0.8)["delta"] == 0.02
    assert minimal_detectable_effect(curve, 0.95) is None


def test_expected_rank_biserial() -> None:
    residuals = np.array([0.0, 0.1, 0.2])
    assert expected_rank_biserial(residuals, 0.0) == pytest.approx(0.0)
    assert expected_rank_biserial(residuals, 1.0) == pytest.approx(1.0)


def test_equivalence_power_is_reproducible_and_grows_with_n() -> None:
    residuals = centered_residuals(A, B)
    small = simulate_equivalence_power(residuals, 5, margin=0.01, n_sim=60, n_boot=200, seed=2)
    again = simulate_equivalence_power(residuals, 5, margin=0.01, n_sim=60, n_boot=200, seed=2)
    large = simulate_equivalence_power(residuals, 60, margin=0.01, n_sim=60, n_boot=200, seed=2)

    assert small == again
    assert large["power_both"] > small["power_both"]
    assert large["power_both"] <= min(large["power_median"], large["power_mean"])


def test_person_level_factors_mark_differing_sessions_as_both(tmp_path: Path) -> None:
    csv = tmp_path / "sessions.csv"
    csv.write_text(
        "session_id,participant_id,scenario,sensor_set,thigh_slipped\n"
        "S12,P12,SC01,A,false\nS17,P12,SC02,B,false\nS03,P3,SC01,A,TRUE\n", encoding="utf-8")
    sessions = load_sessions(csv)

    persons = person_level_factors(sessions, ["scenario", "sensor_set", "thigh_slipped"]).set_index("participant_id")

    assert persons.loc["P12", ["scenario", "sensor_set", "thigh_slipped", "n_sessions"]].tolist() == ["both", "both", "false", 2]
    assert persons.loc["P03", "thigh_slipped"] == "true"


def test_confounder_crosstabs_count_persons() -> None:
    persons = pd.DataFrame({"sex": ["female", "male", "male"], "scenario": ["SC01", "both", "SC01"]})
    table = confounder_crosstabs(persons, ["scenario"]).set_index("level")

    assert table.loc["SC01", ["female", "male", "total"]].tolist() == [1, 1, 2]
    assert table.loc["both", "male"] == 1
    assert table["total"].sum() == 3
