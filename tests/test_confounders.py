"""Tests for sub-question 2 (#23): data preparation and model calls of analyze_confounders.py."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_confounders as ac  # noqa: E402

ACTIVITIES = ["jumping_jacks", "running", "sitting", "squats", "stairs_down", "stairs_up", "walking", "wash_hands"]


def _sessions(rows: list[tuple[str, str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["session_id", "participant_id", "scenario", "sensor_set"]).assign(
        thigh_slipped=False)


def _synthetic(n: int = 20, sex_effect: float = 0.0, seed: int = 0):
    """Persons with metadata, one session each (P01 has two), per-activity F1 and per-person results."""
    rng = np.random.default_rng(seed)
    pids = [f"P{i:02d}" for i in range(1, n + 1)]
    sex = ["male" if i % 2 else "female" for i in range(n)]
    participants = pd.DataFrame({
        "participant_id": pids, "sex": sex,
        "height_cm": [165 + 10 * (s == "male") + int(rng.integers(-6, 7)) for s in sex],
        "active_days": rng.integers(1, 7, n), "age": 22, "handedness": "right",
    })
    rows = [(f"S{i + 1:02d}", pid, "SC01" if i % 3 else "SC02", "A" if i % 4 else "B") for i, pid in enumerate(pids)]
    rows.append(("S99", "P01", "SC01", "A"))  # P01: S01 is SC02 + B, so P01 is "both" in both
    sessions = _sessions(rows)
    person_effect = rng.normal(0, 0.02, n)
    act_effect = dict(zip(ACTIVITIES, rng.normal(0, 0.05, len(ACTIVITIES))))
    pa = pd.DataFrame([
        {"participant_id": pid, "activity": a,
         "f1": 0.85 + act_effect[a] + sex_effect * (s == "male") + person_effect[i] + rng.normal(0, 0.03)}
        for i, (pid, s) in enumerate(zip(pids, sex)) for a in ACTIVITIES
    ])
    pa = pd.concat([pa, pd.DataFrame({"participant_id": pids, "activity": "drinking", "f1": 0.5})], ignore_index=True)
    per_person = (pa[pa["activity"] != "drinking"].groupby("participant_id")["f1"].mean().rename("macro_f1")
                  .reset_index().assign(n_windows=100))
    return participants, sessions, pa, per_person


def test_sessions_in_run_takes_the_sessions_of_the_loso_run() -> None:
    sessions = _sessions([("S03", "P03", "SC01", "A"), ("S28", "P03", "SC01", "B"), ("S29", "P17", "SC02", "B"),
                          ("S19", "P17", "SC01", "A")])
    per_person = pd.DataFrame({"participant_id": ["P03", "P17"], "n_windows": [256, 206]})
    # S28 had no windows and S29 was recorded after the run: neither is in loso_sessions.csv
    loso = pd.DataFrame({"session_id": ["S03", "S19"], "participant_id": ["P03", "P17"], "n_windows": [256, 206]})

    used = ac.sessions_in_run(sessions, loso, per_person)

    assert sorted(used["session_id"]) == ["S03", "S19"]


def test_sessions_in_run_stops_if_the_run_does_not_match() -> None:
    sessions = _sessions([("S19", "P17", "SC01", "A"), ("S29", "P17", "SC02", "B")])
    per_person = pd.DataFrame({"participant_id": ["P17"], "n_windows": [206]})
    loso = pd.DataFrame({"session_id": ["S19", "S29"], "participant_id": ["P17", "P17"], "n_windows": [206, 253]})

    with pytest.raises(ValueError, match="P17: 459 vs 206"):
        ac.sessions_in_run(sessions, loso, per_person)
    with pytest.raises(ValueError, match="missing in sessions.csv"):
        ac.sessions_in_run(sessions.iloc[1:], loso.iloc[:1], per_person)


def test_person_table_codes_both_and_session_terms_merge_identical_dummies() -> None:
    participants, sessions, _, per_person = _synthetic()
    persons = ac.person_table(per_person, participants, sessions)
    p01 = persons.set_index("participant_id").loc["P01"]

    assert p01["scenario"] == "both" and p01["sensor_set"] == "both"
    assert p01["sessions"] == "S01+S99"
    assert persons["male"].sum() == (participants["sex"] == "male").sum()

    persons2, terms, note = ac.session_terms(persons)
    assert "both_sessions" in terms and "scenario_both" not in terms and "sensor_both" not in terms
    assert "P01" in note
    assert persons2.loc[persons2["participant_id"] == "P01", "both_sessions"].item() == 1


def test_session_terms_keep_separate_both_dummies_when_they_differ() -> None:
    persons = pd.DataFrame({
        "participant_id": ["P01", "P02", "P03", "P04"],
        "scenario_SC02": [0, 1, 0, 1], "scenario_both": [1, 0, 0, 0],
        "sensor_B": [0, 0, 1, 1], "sensor_both": [0, 1, 0, 0],
    })

    _, terms, note = ac.session_terms(persons)

    assert terms == ["scenario_SC02", "scenario_both", "sensor_B", "sensor_both"]
    assert note == ""


def test_activity_table_drops_drinking_and_has_one_row_per_person_and_activity() -> None:
    participants, sessions, pa, per_person = _synthetic()
    persons, _, _ = ac.session_terms(ac.person_table(per_person, participants, sessions))

    data = ac.activity_table(pa, persons, ["drinking"])

    assert "drinking" not in set(data["activity"])
    assert len(data) == len(persons) * len(ACTIVITIES)
    assert not data.duplicated(["participant_id", "activity"]).any()


def test_vif_is_infinite_for_identical_columns() -> None:
    persons = pd.DataFrame({"a": [0, 1, 0, 1, 0, 1], "b": [0, 0, 1, 0, 0, 0], "c": [0, 0, 1, 0, 0, 0],
                            "d": [1.0, 2.0, 3.0, 2.0, 5.0, 1.0]})

    vif = ac.vif_table(persons, ["a", "b", "c", "d"], "test").set_index("term")["vif"]

    assert np.isinf(vif["b"]) and np.isinf(vif["c"])
    assert np.isfinite(vif["a"]) and np.isfinite(vif["d"])


def test_mixed_model_converges_and_recovers_the_sex_effect() -> None:
    participants, sessions, pa, per_person = _synthetic(n=24, sex_effect=0.08, seed=1)
    persons, terms, _ = ac.session_terms(ac.person_table(per_person, participants, sessions))
    data = ac.activity_table(pa, persons, ["drinking"])

    result, info = ac.fit_main(data, terms)
    coefs = ac.coefficient_table(result, "mixed").set_index("term")
    by_act = ac.sex_by_activity(result, ACTIVITIES, "mixed")

    assert info["converged"] and info["simplified"] == ""
    assert "male:C(activity, Sum)[S.jumping_jacks]" in coefs.index
    assert coefs.loc["male", "ci_low"] < 0.08 < coefs.loc["male", "ci_high"]
    # With sum coding the sex coefficient is the mean of the per-activity differences.
    assert by_act["men_minus_women"].mean() == pytest.approx(coefs.loc["male", "estimate"], abs=1e-10)
    assert by_act["from_interaction"].all()
    assert 0 <= ac.interaction_test(result)["interaction_p"] <= 1


def test_formula_without_height_and_without_interaction() -> None:
    f = ac.mixed_formula(["scenario_SC02"], height=False, interaction=False)

    assert f == "f1 ~ male + C(activity, Sum) + active_days + scenario_SC02"


def test_run_writes_all_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    participants, sessions, pa, per_person = _synthetic()
    participants.to_csv(tmp_path / "participants.csv", index=False)
    sessions.to_csv(tmp_path / "sessions.csv", index=False)
    pa.to_csv(tmp_path / "per_person_activity_f1.csv", index=False)
    per_person.to_csv(tmp_path / "per_person_f1.csv", index=False)
    cfg = {"results_dir": str(tmp_path), "metadata_path": str(tmp_path / "participants.csv"),
           "excluded_sessions": [], "macro_f1_excluded_activities": ["drinking"]}
    monkeypatch.setattr(ac, "load_config", lambda _path: cfg)

    loso = pd.DataFrame({"session_id": sessions["session_id"], "participant_id": sessions["participant_id"]})
    loso["n_windows"] = np.where(loso["session_id"] == "S99", 0, 100)
    loso[loso["n_windows"] > 0].to_csv(tmp_path / "loso_sessions.csv", index=False)  # S99: no windows in the run

    out = ac.run(results_dir=tmp_path, n_boot=5)

    for name in ["persons", "correlations", "vif", "model_info", "mixed_coefficients",
                 "mixed_no_height_coefficients", "sex_by_activity", "ols_coefficients",
                 "ols_no_height_coefficients", "height_comparison", "residuals", "sensitivity_no_outliers",
                 "bootstrap", "bootstrap_draws"]:
        assert (tmp_path / f"subq2_{name}.csv").is_file(), name
    assert (tmp_path / "subq2_forest.png").is_file() and (tmp_path / "subq2_residuals.png").is_file()
    assert set(out["comparison"]["model"]) == {"mixed", "ols"}
    assert out["persons"].set_index("participant_id").loc["P01", "sessions"] == "S01"  # S99 not in the run


def test_run_stops_without_loso_sessions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    participants, sessions, pa, per_person = _synthetic()
    participants.to_csv(tmp_path / "participants.csv", index=False)
    sessions.to_csv(tmp_path / "sessions.csv", index=False)
    pa.to_csv(tmp_path / "per_person_activity_f1.csv", index=False)
    per_person.to_csv(tmp_path / "per_person_f1.csv", index=False)
    cfg = {"results_dir": str(tmp_path), "metadata_path": str(tmp_path / "participants.csv"),
           "macro_f1_excluded_activities": ["drinking"]}
    monkeypatch.setattr(ac, "load_config", lambda _path: cfg)

    with pytest.raises(ValueError, match="loso_sessions.csv"):
        ac.run(results_dir=tmp_path, n_boot=0)


def _model_inputs(n: int = 20, seed: int = 0):
    participants, sessions, pa, per_person = _synthetic(n=n, seed=seed)
    persons, terms, _ = ac.session_terms(ac.person_table(per_person, participants, sessions))
    return persons, terms, ac.activity_table(pa, persons, ["drinking"])


def test_resample_gives_every_drawn_copy_its_own_person_id() -> None:
    persons, _, data = _model_inputs()
    rows = data[["participant_id", "activity", "f1"]]

    sample, terms = ac.resample_persons(rows, persons, np.random.default_rng(3), exclude=["drinking"])

    assert sample["participant_id"].nunique() == len(persons)  # 20 clusters even if persons repeat
    assert (sample.groupby("participant_id").size() == len(ACTIVITIES)).all()
    originals = sample["participant_id"].str.split("#").str[0]
    assert originals.nunique() < len(persons)  # with this seed some persons are drawn twice
    assert set(terms) <= {"scenario_SC02", "scenario_both", "sensor_B", "sensor_both", "both_sessions"}


def test_cluster_bootstrap_is_reproducible_and_counts_failures() -> None:
    persons, _, data = _model_inputs()
    rows = data[["participant_id", "activity", "f1"]]

    a = ac.cluster_bootstrap(rows, persons, n_boot=4, seed=42, exclude=["drinking"])
    b = ac.cluster_bootstrap(rows, persons, n_boot=4, seed=42, exclude=["drinking"])

    assert len(a) == 4
    pd.testing.assert_frame_equal(a, b)
    assert a.loc[a["converged"], "male"].notna().all()
    assert a.loc[~a["converged"], "male"].isna().all()
    main = pd.DataFrame({"term": ["male", "height_cm"], "estimate": [0.0, 0.0], "ci_low": [-1, -1], "ci_high": [1, 1]})
    summary = ac.bootstrap_summary(a, main).set_index("term")
    assert summary.loc["male", "n_converged"] + summary.loc["male", "n_failed"] == 4


def test_outlier_sensitivity_drops_cells_above_the_threshold() -> None:
    persons, terms, data = _model_inputs(n=24, seed=1)
    data.loc[(data["participant_id"] == "P05") & (data["activity"] == "sitting"), "f1"] = 0.0  # clear outlier
    result, _ = ac.fit_main(data, terms)
    coefs = pd.concat([ac.coefficient_table(result, "mixed"),
                       ac.coefficient_table(ac.fit_main(data, terms, height=False)[0], "mixed_no_height")])

    table = ac.outlier_sensitivity(result, data, terms, coefs)

    without = table[table["subset"] == "without_outlier_cells"]
    assert set(without["model"]) == {"mixed", "mixed_no_height"}
    assert "P05 sitting" in without["dropped_cells"].iloc[0]
    assert (without["n_cells"] < len(data)).all()
    full = table[(table["subset"] == "all_cells") & (table["model"] == "mixed")].iloc[0]
    assert full["male_estimate"] == pytest.approx(coefs.set_index(["model", "term"]).loc[("mixed", "male"), "estimate"])


def test_run_pipeline_writes_one_row_per_predicted_session() -> None:
    import run_pipeline  # noqa: PLC0415  (scripts folder is on sys.path above)

    meta = pd.DataFrame({
        "participant_id": ["P12"] * 3 + ["P03"] * 2,
        "trial_id": ["20261124_P12_S12_SC01"] * 2 + ["20261127_P12_S17_SC02"] + ["20261117_P03_S03_SC01"] * 2,
        "label": ["walking"] * 5,
    })

    table = run_pipeline.loso_sessions(meta)

    assert table.columns.tolist() == ["session_id", "participant_id", "trial_id", "n_windows"]
    assert table.set_index("session_id")["n_windows"].to_dict() == {"S03": 2, "S12": 2, "S17": 1}


def test_run_pipeline_saves_one_prediction_per_window_and_seed() -> None:
    import run_pipeline  # noqa: PLC0415

    meta = pd.DataFrame({
        "participant_id": ["P04", "P04", "P04", "P17"],
        "trial_id": ["20261117_P04_S04_SC02"] * 3 + ["20261127_P17_S19_SC01"],
        "start_s": [10.0, 11.0, 12.0, 5.0], "end_s": [12.0, 13.0, 14.0, 7.0],
        "label": ["stairs_up", "stairs_up", "walking", "stairs_down"],
    })
    preds = {0: np.array(["walking", "stairs_up", "walking", "walking"], dtype=object),
             1: np.array(["walking", "walking", "walking", "stairs_down"], dtype=object)}

    table = run_pipeline.loso_predictions(meta, preds)

    assert table.columns.tolist() == ["participant_id", "session_id", "trial_id", "window_index", "start_s",
                                      "end_s", "seed", "true_label", "predicted_label"]
    assert len(table) == 8
    assert table.loc[table["seed"] == 0, "window_index"].tolist() == [0, 1, 2, 0]
    assert table.loc[table["seed"] == 0, "session_id"].tolist() == ["S04", "S04", "S04", "S19"]
    p04 = table[(table["participant_id"] == "P04") & (table["true_label"] == "stairs_up") & (table["seed"] == 1)]
    assert p04["predicted_label"].tolist() == ["walking", "walking"]
    with pytest.raises(ValueError, match="3 predictions for 4 windows"):
        run_pipeline.loso_predictions(meta, {0: preds[0][:3]})
