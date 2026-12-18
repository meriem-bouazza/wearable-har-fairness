"""Tests for the final run driver (#34): step order, stop on error, --from-step / --only-step, archive."""

import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_all  # noqa: E402


def _ctx(tmp_path: Path) -> run_all.Context:
    return run_all.Context(cfg={"active_threshold_days": 5}, results_dir=tmp_path, stamp="20261218_200000")


def _recording_steps(calls: list[int], fail_at: int | None = None) -> list[run_all.Step]:
    def make(number: int):
        def func(ctx):
            calls.append(number)
            if number == fail_at:
                raise run_all.StepFailed("boom")
        return func
    return [run_all.Step(n, f"step {n}", make(n)) for n in range(1, 11)]


def test_steps_are_numbered_1_to_10_in_the_required_order() -> None:
    assert [s.number for s in run_all.STEPS] == list(range(1, 11))
    assert [s.func for s in run_all.STEPS] == [
        run_all.step_precheck, run_all.step_archive, run_all.step_main, run_all.step_balancing,
        run_all.step_groups, run_all.step_confounders, run_all.step_attributes, run_all.step_models,
        run_all.step_four_joints, run_all.step_final_check,
    ]


def test_scripts_are_called_in_order(tmp_path: Path, monkeypatch) -> None:
    called = []
    monkeypatch.setattr(run_all.Context, "run_script", lambda self, script, *args: called.append((script, args)))
    ctx = _ctx(tmp_path)
    for step in (run_all.step_main, run_all.step_balancing, run_all.step_groups, run_all.step_confounders,
                 run_all.step_attributes, run_all.step_models):
        step(ctx)

    scripts = [c[0] for c in called]
    assert scripts == ["run_pipeline.py", "compare_balancing.py"] + ["analyze_by_group.py"] * 6 + [
        "analyze_confounders.py", "predict_attributes.py", "compare_models.py"]
    groups = [c[1] for c in called if c[0] == "analyze_by_group.py"]
    assert ("--group", "activity", "--threshold", "4", "--outcome", "hard") in groups
    assert all("--skip-power" not in g for g in groups)  # power is computed in the main analysis


def test_run_steps_runs_all_in_order_then_finishes(tmp_path: Path) -> None:
    calls, finished = [], []
    code = run_all.run_steps(_ctx(tmp_path), _recording_steps(calls), finish=lambda ctx: finished.append(True))

    assert code == 0
    assert calls == list(range(1, 11))
    assert finished == [True]


def test_run_steps_stops_at_the_first_error_and_names_the_step(tmp_path: Path, capsys) -> None:
    calls, finished = [], []
    code = run_all.run_steps(_ctx(tmp_path), _recording_steps(calls, fail_at=4), finish=lambda ctx: finished.append(True))

    out = capsys.readouterr().out
    assert code == 1
    assert calls == [1, 2, 3, 4]
    assert finished == []
    assert "Step 4 (step 4) FAILED" in out
    assert "--from-step 4" in out


def test_from_step_skips_earlier_steps_including_the_archive() -> None:
    selected = run_all.select_steps(run_all.STEPS, from_step=7, only_step=None)
    assert [s.number for s in selected] == [7, 8, 9, 10]
    assert run_all.step_archive not in [s.func for s in selected]


def test_only_step_runs_a_single_step_and_bad_numbers_are_refused() -> None:
    assert [s.number for s in run_all.select_steps(run_all.STEPS, None, only_step=10)] == [10]
    assert [s.number for s in run_all.select_steps(run_all.STEPS, None, None)] == list(range(1, 11))
    with pytest.raises(SystemExit):
        run_all.select_steps(run_all.STEPS, from_step=11, only_step=None)


def test_main_with_only_step_does_not_archive_or_finish(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "old.csv").write_text("x\n1\n")
    config = tmp_path / "config.yaml"
    config.write_text(f"results_dir: {tmp_path.as_posix()}\nshared_repo_dir: {tmp_path.as_posix()}\n")
    ran, finished = [], []
    monkeypatch.setattr(run_all, "log_environment", lambda ctx: None)
    monkeypatch.setattr(run_all, "check_course_repo", lambda ctx: None)
    monkeypatch.setattr(run_all, "finish", lambda ctx: finished.append(True))
    monkeypatch.setattr(run_all, "STEPS", _recording_steps(ran))

    assert run_all.main(["--config", str(config), "--only-step", "5"]) == 0
    assert ran == [5]
    assert finished == []
    assert (tmp_path / "real" / "old.csv").is_file()  # nothing archived
    assert list(tmp_path.glob("run_all_*.log"))  # a log file was written


def test_archive_moves_all_result_folders_and_keeps_a_fresh_precheck(tmp_path: Path) -> None:
    for name in ("real", "balancing", "model_comparison", "precheck"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "a.csv").write_text("x\n")
    (tmp_path / "real" / "attr_checkpoints").mkdir()
    (tmp_path / "synthetic").mkdir()

    run_all.archive_results(tmp_path, "STAMP", keep_precheck=True)

    archive = tmp_path / "archive" / "STAMP"
    assert sorted(p.name for p in archive.iterdir()) == ["balancing", "model_comparison", "real"]
    assert (archive / "real" / "attr_checkpoints").is_dir()  # old #29 checkpoints are gone from real/
    assert sorted(p.name for p in (tmp_path / "real").iterdir()) == ["precheck"]  # fresh, empty otherwise
    assert not (tmp_path / "balancing").exists() and not (tmp_path / "model_comparison").exists()
    assert (tmp_path / "synthetic").is_dir()  # not a result folder of this run
    with pytest.raises(run_all.StepFailed):
        run_all.archive_results(tmp_path, "STAMP", keep_precheck=False)  # never overwrite an archive


def test_archive_moves_an_old_precheck_away(tmp_path: Path) -> None:
    (tmp_path / "precheck").mkdir()
    run_all.archive_results(tmp_path, "S2", keep_precheck=False)
    assert (tmp_path / "archive" / "S2" / "precheck").is_dir()
    assert list((tmp_path / "real").iterdir()) == []


def test_check_counts_reports_each_mismatch() -> None:
    summary = pd.DataFrame({"trial_id": ["t1", "t2", "t3"], "participant_id": ["P01", "P02", "P02"]})
    participants = pd.DataFrame({"participant_id": ["P01", "P02"], "sex": ["female", "male"]})

    assert run_all.check_counts(summary, participants, {"recordings": 3, "participants": 2, "female": 1, "male": 1}) == []
    problems = run_all.check_counts(summary, participants, {"recordings": 27, "participants": 2, "female": 1, "male": 1})
    assert problems == ["recordings: found 3, expected 27"]


def test_sessions_without_right_wrist_finds_missing_and_short_files(tmp_path: Path) -> None:
    def trial(trial_id: str, torso: int, wrist: int | None) -> None:
        folder = tmp_path / trial_id
        folder.mkdir()
        (folder / f"{trial_id}_labels.csv").write_text("label\n")
        (folder / f"{trial_id}_torso_acc.csv").write_text("h\n" + "1\n" * torso)
        if wrist is not None:
            for sensor in ("acc", "gyro"):
                (folder / f"{trial_id}_right_wrist_{sensor}.csv").write_text("h\n" + "1\n" * wrist)

    trial("20261117_P03_S03_SC01", 100, 20)    # too short
    trial("20261117_P04_S04_SC02", 100, None)  # missing
    trial("20261117_P05_S05_SC01", 100, 99)    # fine

    found = run_all.sessions_without_right_wrist(tmp_path)
    assert found["session_id"].tolist() == ["S03", "S04"]
    assert "20 rows vs 100" in found.iloc[0]["reason"]
    assert "missing" in found.iloc[1]["reason"]


def test_final_check_counts_predictions_per_seed() -> None:
    rows = [("P04", "stairs_up", 0, "stairs_up"), ("P04", "stairs_up", 0, "walking"), ("P04", "stairs_up", 0, "walking"),
            ("P04", "stairs_up", 1, "walking"), ("P04", "walking", 0, "walking"), ("P17", "stairs_down", 0, "walking")]
    predictions = pd.DataFrame(rows, columns=["participant_id", "true_label", "seed", "predicted_label"])

    table = run_all.final_check_confusions(predictions)
    p04_seed0 = table[(table["participant_id"] == "P04") & (table["seed"] == 0)].set_index("predicted_label")
    assert p04_seed0["windows"].to_dict() == {"walking": 2, "stairs_up": 1}
    assert p04_seed0.loc["walking", "share"] == pytest.approx(2 / 3)
    assert table[table["participant_id"] == "P17"]["windows"].tolist() == [1]


def test_zip_contains_results_but_no_metadata_or_checkpoints(tmp_path: Path) -> None:
    (tmp_path / "real" / "attr_checkpoints").mkdir(parents=True)
    (tmp_path / "real" / "attr_checkpoints" / "null.csv").write_text("x\n")
    (tmp_path / "real" / "sex_summary.csv").write_text("x\n")
    (tmp_path / "real" / "participants.csv").write_text("x\n")
    (tmp_path / "model_comparison").mkdir()
    (tmp_path / "model_comparison" / "model_comparison.csv").write_text("x\n")
    (tmp_path / "synthetic").mkdir()
    (tmp_path / "synthetic" / "s.csv").write_text("x\n")
    log = tmp_path / "run_all_x.log"
    log.write_text("log\n")

    with zipfile.ZipFile(run_all.make_zip(tmp_path, "2026-12-18", [log])) as zf:
        names = sorted(zf.namelist())
    assert names == ["model_comparison/model_comparison.csv", "real/sex_summary.csv", "run_all_x.log"]


def test_summary_is_written_even_when_results_are_missing(tmp_path: Path) -> None:
    (tmp_path / "real").mkdir()
    pd.DataFrame({"participant_id": ["P01", "P02"], "sex": ["female", "male"],
                  "activity_level": ["active", "less_active"]}).to_csv(tmp_path / "real" / "per_person_f1.csv", index=False)

    text = run_all.write_summary(_ctx(tmp_path)).read_text(encoding="utf-8")
    assert "2 persons; sex: female 1, male 1" in text
    assert "## Model comparison (#28)" in text and "not available" in text
    assert "- results/real/per_person_f1.csv" in text
