"""Final run of all analyses (#34), in a fixed order, with one log file.

Steps:
     1  pre-checks: course repo commit, Python and package versions, our commit, load-only check
        (27 recordings, 24 participants, 10 women / 14 men)
     2  archive old results: results/real, results/balancing, results/model_comparison (and an
        old results/precheck) are moved to results/archive/<timestamp>/
     3  main LOSO run (run_pipeline.py, 3 joints, 5 seeds; the balanced training of #24 is step 4)
     4  balanced training (#24, compare_balancing.py -> results/balancing/)
     5  group comparisons (analyze_by_group.py): sex, activity level >= 5 and >= 4; main and hard
        outcome; with equivalence check and power
     6  confounders (#23, analyze_confounders.py)
     7  prediction of sex and activity level (#29, predict_attributes.py, resumes from its checkpoints)
     8  model comparison (#28, compare_models.py -> results/model_comparison/, incl. group gaps per model)
     9  sensitivity analysis with four joints (right wrist added) -> results/real/four_joints/;
        sessions whose right-wrist file is missing or too short are excluded in this run only
    10  final check: what the windows of P04 stairs_up and P17 stairs_down were predicted as
        (results/real/final_check_confusions.csv)
After the last step: results/real/final_summary.md and results/final_results_<date>.zip (all result
folders of this run, without raw data, participants.csv or sessions.csv).

Every run writes the full console output to results/run_all_<timestamp>.log. The run stops at the
first failing step and prints how to resume.

Usage:
    uv run python scripts/run_all.py                  # everything
    uv run python scripts/run_all.py --from-step 7    # resume at step 7 (no archiving)
    uv run python scripts/run_all.py --only-step 10   # one step on the existing results
"""

import argparse
import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TextIO

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from har_fairness.config import load_config  # noqa: E402

SCRIPTS = REPO_ROOT / "scripts"
COURSE_COMMIT = "2684eee"
EXPECTED = {"recordings": 27, "participants": 24, "female": 10, "male": 14}
# Folders the steps write to (relative to results_dir); all are archived in step 2.
RESULT_FOLDERS = ("real", "balancing", "model_comparison")
PRECHECK_FOLDER = "precheck"
FOUR_JOINTS = ["left_wrist", "right_wrist", "torso", "right_thigh"]
# A right-wrist file with fewer rows than this share of the session's torso file is "too short".
MIN_RIGHT_WRIST_SHARE = 0.5
FINAL_CHECK_CELLS = [("P04", "stairs_up"), ("P17", "stairs_down")]
PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy", "statsmodels", "matplotlib", "pyyaml", "joblib")
# Never put these into the zip (personal metadata); the raw data is never under results/.
ZIP_EXCLUDED_NAMES = {"participants.csv", "sessions.csv"}
ZIP_EXCLUDED_DIRS = {"attr_checkpoints"}  # resume state of step 7, not a result


class StepFailed(Exception):
    """A step could not finish; the message says why."""


@dataclass
class Context:
    """Shared state of one invocation: paths, config, log and the subprocess runner."""

    cfg: dict
    results_dir: Path
    stamp: str
    log_file: TextIO | None = None
    python: str = sys.executable
    precheck_this_run: bool = False
    notes: dict = field(default_factory=dict)

    @property
    def real(self) -> Path:
        return self.results_dir / "real"

    def log(self, text: str = "") -> None:
        print(text, flush=True)
        if self.log_file is not None:
            self.log_file.write(text + "\n")
            self.log_file.flush()

    def run_script(self, script: str, *args: str) -> None:
        """Run one of our scripts with the same Python; stream its output to console and log."""
        cmd = [self.python, "-u", str(SCRIPTS / script), *args]
        self.log(f"$ {' '.join(cmd[2:])}")
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
        proc = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", env=env)
        assert proc.stdout is not None
        for line in proc.stdout:
            self.log(line.rstrip("\n"))
        code = proc.wait()
        if code != 0:
            raise StepFailed(f"{script} exited with code {code}")


@dataclass
class Step:
    number: int
    name: str
    func: Callable[[Context], None]


# --- helpers ----------------------------------------------------------------------------------

def git(repo: Path, *args: str) -> str:
    out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if out.returncode != 0:
        raise StepFailed(f"git {' '.join(args)} failed in {repo}: {out.stderr.strip()}")
    return out.stdout.strip()


def check_course_repo(ctx: Context) -> None:
    """The course repo must be at the pinned commit, without local changes in its pre-processing code."""
    repo = Path(ctx.cfg["shared_repo_dir"])
    head = git(repo, "rev-parse", "HEAD")
    ctx.log(f"Course repo: {repo} at {head}")
    if not head.startswith(COURSE_COMMIT):
        raise StepFailed(f"course repo is at {head[:7]}, expected {COURSE_COMMIT} (git -C {repo} checkout {COURSE_COMMIT})")
    if git(repo, "status", "--porcelain", "--", "src/pre-processing"):
        raise StepFailed("course repo has local changes in src/pre-processing")


def log_environment(ctx: Context) -> None:
    ctx.log(f"Python {platform.python_version()} ({sys.executable}) on {platform.platform()}")
    for name in PACKAGES:
        try:
            version = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            version = "not installed"
        ctx.log(f"  {name} {version}")
    commit = git(REPO_ROOT, "rev-parse", "HEAD")
    changed = [line for line in git(REPO_ROOT, "status", "--porcelain").splitlines() if line.strip()]
    ctx.notes["our_commit"] = commit
    ctx.notes["our_changes"] = len(changed)
    ctx.log(f"Our repo: {commit} ({len(changed)} uncommitted change(s))")
    for line in changed:
        ctx.log(f"  {line}")


def check_counts(summary: pd.DataFrame, participants: pd.DataFrame, expected: dict = EXPECTED) -> list[str]:
    """Compare the load-only result with the expected numbers; return the problems (empty = ok)."""
    persons = sorted(summary["participant_id"].unique())
    sex = participants.set_index("participant_id").reindex(persons)["sex"]
    found = {"recordings": len(summary), "participants": len(persons),
             "female": int((sex == "female").sum()), "male": int((sex == "male").sum())}
    problems = [f"{key}: found {found[key]}, expected {value}" for key, value in expected.items()
                if found[key] != value]
    if sex.isna().any():
        problems.append(f"sex missing in participants.csv for {sorted(sex[sex.isna()].index)}")
    return problems


def archive_results(results_dir: Path, stamp: str, keep_precheck: bool) -> list[tuple[Path, Path]]:
    """Move every existing result folder to results/archive/<stamp>/. A precheck folder made in this
    run is moved into the new results/real/ instead. Returns the (from, to) moves."""
    target = results_dir / "archive" / stamp
    if target.exists():
        raise StepFailed(f"{target} already exists")
    moves = []
    folders = list(RESULT_FOLDERS) + ([] if keep_precheck else [PRECHECK_FOLDER])
    for name in folders:
        source = results_dir / name
        if source.exists():
            target.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(target / name))
            moves.append((source, target / name))
    (results_dir / "real").mkdir(parents=True, exist_ok=True)
    precheck = results_dir / PRECHECK_FOLDER
    if keep_precheck and precheck.exists():
        shutil.move(str(precheck), str(results_dir / "real" / PRECHECK_FOLDER))
        moves.append((precheck, results_dir / "real" / PRECHECK_FOLDER))
    return moves


def count_rows(path: Path) -> int:
    with open(path, "rb") as f:
        return max(sum(1 for _ in f) - 1, 0)  # without the header


def sessions_without_right_wrist(raw_dir: Path, min_share: float = MIN_RIGHT_WRIST_SHARE) -> pd.DataFrame:
    """Sessions whose right-wrist acc or gyro file is missing or has fewer rows than min_share of the
    session's torso acc file. Columns: session_id, trial_id, reason."""
    rows = []
    for labels in sorted(Path(raw_dir).glob("*/*_labels.csv")):
        trial_id = labels.name.removesuffix("_labels.csv")
        parts = trial_id.split("_")
        if len(parts) != 4:
            continue
        folder = labels.parent
        torso = folder / f"{trial_id}_torso_acc.csv"
        reference = count_rows(torso) if torso.is_file() else 0
        reasons = []
        for sensor in ("acc", "gyro"):
            path = folder / f"{trial_id}_right_wrist_{sensor}.csv"
            if not path.is_file():
                reasons.append(f"right_wrist {sensor} file missing")
                continue
            n = count_rows(path)
            if reference and n < min_share * reference:
                reasons.append(f"right_wrist {sensor} has {n} rows vs {reference} in torso acc")
        if reasons:
            rows.append({"session_id": parts[2], "trial_id": trial_id, "reason": "; ".join(reasons)})
    return pd.DataFrame(rows, columns=["session_id", "trial_id", "reason"])


def final_check_confusions(predictions: pd.DataFrame, cells=FINAL_CHECK_CELLS) -> pd.DataFrame:
    """For each (person, true activity): number and share of windows per predicted label, per seed."""
    parts = []
    for person, activity in cells:
        sub = predictions[(predictions["participant_id"] == person) & (predictions["true_label"] == activity)]
        if sub.empty:
            parts.append(pd.DataFrame([{"participant_id": person, "true_label": activity, "seed": None,
                                        "predicted_label": "no windows", "windows": 0, "share": None}]))
            continue
        counts = sub.groupby(["participant_id", "true_label", "seed", "predicted_label"]).size().rename("windows")
        counts = counts.reset_index()
        counts["share"] = counts["windows"] / counts.groupby("seed")["windows"].transform("sum")
        parts.append(counts)
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["participant_id", "seed", "windows"], ascending=[True, True, False]).reset_index(drop=True)


# --- steps ------------------------------------------------------------------------------------

def step_precheck(ctx: Context) -> None:
    ctx.run_script("run_pipeline.py", "--load-only", "--run-name", PRECHECK_FOLDER)
    ctx.precheck_this_run = True
    summary = pd.read_csv(ctx.results_dir / PRECHECK_FOLDER / "recording_summary.csv", dtype={"participant_id": str})
    participants = pd.read_csv(ctx.cfg["metadata_path"], dtype={"participant_id": str})
    problems = check_counts(summary, participants)
    if problems:
        raise StepFailed("data check failed: " + "; ".join(problems))
    ctx.log(f"Data check ok: {EXPECTED['recordings']} recordings, {EXPECTED['participants']} participants, "
            f"{EXPECTED['female']} women / {EXPECTED['male']} men")


def step_archive(ctx: Context) -> None:
    moves = archive_results(ctx.results_dir, ctx.stamp, keep_precheck=ctx.precheck_this_run)
    for source, target in moves:
        ctx.log(f"moved {source} -> {target}")
    if not moves:
        ctx.log("nothing to archive")


def step_main(ctx: Context) -> None:
    ctx.run_script("run_pipeline.py", "--skip-balanced")


def step_balancing(ctx: Context) -> None:
    ctx.run_script("compare_balancing.py")


def step_groups(ctx: Context) -> None:
    for outcome in ("main", "hard"):
        for group in (["--group", "sex"], ["--group", "activity", "--threshold", "5"],
                      ["--group", "activity", "--threshold", "4"]):
            ctx.run_script("analyze_by_group.py", *group, "--outcome", outcome)


def step_confounders(ctx: Context) -> None:
    ctx.run_script("analyze_confounders.py")


def step_attributes(ctx: Context) -> None:
    ctx.run_script("predict_attributes.py")


def step_models(ctx: Context) -> None:
    ctx.run_script("compare_models.py")


def step_four_joints(ctx: Context) -> None:
    out = ctx.real / "four_joints"
    missing = sessions_without_right_wrist(ctx.cfg["raw_data_dir"])
    base = list(ctx.cfg.get("excluded_sessions") or [])
    excluded = base + [s for s in missing["session_id"] if s not in base]
    ctx.log("Sessions excluded in this run only (right wrist missing or too short):")
    for _, row in missing.iterrows():
        ctx.log(f"  {row['session_id']} ({row['trial_id']}): {row['reason']}")
    ctx.run_script("run_pipeline.py", "--skip-balanced", "--run-name", "real/four_joints",
                   "--set", f"joints=[{', '.join(FOUR_JOINTS)}]",
                   "--set", f"excluded_sessions=[{', '.join(excluded)}]")
    missing.to_csv(out / "excluded_sessions_right_wrist.csv", index=False)
    # Sessions that lost windows against the main run (e.g. right wrist NaN after synchronisation).
    main, four = (pd.read_csv(p / "loso_sessions.csv") for p in (ctx.real, out))
    both = main.merge(four[["session_id", "n_windows"]], on="session_id", how="left", suffixes=("_main", "_four"))
    both["n_windows_four"] = both["n_windows_four"].fillna(0).astype(int)
    both.to_csv(out / "windows_vs_main_run.csv", index=False)
    lost = both[both["n_windows_four"] < both["n_windows_main"]]
    ctx.log("Sessions with fewer windows than in the main run:" + ("" if len(lost) else " none"))
    for _, row in lost.iterrows():
        ctx.log(f"  {row['session_id']} ({row['participant_id']}): {row['n_windows_main']} -> {row['n_windows_four']}")
    for group in (["--group", "sex"], ["--group", "activity", "--threshold", str(ctx.cfg["active_threshold_days"])]):
        ctx.run_script("analyze_by_group.py", *group, "--results-dir", str(out), "--skip-power")


def step_final_check(ctx: Context) -> None:
    predictions = pd.read_csv(ctx.real / "loso_predictions.csv", dtype={"participant_id": str})
    table = final_check_confusions(predictions)
    table.to_csv(ctx.real / "final_check_confusions.csv", index=False)
    with pd.option_context("display.width", 160):
        ctx.log(table.to_string(index=False))


STEPS = [
    Step(1, "pre-checks", step_precheck),
    Step(2, "archive old results", step_archive),
    Step(3, "main LOSO run", step_main),
    Step(4, "balanced training (#24)", step_balancing),
    Step(5, "group comparisons", step_groups),
    Step(6, "confounders (#23)", step_confounders),
    Step(7, "predict sex and activity level (#29)", step_attributes),
    Step(8, "model comparison (#28)", step_models),
    Step(9, "sensitivity with four joints", step_four_joints),
    Step(10, "final check P04 / P17", step_final_check),
]


# --- summary and zip --------------------------------------------------------------------------

def _read(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.is_file() else None


def _f(value, digits: int = 3) -> str:
    try:
        return "n/a" if value is None or pd.isna(value) else f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _gap_rows(folder: Path, prefixes: list[tuple[str, str]]) -> list[str]:
    lines = ["| Comparison | n | Median gap [95 % CI] | p | rank-biserial | Equivalence ±0.03 (median) |",
             "|---|---|---|---|---|---|"]
    for prefix, label in prefixes:
        s = _read(folder / f"{prefix}_summary.csv")
        if s is None:
            lines.append(f"| {label} | not available | | | | |")
            continue
        s = s.set_index("row")
        diff = s.loc[[r for r in s.index if "_minus_" in r][0]]
        groups = [r for r in s.index if "_minus_" not in r]
        n = " / ".join(f"{g} {int(s.loc[g, 'n'])}" for g in groups)
        eq = _read(folder / f"{prefix}_equivalence_power.csv")
        eq_text = "not computed"
        if eq is not None:
            hit = eq[(eq["section"] == "equivalence") & (eq["quantity"] == "median_diff")]
            eq_text = hit["result"].iloc[0] if len(hit) else eq_text
        lines.append(f"| {label} | {n} | {_f(diff['median_diff'])} [{_f(diff['median_diff_ci_low'])}, "
                     f"{_f(diff['median_diff_ci_high'])}] | {_f(diff['p_value'])} | {_f(diff['rank_biserial'], 2)} "
                     f"| {eq_text} |")
    return lines


GAP_PREFIXES = [("sex", "Sex (men − women)"), ("activity5", "Activity level ≥ 5 (active − less active)"),
                ("activity4", "Activity level ≥ 4 (counter-check)"), ("hard_sex", "Hard outcome: sex"),
                ("hard_activity5", "Hard outcome: activity level ≥ 5"),
                ("hard_activity4", "Hard outcome: activity level ≥ 4")]


def write_summary(ctx: Context) -> Path:
    real = ctx.real
    lines = [f"# Final results ({datetime.now():%Y-%m-%d %H:%M})", "",
             f"- Our commit: {ctx.notes.get('our_commit', 'n/a')} "
             f"({ctx.notes.get('our_changes', 'n/a')} uncommitted change(s) at the start of the run)",
             f"- Course repo commit: {COURSE_COMMIT}",
             f"- Log: {ctx.notes.get('log', 'n/a')}", ""]

    lines += ["## Persons per group", ""]
    pp = _read(real / "per_person_f1.csv")
    if pp is None:
        lines.append("not available")
    else:
        lines.append(f"- {len(pp)} persons; sex: " + ", ".join(f"{k} {v}" for k, v in pp["sex"].value_counts().items())
                     + "; activity level (≥ 5): "
                     + ", ".join(f"{k} {v}" for k, v in pp["activity_level"].value_counts().items()))
    lines.append("")

    lines += ["## Main model (random forest, LOSO, 3 joints, 5 seeds)", ""]
    ls = _read(real / "loso_summary.csv")
    if ls is None:
        lines.append("not available")
    else:
        r = ls.iloc[0]
        lines.append(f"- Per-person macro-F1 (8 activities): mean {_f(r['macro_f1_mean'])}, SD across persons "
                     f"{_f(r['macro_f1_sd_across_persons'])}, median {_f(r['macro_f1_median'])}, "
                     f"min {_f(r['macro_f1_min'])}, max {_f(r['macro_f1_max'])}")
        if "pooled_f1_drinking_mean" in r:
            lines.append(f"- drinking F1 over all persons (little data): {_f(r['pooled_f1_drinking_mean'])}")
    lines.append("")

    lines += ["## Group gaps (main and hard outcome)", ""] + _gap_rows(real, GAP_PREFIXES) + [""]

    lines += ["## Confounders (#23): mixed model, cluster bootstrap", ""]
    boot = _read(real / "subq2_bootstrap.csv")
    if boot is None:
        lines.append("not available")
    else:
        for _, r in boot.iterrows():
            lines.append(f"- {r['label']}: {_f(r['estimate'], 4)}, Wald CI [{_f(r['wald_ci_low'], 4)}, "
                         f"{_f(r['wald_ci_high'], 4)}], bootstrap CI [{_f(r['boot_ci_low'], 4)}, {_f(r['boot_ci_high'], 4)}]")
    coefs = _read(real / "subq2_mixed_coefficients.csv")
    if coefs is not None:
        for _, r in coefs[coefs["term"] == "active_days"].iterrows():
            lines.append(f"- active days (per day): {_f(r['estimate'], 4)}, Wald CI [{_f(r['ci_low'], 4)}, "
                         f"{_f(r['ci_high'], 4)}], p = {_f(r['p_value'])} - **exploratory**: active_days is a covariate, "
                         "not a planned test, and p is not corrected for multiple testing; see influence_models.csv "
                         "for how it depends on single persons")
    lines.append("")

    lines += ["## Balanced training (#24)", ""]
    bal = _read(ctx.results_dir / "balancing" / "balancing_comparison.csv")
    if bal is None:
        lines.append("not available")
    else:
        lines += ["| Grouping | Training | Gap [95 % CI] | Change of gap [95 % CI] | Mean macro-F1 |", "|---|---|---|---|---|"]
        for _, r in bal.iterrows():
            change = (f"{_f(r.get('gap_change'))} [{_f(r.get('gap_change_ci_low'))}, {_f(r.get('gap_change_ci_high'))}]"
                      if "gap_change" in bal.columns and pd.notna(r.get("gap_change")) else "–")
            lines.append(f"| {r['grouping']} | {r['training']} | {_f(r['gap'])} [{_f(r['gap_ci_low'])}, "
                         f"{_f(r['gap_ci_high'])}] | {change} | {_f(r['macro_f1_mean'])} |")
    lines.append("")

    lines += ["## Prediction of sex and activity level (#29)", ""]
    attr = _read(real / "attr_metrics.csv")
    if attr is None:
        lines.append("not available")
    else:
        for _, r in attr.iterrows():
            p = f", p = {_f(r['p_balanced_accuracy'])}" if pd.notna(r.get("p_balanced_accuracy")) else ""
            lines.append(f"- {r['target']}, {r['model']}: balanced accuracy {_f(r['balanced_accuracy'])}{p}")
    lines.append("")

    lines += ["## Model comparison (#28)", ""]
    mc = _read(ctx.results_dir / "model_comparison" / "model_comparison.csv")
    if mc is None:
        lines.append("not available")
    else:
        lines += ["| Model | Mean macro-F1 [95 % CI] | Gap sex [95 % CI] | Gap activity [95 % CI] |", "|---|---|---|---|"]
        for _, r in mc.iterrows():
            lines.append(f"| {r['model']} | {_f(r['macro_f1_mean'])} [{_f(r['macro_f1_ci_low'])}, {_f(r['macro_f1_ci_high'])}] "
                         f"| {_f(r.get('gap_sex'))} [{_f(r.get('gap_sex_ci_low'))}, {_f(r.get('gap_sex_ci_high'))}] "
                         f"| {_f(r.get('gap_activity'))} [{_f(r.get('gap_activity_ci_low'))}, "
                         f"{_f(r.get('gap_activity_ci_high'))}] |")
    lines.append("")

    four = real / "four_joints"
    lines += ["## Sensitivity: four joints (right wrist added)", ""]
    ex = _read(four / "excluded_sessions_right_wrist.csv")
    if ex is not None:
        lines.append("- Excluded sessions: " + (", ".join(ex["session_id"]) if len(ex) else "none"))
    ls4 = _read(four / "loso_summary.csv")
    if ls4 is None:
        lines.append("not available")
    else:
        r = ls4.iloc[0]
        lines.append(f"- {int(r['n_persons'])} persons; mean per-person macro-F1 {_f(r['macro_f1_mean'])}; "
                     f"drinking F1 {_f(r.get('pooled_f1_drinking_mean'))}")
        lines += [""] + _gap_rows(four, [("sex", "Sex (men − women)"),
                                         (f"activity{ctx.cfg['active_threshold_days']}", "Activity level")])
    lines.append("")

    lines += ["## Final check: P04 stairs_up, P17 stairs_down", ""]
    fc = _read(real / "final_check_confusions.csv")
    if fc is None:
        lines.append("not available")
    else:
        agg = fc.groupby(["participant_id", "true_label", "predicted_label"])["windows"].sum().reset_index()
        for _, r in agg.iterrows():
            lines.append(f"- {r['participant_id']} {r['true_label']} -> {r['predicted_label']}: "
                         f"{int(r['windows'])} windows over all seeds")
    lines.append("")

    lines += ["## Output files", ""]
    for folder in [ctx.results_dir / name for name in RESULT_FOLDERS]:
        if not folder.exists():
            continue
        for path in sorted(folder.rglob("*")):
            if path.is_file() and not ZIP_EXCLUDED_DIRS.intersection(path.relative_to(folder).parts):
                lines.append(f"- results/{path.relative_to(ctx.results_dir).as_posix()}")
    out = real / "final_summary.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def make_zip(results_dir: Path, date: str, extra: list[Path] = ()) -> Path:
    """Zip all result folders of the run (and extra files such as the log)."""
    target = results_dir / f"final_results_{date}.zip"
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in RESULT_FOLDERS:
            folder = results_dir / name
            if not folder.exists():
                continue
            for path in sorted(folder.rglob("*")):
                rel = path.relative_to(results_dir)
                if (not path.is_file() or path.name in ZIP_EXCLUDED_NAMES
                        or ZIP_EXCLUDED_DIRS.intersection(rel.parts)):
                    continue
                zf.write(path, rel.as_posix())
        for path in extra:
            if Path(path).is_file():
                zf.write(path, Path(path).name)
    return target


# --- driver -----------------------------------------------------------------------------------

def select_steps(steps: list[Step], from_step: int | None, only_step: int | None) -> list[Step]:
    numbers = [s.number for s in steps]
    wanted = only_step if only_step is not None else from_step
    if wanted is not None and wanted not in numbers:
        raise SystemExit(f"no step {wanted}; steps are {numbers[0]}-{numbers[-1]}")
    if only_step is not None:
        return [s for s in steps if s.number == only_step]
    return [s for s in steps if s.number >= (from_step or numbers[0])]


def run_steps(ctx: Context, steps: list[Step], finish: Callable[[Context], None] | None = None) -> int:
    """Run the steps in order; stop at the first failure. Returns 0 (ok) or 1 (failed)."""
    total = time.time()
    for step in steps:
        ctx.log(f"\n=== Step {step.number}: {step.name} — start {datetime.now():%Y-%m-%d %H:%M:%S}")
        t0 = time.time()
        try:
            step.func(ctx)
        except Exception as exc:  # noqa: BLE001 - every error stops the run with a clear message
            ctx.log(f"\n!!! Step {step.number} ({step.name}) FAILED after {time.time() - t0:.0f} s: "
                    f"{type(exc).__name__}: {exc}")
            ctx.log(f"Fix the problem, then resume with: uv run python scripts/run_all.py --from-step {step.number}")
            return 1
        ctx.log(f"=== Step {step.number} done — end {datetime.now():%Y-%m-%d %H:%M:%S}, "
                f"duration {time.time() - t0:.0f} s")
    if finish is not None:
        ctx.log(f"\n=== Final summary and zip — start {datetime.now():%Y-%m-%d %H:%M:%S}")
        try:
            finish(ctx)
        except Exception as exc:  # noqa: BLE001
            ctx.log(f"\n!!! Final summary / zip FAILED: {type(exc).__name__}: {exc}")
            ctx.log("Resume with: uv run python scripts/run_all.py --from-step 10 (step 10 takes seconds, then summary and zip)")
            return 1
    ctx.log(f"\nAll selected steps done in {(time.time() - total) / 60:.1f} min")
    return 0


def finish(ctx: Context) -> None:
    summary = write_summary(ctx)
    ctx.log(f"wrote {summary}")
    # All logs, not only the current one: a resumed run would otherwise lose the log of the main run.
    logs = sorted(ctx.results_dir.glob("run_all_*.log"))
    archive = make_zip(ctx.results_dir, datetime.now().strftime("%Y-%m-%d"), logs)
    ctx.log(f"wrote {archive} ({archive.stat().st_size / 1e6:.1f} MB)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None, help="path to config.yaml")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--from-step", type=int, default=None, help="start at step N (earlier steps and archiving are skipped)")
    mode.add_argument("--only-step", type=int, default=None, help="run only step N on the existing results")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    results_dir = Path(cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    steps = select_steps(STEPS, args.from_step, args.only_step)
    log_path = results_dir / f"run_all_{stamp}.log"
    with open(log_path, "w", encoding="utf-8") as log_file:
        ctx = Context(cfg=cfg, results_dir=results_dir, stamp=stamp, log_file=log_file)
        ctx.notes["log"] = str(log_path)
        ctx.log(f"run_all.py started {datetime.now():%Y-%m-%d %H:%M:%S}; steps {[s.number for s in steps]}; log {log_path}")
        try:
            log_environment(ctx)
            check_course_repo(ctx)
        except StepFailed as exc:
            ctx.log(f"\n!!! Pre-check FAILED: {exc}")
            return 1
        # The summary and zip are written when the run reaches the end, not after a single step.
        return run_steps(ctx, steps, finish=None if args.only_step is not None else finish)


if __name__ == "__main__":
    sys.exit(main())
