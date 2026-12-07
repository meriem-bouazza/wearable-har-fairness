"""Load recordings via the shared course repo, participant metadata and synthetic data.

The shared repo (human_activity_recognition_zdd2026) is not an installable package:
its code lives in ``src/pre-processing/`` (hyphenated folder, no ``__init__.py``) and
its modules import each other as top-level modules (``import importer``). We therefore
put that folder on ``sys.path`` at runtime and reuse its loader and synchronizer
instead of copying code. The import is lazy, so tests and ``--synthetic`` runs work
without the shared repo.

A recording is represented as a plain dict:
    trial_id        str, e.g. "20261117_P03_S03_SC01"
    participant_id  str, e.g. "P03"
    signals         DataFrame with ``time_s`` and one column per sensor channel (50 Hz)
    sample_labels   ndarray (object) with one activity label per sample, None if unlabeled
    sync_offset_s   label-file time of the first sync_flip (label-file time - sync_offset_s = time_s)
    excluded_ranges_s  list of (start, end) in time_s whose windows are dropped (excluded_time_ranges)
"""

import contextlib
import io
import math
import re
import sys
import warnings
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

# The participant field also accepts unpadded IDs (P1); parse_trial_id normalises them to P01.
TRIAL_ID_PATTERN = re.compile(r"^(?P<date>\d{8})_(?P<participant>[Pp]\d+)_(?P<session>S\d{2})_(?P<scenario>SC\d{2})$")
PARTICIPANT_ID_PATTERN = re.compile(r"^[Pp]?0*(?P<number>\d+)$")
AXES = ("x", "y", "z")
SENSOR_UNITS = {"acc": "g", "gyro": "dps"}
PARTICIPANT_COLUMNS = ["participant_id", "sex", "age", "height_cm", "handedness", "active_days"]
# Shorter sensor files are treated as missing (the shared flip detection needs > 500 rows).
MIN_SENSOR_SAMPLES = 1000


def channel_names(joints: list[str], sensors: list[str]) -> list[str]:
    """Return sensor column names in the shared repo's format, e.g. ``torso_acc_x_g``."""
    return [f"{j}_{s}_{a}_{SENSOR_UNITS[s]}" for j in joints for s in sensors for a in AXES]


def normalize_participant_id(participant_id: str | int) -> str:
    """Return the canonical participant ID ``P`` + two digits.

    Accepts e.g. "P1", "p1", "1", 1, " P01 " or "P001" and returns "P01".
    IDs above 99 keep all their digits ("P123"). Anything else raises ValueError.
    """
    match = PARTICIPANT_ID_PATTERN.match(str(participant_id).strip())
    if match is None:
        raise ValueError(f"Not a participant ID: {participant_id!r} (expected e.g. P01)")
    return f"P{int(match['number']):02d}"


def parse_trial_id(trial_id: str) -> dict[str, str]:
    """Split a trial ID of the form YYYYMMDD_Pxx_Sxx_SCxx into its fields.

    The participant field is normalised (P1 -> P01), so it matches participants.csv.
    """
    match = TRIAL_ID_PATTERN.match(trial_id)
    if match is None:
        raise ValueError(f"Trial ID does not match YYYYMMDD_Pxx_Sxx_SCxx: {trial_id!r}")
    fields = match.groupdict()
    fields["participant"] = normalize_participant_id(fields["participant"])
    return fields


def find_trials(raw_data_dir: Path) -> list[tuple[Path, str]]:
    """Return (trial folder, trial ID) for every folder in raw_data_dir with a labels file.

    The trial ID is taken from the ``<trial_id>_labels.csv`` file name, not from the
    folder name: in the raw data some folders are named with a different date than
    the files inside (e.g. folder 20261130_P20_S22_SC01 holds 20261201_P20_S22_SC01_*).
    """
    trials = []
    for folder in sorted(p for p in Path(raw_data_dir).iterdir() if p.is_dir()):
        label_files = sorted(folder.glob("*_labels.csv"))
        if len(label_files) != 1:
            if label_files:
                print(f"[skip] {folder.name}: {len(label_files)} label files")
            continue
        trial_id = label_files[0].name.removesuffix("_labels.csv")
        if not TRIAL_ID_PATTERN.match(trial_id):
            print(f"[skip] {folder.name}: unexpected trial ID {trial_id!r}")
            continue
        if trial_id != folder.name:
            print(f"[note] folder {folder.name} contains files named {trial_id}; using {trial_id}")
        trials.append((folder, trial_id))
    return trials


def read_trial_files(
    trial_dir: Path, trial_id: str, joints: list[str], min_samples: int = MIN_SENSOR_SAMPLES
) -> tuple[dict[str, tuple[pd.DataFrame | None, pd.DataFrame | None]], pd.DataFrame, list[str]]:
    """Read labels and acc/gyro CSVs of one trial, in the format of the shared repo's ``load_trial``.

    Same file lookup as ``syncronizer.load_trial``, but with the trial ID from the file
    names (see ``find_trials``). Sensors with fewer than ``min_samples`` rows are set to
    None: the shared ``detect_flip`` raises a KeyError on very short files (P04's
    right_wrist has 384 rows), while None makes ``synchronize_trial`` fill NaN columns.
    """
    trial_dir = Path(trial_dir)
    df_labels = pd.read_csv(trial_dir / f"{trial_id}_labels.csv")
    data: dict[str, tuple[pd.DataFrame | None, pd.DataFrame | None]] = {}
    notes = []
    for joint in joints:
        frames = []
        for sensor in ("acc", "gyro"):
            path = trial_dir / f"{trial_id}_{joint}_{sensor}.csv"
            df = pd.read_csv(path) if path.is_file() else None
            if df is not None and len(df) < min_samples:
                notes.append(f"[{joint}] {sensor} has only {len(df)} rows, treated as missing")
                df = None
            frames.append(df)
        data[joint] = (frames[0], frames[1])
    return data, df_labels, notes


def import_shared_modules(shared_repo_dir: Path) -> tuple[ModuleType, ModuleType]:
    """Import ``syncronizer`` and ``event_exporter`` from the shared repo.

    Note: ``syncronizer`` imports ``importer``, which needs the ``openmovement`` package.
    """
    module_dir = Path(shared_repo_dir) / "src" / "pre-processing"
    if not module_dir.is_dir():
        raise FileNotFoundError(f"Shared repo code not found at {module_dir}. Check shared_repo_dir in config.yaml.")
    if str(module_dir) not in sys.path:
        sys.path.insert(0, str(module_dir))
    import event_exporter  # noqa: PLC0415  (shared repo module, available only after the sys.path change)
    import syncronizer  # noqa: PLC0415

    return syncronizer, event_exporter


def label_samples(time_s: np.ndarray, activity_labels: pd.DataFrame) -> np.ndarray:
    """Assign one activity label to every sample time.

    ``activity_labels`` needs the columns ``label``, ``start_s`` and ``end_s`` on the same
    time axis as ``time_s``. Intervals can be nested (in the raw data ``drinking`` lies
    inside ``sitting``). Rule: the shorter interval wins, so a nested activity keeps its
    own label instead of making every window around it "mixed".
    """
    labels = np.full(len(time_s), None, dtype=object)
    intervals = activity_labels.assign(length=activity_labels["end_s"] - activity_labels["start_s"])
    for _, row in intervals.sort_values("length", ascending=False).iterrows():
        mask = (time_s >= row["start_s"]) & (time_s < row["end_s"])
        labels[mask] = row["label"]
    return labels


def load_recording(
    trial_dir: Path, cfg: dict[str, Any], trial_id: str | None = None, verbose: bool = False
) -> dict[str, Any]:
    """Load, synchronize and label one trial folder using the shared repo's pipeline.

    ``read_trial_files`` reads labels + acc/gyro CSVs per joint (like the shared
    ``load_trial``). Then, from the shared repo: ``synchronize_trial`` aligns all joints
    on a common grid starting at the first ``sync_flip`` (0.0 s) and resamples to
    ``sampling_rate_hz``; ``shift_times_to_sync_flip`` moves the label times onto the same
    axis. Joints that are missing or whose sync flips are not detected come back as NaN
    columns from the shared code.
    """
    syncronizer, event_exporter = import_shared_modules(cfg["shared_repo_dir"])
    trial_dir = Path(trial_dir)
    trial_id = trial_id or trial_dir.name

    # The shared code prints debug output and warnings for every joint; hide them unless verbose.
    out = io.StringIO()
    with contextlib.redirect_stdout(out if not verbose else sys.stdout), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        joints, df_labels, notes = read_trial_files(trial_dir, trial_id, cfg["joints"])
        signals = syncronizer.synchronize_trial(joints, df_labels, target_hz=float(cfg["sampling_rate_hz"]))
    sync_warnings = notes + [str(w.message) for w in caught]

    shifted = event_exporter.shift_times_to_sync_flip(df_labels)
    # Offset applied by the shared code: label-file time minus sync time (= first sync_flip in the label file).
    sync_offset_s = float(df_labels["start_s"].iloc[0] - shifted["start_s"].iloc[0])
    activities = shifted[shifted["type"] == "activity"].dropna(subset=["start_s", "end_s"])
    if cfg.get("activities"):
        activities = activities[activities["label"].isin(cfg["activities"])]
    # Excluded activities are dropped before labelling, so their samples count as
    # unlabelled and every window touching them is discarded (not given a neighbour's label).
    if cfg.get("excluded_activities"):
        activities = activities[~activities["label"].isin(cfg["excluded_activities"])]

    columns = ["time_s", *channel_names(cfg["joints"], cfg["sensors"])]
    signals = signals[columns]
    return {
        "trial_id": trial_id,
        "participant_id": parse_trial_id(trial_id)["participant"],
        "signals": signals,
        "sample_labels": label_samples(signals["time_s"].to_numpy(), activities),
        "sync_warnings": sync_warnings,
        "sync_offset_s": sync_offset_s,
        "excluded_ranges_s": excluded_ranges_for_trial(cfg, trial_id, sync_offset_s),
    }


def excluded_ranges_for_trial(cfg: dict[str, Any], trial_id: str, sync_offset_s: float) -> list[tuple[float, float]]:
    """Return the ``excluded_time_ranges`` of one trial as (start, end) in seconds since the first sync_flip.

    The config gives the ranges in label-file time (the ``start_s`` column of ``*_labels.csv``,
    same clock as the recording protocol); subtracting ``sync_offset_s`` moves them onto the
    ``time_s`` axis of the synchronized signals. ``end_s: null`` means until the end of the
    recording and becomes ``inf``.
    """
    ranges = []
    for entry in cfg.get("excluded_time_ranges") or []:
        if entry["trial_id"] != trial_id:
            continue
        end_s = math.inf if entry.get("end_s") is None else entry["end_s"]
        if end_s <= entry["start_s"]:
            raise ValueError(f"excluded_time_ranges: end_s must be after start_s in {entry}")
        ranges.append((entry["start_s"] - sync_offset_s, end_s - sync_offset_s))
    return ranges


def load_all_recordings(cfg: dict[str, Any], verbose: bool = False) -> list[dict[str, Any]]:
    """Load every trial folder in ``raw_data_dir``.

    Trials of participants in ``cfg["excluded_participants"]`` and trials of sessions
    in ``cfg["excluded_sessions"]`` are skipped (the raw files stay untouched).
    Failing trials are skipped with a message.
    """
    excluded_participants = {normalize_participant_id(p) for p in cfg.get("excluded_participants") or []}
    excluded_sessions = set(cfg.get("excluded_sessions") or [])
    recordings = []
    for trial_dir, trial_id in find_trials(cfg["raw_data_dir"]):
        fields = parse_trial_id(trial_id)
        if fields["participant"] in excluded_participants:
            print(f"[excluded] {trial_id}: participant is in excluded_participants")
            continue
        if fields["session"] in excluded_sessions:
            print(f"[excluded] {trial_id}: session is in excluded_sessions")
            continue
        try:
            rec = load_recording(trial_dir, cfg, trial_id=trial_id, verbose=verbose)
        except Exception as exc:  # one broken trial should not stop the whole run
            print(f"[skip] {trial_id}: {type(exc).__name__}: {exc}")
            continue
        for msg in rec["sync_warnings"]:
            print(f"[warn] {trial_id}: {msg}")
        for start, end in rec["excluded_ranges_s"]:
            until = "end of recording" if math.isinf(end) else f"{end:.1f} s"
            print(f"[excluded] {trial_id}: windows overlapping {start:.1f} s - {until} after the sync flip")
        recordings.append(rec)

    loaded = {rec["trial_id"] for rec in recordings}
    for entry in cfg.get("excluded_time_ranges") or []:
        if entry["trial_id"] not in loaded:
            print(f"[warn] excluded_time_ranges: trial {entry['trial_id']} was not loaded, range not applied")
    return recordings


def load_participants(path: Path) -> pd.DataFrame:
    """Read participants.csv, check the columns and normalise participant IDs (P1 -> P01).

    Raises ValueError if columns are missing or if two rows end up with the same ID
    after normalisation (e.g. "P1" and "P01").
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Create it locally (format: see README and "
            "data/metadata/participants_example.csv)."
        )
    df = pd.read_csv(path, dtype={"participant_id": str})
    missing = [c for c in PARTICIPANT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"participants.csv is missing columns: {missing}")
    df["participant_id"] = df["participant_id"].map(normalize_participant_id)
    duplicates = sorted(df.loc[df["participant_id"].duplicated(), "participant_id"].unique())
    if duplicates:
        raise ValueError(f"participants.csv has duplicate participant IDs after normalisation: {duplicates}")
    df["sex"] = df["sex"].str.strip().str.lower()
    return df


SESSION_COLUMNS = ["session_id", "participant_id", "scenario", "sensor_set", "thigh_slipped"]


def load_sessions(path: Path) -> pd.DataFrame:
    """Read sessions.csv (one row per recording session, local file, not in Git).

    Columns: session_id (Sxx), participant_id (Pxx, normalised), scenario (SC01/SC02),
    sensor_set (A/B) and thigh_slipped (true/false, read as bool). Format: see
    data/metadata/sessions_example.csv.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found (format: data/metadata/sessions_example.csv)")
    df = pd.read_csv(path, dtype=str)
    missing = [c for c in SESSION_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"sessions.csv is missing columns: {missing}")
    df["participant_id"] = df["participant_id"].map(normalize_participant_id)
    flags = df["thigh_slipped"].str.strip().str.lower()
    if not flags.isin(["true", "false"]).all():
        raise ValueError("thigh_slipped must be true or false")
    df["thigh_slipped"] = flags == "true"
    if df["session_id"].duplicated().any():
        raise ValueError("sessions.csv has duplicate session_id values")
    return df


def make_synthetic_dataset(
    cfg: dict[str, Any], n_participants: int = 12, seconds_per_activity: float = 30.0
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Create fake recordings and participant metadata for testing the pipeline.

    Each activity is a sine wave with its own frequency plus noise. The amplitude
    depends on body height and a random per-person factor, and less active people
    get more raw noise, so recognition is not perfect. These are only knobs to
    make the data non-trivial; the group results they produce mean nothing and only
    show that the code runs.
    """
    rng = np.random.default_rng(cfg["random_state"])
    fs = float(cfg["sampling_rate_hz"])
    activities = ["walking", "running", "sitting", "stairs_up", "squats", "wash_hands"]
    freqs = {"walking": 1.8, "running": 2.6, "sitting": 0.1, "stairs_up": 1.6, "squats": 0.5, "wash_hands": 3.0}
    channels = channel_names(cfg["joints"], cfg["sensors"])

    participants = []
    recordings = []
    for i in range(n_participants):
        pid = f"P{i + 1:02d}"
        sex = "female" if i % 2 == 0 else "male"
        height = rng.normal(166 if sex == "female" else 180, 6)
        participants.append({
            "participant_id": pid, "sex": sex, "age": int(rng.integers(19, 30)),
            "height_cm": round(float(height)), "handedness": "right", "active_days": int(rng.integers(0, 8)),
        })

        n = int(seconds_per_activity * fs)
        t = np.arange(n * len(activities)) / fs
        person_gain = rng.normal(1.0, 0.25) * (height / 173)
        noise = 1.0 + 0.15 * (7 - participants[-1]["active_days"])  # less active = noisier (toy effect)
        data = np.empty((len(t), len(channels)))
        for c in range(len(channels)):
            parts = []
            for a in activities:
                f = freqs[a] * rng.normal(1.0, 0.12)
                phase = rng.uniform(0, 2 * np.pi)
                parts.append(person_gain * np.sin(2 * np.pi * f * t[:n] + phase))
            data[:, c] = np.concatenate(parts) + rng.normal(0, noise, len(t))

        signals = pd.DataFrame(data, columns=channels)
        signals.insert(0, "time_s", t)
        recordings.append({
            "trial_id": f"20260101_{pid}_S01_SC01",
            "participant_id": pid,
            "signals": signals,
            "sample_labels": np.repeat(np.array(activities, dtype=object), n),
            "sync_warnings": [],
            "sync_offset_s": 0.0,
            "excluded_ranges_s": [],
        })
    return recordings, pd.DataFrame(participants)
