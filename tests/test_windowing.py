"""Tests for windowing and sample labelling with small synthetic signals."""

import numpy as np
import pandas as pd

from har_fairness.load_data import excluded_ranges_for_trial, label_samples
from har_fairness.windowing import make_windows, window_params, window_recordings


def test_window_params_overlap() -> None:
    assert window_params(2.0, 0.5, 50) == (100, 50)
    assert window_params(2.0, 0.0, 50) == (100, 100)


def test_pure_windows_are_kept_and_labelled() -> None:
    values = np.arange(400, dtype=float).reshape(200, 2)
    labels = np.array(["walking"] * 100 + ["sitting"] * 100, dtype=object)

    windows, win_labels, starts = make_windows(values, labels, size=50, step=25)

    # Starts 0..150 step 25 = 7 windows; the one starting at 75 crosses the boundary.
    assert list(starts) == [0, 25, 50, 100, 125, 150]
    assert list(win_labels) == ["walking"] * 3 + ["sitting"] * 3
    assert windows.shape == (6, 50, 2)
    np.testing.assert_array_equal(windows[1], values[25:75])


def test_unlabelled_and_nan_windows_are_dropped() -> None:
    values = np.ones((150, 1))
    values[120, 0] = np.nan
    labels = np.array(["walking"] * 150, dtype=object)
    labels[10] = None

    _, win_labels, starts = make_windows(values, labels, size=50, step=50)

    assert list(starts) == [50]  # window 0 has a None label, window 100 has a NaN
    assert list(win_labels) == ["walking"]


def test_majority_label_with_lower_purity() -> None:
    values = np.zeros((100, 1))
    labels = np.array(["walking"] * 80 + ["sitting"] * 20, dtype=object)

    _, strict, _ = make_windows(values, labels, size=100, step=100, label_purity=1.0)
    _, lenient, _ = make_windows(values, labels, size=100, step=100, label_purity=0.8)

    assert len(strict) == 0
    assert list(lenient) == ["walking"]


def test_nested_activity_overrides_parent() -> None:
    time_s = np.arange(0, 10, 0.5)
    intervals = pd.DataFrame({
        "label": ["sitting", "drinking"],
        "start_s": [0.0, 4.0],
        "end_s": [10.0, 6.0],
    })

    labels = label_samples(time_s, intervals)

    assert labels[time_s == 3.5][0] == "sitting"
    assert set(labels[(time_s >= 4.0) & (time_s < 6.0)]) == {"drinking"}
    assert labels[time_s == 6.0][0] == "sitting"


def _recording(n_samples: int, fs: float, ranges: list[tuple[float, float]]) -> dict:
    return {
        "trial_id": "20260101_P01_S01_SC01",
        "participant_id": "P01",
        "signals": pd.DataFrame({"time_s": np.arange(n_samples) / fs, "a": np.zeros(n_samples)}),
        "sample_labels": np.array(["walking"] * n_samples, dtype=object),
        "excluded_ranges_s": ranges,
    }


def test_windows_overlapping_an_excluded_range_are_dropped() -> None:
    cfg = {"window_s": 2.0, "overlap": 0.5, "sampling_rate_hz": 10, "label_purity": 1.0}
    # 10 s at 10 Hz -> windows start at 0, 1, ..., 8 s and cover [start, start + 2 s).
    _, meta, _ = window_recordings([_recording(100, 10, [(4.5, 5.0)])], cfg)

    # Windows starting at 3 and 4 s overlap 4.5-5.0 s; the one starting at 5 s does not.
    assert list(meta["start_s"]) == [0, 1, 2, 5, 6, 7, 8]
    np.testing.assert_allclose(meta["end_s"] - meta["start_s"], 2.0)


def test_excluded_range_in_label_file_time_is_shifted_to_sync_time() -> None:
    cfg = {"excluded_time_ranges": [
        {"trial_id": "20260101_P06_S06_SC01", "start_s": 650, "end_s": 705},
        {"trial_id": "20260101_P07_S07_SC01", "start_s": 1, "end_s": 2},
    ]}

    ranges = excluded_ranges_for_trial(cfg, "20260101_P06_S06_SC01", sync_offset_s=114.8)

    assert len(ranges) == 1
    np.testing.assert_allclose(ranges[0], (535.2, 590.2))


def test_open_ended_range_drops_everything_until_the_end_of_the_recording() -> None:
    cfg = {
        "window_s": 2.0, "overlap": 0.5, "sampling_rate_hz": 10, "label_purity": 1.0,
        "excluded_time_ranges": [{"trial_id": "20260101_P01_S01_SC01", "start_s": 15.5, "end_s": None}],
    }
    # Label-file time 15.5 s with the first sync_flip at 10 s -> 5.5 s after the sync flip.
    ranges = excluded_ranges_for_trial(cfg, "20260101_P01_S01_SC01", sync_offset_s=10.0)
    _, meta, _ = window_recordings([_recording(100, 10, ranges)], cfg)

    assert ranges == [(5.5, np.inf)]
    # Windows cover [start, start + 2 s): the one starting at 3 s ends at 5 s and is kept,
    # the one starting at 4 s reaches into 5.5 s and every later window is dropped.
    assert list(meta["start_s"]) == [0, 1, 2, 3]
