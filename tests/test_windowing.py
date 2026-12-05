"""Tests for windowing and sample labelling with small synthetic signals."""

import numpy as np
import pandas as pd

from har_fairness.load_data import label_samples
from har_fairness.windowing import make_windows, window_params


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
