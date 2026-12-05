"""Cut recordings into fixed-length overlapping windows with one label each."""

from typing import Any

import numpy as np
import pandas as pd


def window_params(window_s: float, overlap: float, sampling_rate_hz: float) -> tuple[int, int]:
    """Return (window length, step) in samples for a window duration and overlap fraction."""
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    size = int(round(window_s * sampling_rate_hz))
    step = max(1, int(round(size * (1 - overlap))))
    return size, step


def make_windows(
    values: np.ndarray,
    sample_labels: np.ndarray,
    size: int,
    step: int,
    label_purity: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slide a window over one recording and keep only clean windows.

    Args:
        values: (n_samples, n_channels) sensor values.
        sample_labels: (n_samples,) label per sample, None for unlabeled samples.
        size: window length in samples.
        step: hop between window starts in samples.
        label_purity: minimum fraction of samples that must carry the majority label.

    A window is dropped if it contains an unlabeled sample, any NaN value, or if its
    majority label covers less than ``label_purity`` of the window. With the default
    1.0 every mixed window is dropped.

    Returns:
        windows (n_windows, size, n_channels), labels (n_windows,), start indices (n_windows,).
    """
    windows, labels, starts = [], [], []
    for start in range(0, len(values) - size + 1, step):
        win_labels = sample_labels[start:start + size]
        if any(lab is None for lab in win_labels):
            continue
        win = values[start:start + size]
        if np.isnan(win).any():
            continue
        names, counts = np.unique(win_labels.astype(str), return_counts=True)
        if counts.max() / size < label_purity:
            continue
        windows.append(win)
        labels.append(str(names[counts.argmax()]))
        starts.append(start)

    n_channels = values.shape[1] if values.ndim == 2 else 0
    if not windows:
        return np.empty((0, size, n_channels)), np.empty(0, dtype=object), np.empty(0, dtype=int)
    return np.stack(windows), np.array(labels, dtype=object), np.array(starts)


def window_recordings(
    recordings: list[dict[str, Any]], cfg: dict[str, Any]
) -> tuple[np.ndarray, pd.DataFrame, list[str]]:
    """Window all recordings.

    Returns:
        windows (n_windows, size, n_channels), metadata DataFrame with one row per window
        (participant_id, trial_id, start_s, label) and the list of channel names.
    """
    size, step = window_params(cfg["window_s"], cfg["overlap"], cfg["sampling_rate_hz"])
    all_windows, meta = [], []
    channels: list[str] = []
    for rec in recordings:
        signals: pd.DataFrame = rec["signals"]
        channels = [c for c in signals.columns if c != "time_s"]
        win, labels, starts = make_windows(
            signals[channels].to_numpy(dtype=float), rec["sample_labels"], size, step, cfg.get("label_purity", 1.0)
        )
        if len(win) == 0:
            continue
        all_windows.append(win)
        meta.append(pd.DataFrame({
            "participant_id": rec["participant_id"],
            "trial_id": rec["trial_id"],
            "start_s": signals["time_s"].to_numpy()[starts],
            "label": labels,
        }))

    if not all_windows:
        raise ValueError("No valid windows. Check labels, NaN channels and window settings.")
    return np.concatenate(all_windows), pd.concat(meta, ignore_index=True), channels
