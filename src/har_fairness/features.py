"""Hand-crafted features per window: statistics per axis and per vector magnitude."""

import re

import numpy as np
import pandas as pd
from scipy.stats import iqr

AXIS_PATTERN = re.compile(r"_([xyz])_")


def add_magnitudes(windows: np.ndarray, channels: list[str]) -> tuple[np.ndarray, list[str]]:
    """Append one magnitude channel sqrt(x² + y² + z²) per sensor triple.

    Channels are grouped by name, e.g. ``torso_acc_x_g``, ``torso_acc_y_g`` and
    ``torso_acc_z_g`` give ``torso_acc_mag_g``.
    """
    groups: dict[str, list[int]] = {}
    for i, name in enumerate(channels):
        if AXIS_PATTERN.search(name):
            groups.setdefault(AXIS_PATTERN.sub("_mag_", name, count=1), []).append(i)

    mags, mag_names = [], []
    for name, idx in groups.items():
        if len(idx) == 3:
            mags.append(np.sqrt((windows[:, :, idx] ** 2).sum(axis=2)))
            mag_names.append(name)
    if not mags:
        return windows, list(channels)
    return np.concatenate([windows, np.stack(mags, axis=2)], axis=2), [*channels, *mag_names]


def dominant_frequency(windows: np.ndarray, sampling_rate_hz: float) -> np.ndarray:
    """Frequency (Hz) with the largest FFT amplitude per window and channel, DC excluded."""
    centered = windows - windows.mean(axis=1, keepdims=True)
    spectrum = np.abs(np.fft.rfft(centered, axis=1))
    freqs = np.fft.rfftfreq(windows.shape[1], d=1.0 / sampling_rate_hz)
    return freqs[1:][spectrum[:, 1:, :].argmax(axis=1)]


def drop_axis_channels(
    windows: np.ndarray, channels: list[str], norm_only_joints: list[str] | tuple[str, ...]
) -> tuple[np.ndarray, list[str]]:
    """Remove the x/y/z channels of the given joints and keep their magnitude channels.

    Magnitudes do not change when a sensor is rotated on the body, so a joint in
    ``norm_only_joints`` contributes only rotation-invariant features.
    """
    joint_prefixes = tuple(f"{joint}_" for joint in norm_only_joints)
    keep = [
        i for i, name in enumerate(channels)
        if not (name.startswith(joint_prefixes) and AXIS_PATTERN.search(name))
    ]
    return windows[:, :, keep], [channels[i] for i in keep]


def extract_features(
    windows: np.ndarray,
    channels: list[str],
    sampling_rate_hz: float,
    norm_only_joints: list[str] | tuple[str, ...] = (),
) -> pd.DataFrame:
    """Compute features for every window.

    Per channel (each axis and each magnitude): mean, std, min, max, median, IQR,
    energy (mean of squared values) and dominant frequency.

    Args:
        windows: (n_windows, window_length, n_channels).
        channels: channel names matching the last axis of ``windows``.
        sampling_rate_hz: sampling rate, needed for the dominant frequency.
        norm_only_joints: joints that keep only their magnitude channels (acc and gyro
            norm), so their features do not depend on the sensor's orientation.

    Returns:
        DataFrame with one row per window and columns ``<channel>__<feature>``.
    """
    windows, channels = add_magnitudes(windows, channels)
    if norm_only_joints:
        windows, channels = drop_axis_channels(windows, channels, norm_only_joints)
    stats = {
        "mean": windows.mean(axis=1),
        "std": windows.std(axis=1),
        "min": windows.min(axis=1),
        "max": windows.max(axis=1),
        "median": np.median(windows, axis=1),
        "iqr": iqr(windows, axis=1),
        "energy": (windows ** 2).mean(axis=1),
        "dom_freq": dominant_frequency(windows, sampling_rate_hz),
    }
    columns = {f"{ch}__{feat}": values[:, i] for feat, values in stats.items() for i, ch in enumerate(channels)}
    return pd.DataFrame(columns)
