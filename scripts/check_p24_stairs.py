"""Raw-data check of the stair segments of P24 (S30) against three other persons (#34, no training).

Decision: docs/decisions.md, 2026-12-18 "Influence analysis and P24 check (#34)". Only reads the
recordings. Signals are synchronised with the course repo's code, exactly as the model sees them;
all times are seconds on the clock of the labels file.

Comparison: P05, P15, P22 (same scenario SC01 and sensor set A, stairs recognised well; P22 is close
to P24 in height). Writes into results/real/:
    p24_stairs_signals.png   torso and right_thigh acceleration with the label spans: stairs, and
                             10 s of the walking segments before and after them
    p24_stairs_segments.csv  per labelled segment: length, thigh and torso orientation (mean acc), angle
                             of the thigh sensor to its orientation in the first walking segment,
                             movement strength (SD of |acc|, RMS of the gyroscope), step frequency

Usage:
    uv run python scripts/check_p24_stairs.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # only write image files, never open windows

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from har_fairness import plots  # noqa: E402
from har_fairness.config import load_config  # noqa: E402
from har_fairness.load_data import load_recording  # noqa: E402

TRIALS = ("20261218_P24_S30_SC01", "20261117_P05_S05_SC01", "20261124_P15_S15_SC01", "20261203_P22_S24_SC01")
JOINTS = ("torso", "right_thigh")
SEGMENTS = ("walking", "sitting", "stairs_down", "stairs_up", "jumping_jacks", "squats", "running", "wash_hands")
SPAN_COLORS = {"walking": "#d9d9d9", "stairs_down": "#9dc8f7", "stairs_up": "#f9c7a8"}
AXIS_COLORS = {"x": plots.GROUP_COLORS[0], "y": plots.GROUP_COLORS[1], "z": plots.TEXT}


def cols(joint: str, sensor: str) -> list[str]:
    return [f"{joint}_{sensor}_{a}_{'g' if sensor == 'acc' else 'dps'}" for a in "xyz"]


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))


def peak_frequency(x: np.ndarray, hz: float = 50.0) -> float:
    """Strongest frequency between 0.5 and 4 Hz (zero-padded spectrum)."""
    power = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x)), 4096)) ** 2
    f = np.fft.rfftfreq(4096, 1 / hz)
    band = (f >= 0.5) & (f <= 4)
    return float(f[band][np.argmax(power[band])])


def load(cfg: dict, trial: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    folder = Path(cfg["raw_data_dir"]) / trial
    rec = load_recording(folder, cfg, trial_id=trial)
    signals = rec["signals"].assign(t=rec["signals"]["time_s"] + rec["sync_offset_s"])
    labels = pd.read_csv(folder / f"{trial}_labels.csv")
    return signals, labels[labels["type"] == "activity"].reset_index(drop=True)


def segment_table(signals: pd.DataFrame, labels: pd.DataFrame, trial: str) -> pd.DataFrame:
    rows, reference = [], None
    for _, seg in labels[labels["label"].isin(SEGMENTS)].iterrows():
        part = signals[(signals["t"] >= seg["start_s"]) & (signals["t"] < seg["end_s"])]
        row = {"trial_id": trial, "label": seg["label"], "start_s": seg["start_s"], "end_s": seg["end_s"],
               "duration_s": round(seg["end_s"] - seg["start_s"], 2)}
        for joint in JOINTS:
            acc = part[cols(joint, "acc")].to_numpy()
            mag = np.linalg.norm(acc, axis=1)
            row |= {f"{joint}_acc_{a}": v for a, v in zip("xyz", acc.mean(axis=0))}
            row[f"{joint}_sd_acc"] = mag.std()
            row[f"{joint}_gyro_rms"] = np.sqrt((part[cols(joint, "gyro")].to_numpy() ** 2).sum(axis=1).mean())
            row[f"{joint}_freq_hz"] = peak_frequency(mag)
        thigh = part[cols("right_thigh", "acc")].to_numpy().mean(axis=0)
        reference = thigh if reference is None else reference  # first walking segment
        row["thigh_angle_to_first_walking_deg"] = angle_deg(thigh, reference)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_signals(data: dict[str, tuple[pd.DataFrame, pd.DataFrame]], out_path: Path) -> Path:
    """Per person (row) and joint: 10 s of the last walking before the stairs, the stairs, and 10 s of the
    first walking after them. The walking segments can be minutes away, so they get their own panels."""
    fig, axes = plt.subplots(len(data), 6, figsize=(19, 2.5 * len(data) + 1), sharey=True, squeeze=False,
                             gridspec_kw={"width_ratios": [1, 4, 1] * 2})
    for row, (trial, (signals, labels)) in zip(axes, data.items()):
        stairs = labels[labels["label"].str.startswith("stairs")]
        first, last = stairs["start_s"].min(), stairs["end_s"].max()
        walks = labels[labels["label"] == "walking"]
        before = walks[walks["end_s"] < first].iloc[-1]
        after = walks[walks["start_s"] > last].iloc[0]
        windows = [(before["end_s"] - 10, before["end_s"], "walking before"), (first - 5, last + 5, "stairs"),
                   (after["start_s"], after["start_s"] + 10, "walking after")]
        for i, ax in enumerate(row):
            joint, (start, end, name) = JOINTS[i // 3], windows[i % 3]
            for _, seg in labels.iterrows():
                if seg["end_s"] > start and seg["start_s"] < end and seg["label"] in SPAN_COLORS:
                    ax.axvspan(max(seg["start_s"], start), min(seg["end_s"], end), color=SPAN_COLORS[seg["label"]],
                               alpha=0.55, linewidth=0)
            part = signals[(signals["t"] >= start) & (signals["t"] <= end)]
            for axis, col in zip("xyz", cols(joint, "acc")):
                ax.plot(part["t"], part[col], color=AXIS_COLORS[axis], linewidth=0.8)
            ax.set_xlim(start, end)
            ax.set_xticks(np.arange(np.ceil(start / 10) * 10, end, 10))
            title = f"{trial.split('_')[1]} {joint}: {name}" if i % 3 == 1 else name
            ax.set_title(title, loc="left", fontsize=9, color=plots.TEXT)
            plots._style(ax)
        row[0].set_ylabel("acc (g)")
    for ax in axes[-1][[1, 4]]:
        ax.set_xlabel("time on the clock of the labels file (s)")
    handles = [plt.Line2D([], [], color=c, label=f"acc {a}") for a, c in AXIS_COLORS.items()]
    handles += [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.55, label=f"label {n}") for n, c in SPAN_COLORS.items()]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.03, 0.0), ncol=6, frameon=False, fontsize=9)
    return plots._save(fig, out_path, dpi=200, bottom_margin=0.04)


def main() -> None:
    cfg = load_config()
    out = Path(cfg["results_dir"]) / "real"
    data = {trial: load(cfg, trial) for trial in TRIALS}
    table = pd.concat([segment_table(*data[t], t) for t in TRIALS], ignore_index=True)
    table.round(4).to_csv(out / "p24_stairs_segments.csv", index=False)
    plot_signals(data, out / "p24_stairs_signals.png")
    with pd.option_context("display.width", 260, "display.max_columns", 30, "display.max_rows", 100):
        print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
