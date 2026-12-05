"""Figures for the group comparisons."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Two categorical slots (blue, orange), checked for colour-vision-deficiency separation.
GROUP_COLORS = ("#257de0", "#f47230")
TEXT = "#333333"
GRID = "#e5e5e5"


def _style(ax: plt.Axes) -> None:
    """Recessive axes: light horizontal grid, no top/right spines."""
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT)


def plot_activity_f1_by_group(
    per_person_activity: pd.DataFrame, group_col: str, out_path: str | Path, title: str | None = None
) -> Path:
    """Grouped bars: mean F1 per activity for each group (error bars = standard deviation).

    Activities are sorted by the size of the gap between the two groups.
    """
    stats = per_person_activity.groupby(["activity", group_col])["f1"].agg(["mean", "std", "count"]).reset_index()
    levels = sorted(stats[group_col].unique())
    means = stats.pivot(index="activity", columns=group_col, values="mean")
    stds = stats.pivot(index="activity", columns=group_col, values="std")
    if len(levels) == 2:
        order = (means[levels[0]] - means[levels[1]]).abs().sort_values(ascending=False).index
        means, stds = means.loc[order], stds.loc[order]

    x = np.arange(len(means))
    width = 0.8 / len(levels)
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(means) + 2), 4.5))
    for i, level in enumerate(levels):
        ax.bar(
            x + (i - (len(levels) - 1) / 2) * width, means[level], width * 0.92,
            yerr=stds[level], color=GROUP_COLORS[i % len(GROUP_COLORS)], label=str(level),
            error_kw={"elinewidth": 1, "ecolor": "#666666", "capsize": 2},
        )
    ax.set_xticks(x, means.index, rotation=35, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 (mean over persons)", color=TEXT)
    ax.set_title(title or f"F1 per activity by {group_col}", color=TEXT, loc="left")
    ax.legend(frameon=False, title=group_col, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _style(ax)
    return _save(fig, out_path)


def plot_person_f1_boxplot(
    per_person: pd.DataFrame, group_col: str, out_path: str | Path, value_col: str = "macro_f1",
    title: str | None = None,
) -> Path:
    """Boxplot of per-person macro-F1 by group, with every person shown as a dot."""
    levels = sorted(per_person[group_col].dropna().unique())
    data = [per_person.loc[per_person[group_col] == lv, value_col].to_numpy() for lv in levels]

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    box = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False, medianprops={"color": TEXT})
    rng = np.random.default_rng(0)
    for i, (patch, values) in enumerate(zip(box["boxes"], data)):
        color = GROUP_COLORS[i % len(GROUP_COLORS)]
        patch.set(facecolor=color + "40", edgecolor=color)
        ax.scatter(i + 1 + rng.uniform(-0.12, 0.12, len(values)), values, s=28, color=color,
                   edgecolor="white", linewidth=1, zorder=3)
    ax.set_xticks(range(1, len(levels) + 1), [f"{lv}\n(n={len(d)})" for lv, d in zip(levels, data)])
    ax.set_ylabel(f"{value_col} per person (LOSO)", color=TEXT)
    ax.set_title(title or f"Per-person {value_col} by {group_col}", color=TEXT, loc="left")
    _style(ax)
    return _save(fig, out_path)


def _save(fig: plt.Figure, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
