"""Figures for the group comparisons."""

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd

# Sex: women purple, men teal. Activity level: less active grey, active ochre, so the two comparisons
# never share a colour. All four checked for protanopia, deuteranopia and tritanopia (Machado 2009,
# distance in OKLab x100); markers and hatching are a second encoding for greyscale print.
GROUP_COLORS = ("#9A80C8", "#1F6A85")
ACTIVITY_COLORS = ("#8A8F98", "#D4A72C")
TEXT = "#333333"
GRID = "#e5e5e5"
# Sequential single-hue ramp (light -> dark) for magnitudes, as in the exploration notebook.
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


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
    """Grouped bars: median F1 per activity for each group (error bars = interquartile range).

    Medians as in the per-activity gaps (docs/decisions.md, 2026-12-09). Activities are
    sorted by the size of the median gap between the two groups. Colours follow the group
    (sorted order), not the order of the difference.
    """
    stats = per_person_activity.groupby(["activity", group_col])["f1"].describe()[["25%", "50%", "75%"]].reset_index()
    levels = sorted(stats[group_col].unique())
    medians = stats.pivot(index="activity", columns=group_col, values="50%")
    q1 = stats.pivot(index="activity", columns=group_col, values="25%")
    q3 = stats.pivot(index="activity", columns=group_col, values="75%")
    if len(levels) == 2:
        order = (medians[levels[0]] - medians[levels[1]]).abs().sort_values(ascending=False, kind="stable").index
        medians, q1, q3 = medians.loc[order], q1.loc[order], q3.loc[order]

    x = np.arange(len(medians))
    width = 0.8 / len(levels)
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(medians) + 2), 4.5))
    for i, level in enumerate(levels):
        yerr = np.vstack([medians[level] - q1[level], q3[level] - medians[level]])
        ax.bar(
            x + (i - (len(levels) - 1) / 2) * width, medians[level], width * 0.92,
            yerr=yerr, color=GROUP_COLORS[i % len(GROUP_COLORS)], label=str(level),
            error_kw={"elinewidth": 1, "ecolor": "#666666", "capsize": 2},
        )
    ax.set_xticks(x, medians.index, rotation=35, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 (median over persons, bars = IQR)", color=TEXT)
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


def plot_confusion_matrix(
    confusion: pd.DataFrame, out_path: str | Path, title: str | None = None, note: dict[str, str] | None = None
) -> Path:
    """Row-normalised confusion matrix: each cell is the % of the true activity's windows.

    Rows are labelled with their window count; cells below 0.5 % stay empty so the
    confusions stand out. ``note`` adds text to a row label (e.g. "little data").
    """
    note = note or {}
    totals = confusion.sum(axis=1)
    share = 100 * confusion.div(totals.where(totals > 0), axis=0).fillna(0)
    n = len(confusion)
    fig, ax = plt.subplots(figsize=(0.75 * n + 3.2, 0.6 * n + 1.6))
    ax.imshow(share.to_numpy(), cmap=LinearSegmentedColormap.from_list("blue_ramp", ["#ffffff"] + BLUE_RAMP),
              vmin=0, vmax=100, aspect="equal")
    for i in range(n):
        for j in range(n):
            v = share.iat[i, j]
            if v >= 0.5:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if v >= 50 else TEXT)
    row_labels = [f"{a} (n={totals[a]:.0f}{', ' + note[a] if a in note else ''})" for a in confusion.index]
    ax.set_xticks(range(n), confusion.columns, rotation=40, ha="right")
    ax.set_yticks(range(n), row_labels)
    ax.set_xlabel("Predicted activity", color=TEXT)
    ax.set_ylabel("True activity", color=TEXT)
    ax.set_xticks(np.arange(-0.5, n), minor=True)
    ax.set_yticks(np.arange(-0.5, n), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(colors=TEXT)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title or "Confusion matrix (% of true windows per row)", color=TEXT, loc="left")
    return _save(fig, out_path)


# Poster figures: large text, one colour per group plus a second encoding (hatch, marker)
# so the groups stay distinguishable in greyscale print.
POSTER_RC = {
    "font.size": 16, "axes.titlesize": 19, "axes.labelsize": 17,
    "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 15,
}
POSTER_STYLE = {
    "female": {"label": "Women", "color": GROUP_COLORS[0], "hatch": "", "marker": "o"},
    "male": {"label": "Men", "color": GROUP_COLORS[1], "hatch": "//", "marker": "s"},
    "less_active": {"label": "Less active", "color": ACTIVITY_COLORS[0], "hatch": "", "marker": "o"},
    "active": {"label": "Active", "color": ACTIVITY_COLORS[1], "hatch": "//", "marker": "s"},
}


def plot_poster_group_boxplot(
    per_person: pd.DataFrame, out_path: str | Path, group_col: str = "sex", groups: tuple[str, ...] = ("female", "male"),
    value_col: str = "macro_f1", ylabel: str = "Macro-F1 per person", title: str | None = None,
    note: str | None = None, dpi: int = 300,
) -> Path:
    """Poster boxplot of per-person scores by group with every person as a jittered point.

    Groups differ in colour, hatch and marker shape; the x labels carry n per group.
    """
    data = [per_person.loc[per_person[group_col] == g, value_col].dropna().to_numpy() for g in groups]
    with plt.rc_context(POSTER_RC):
        fig, ax = plt.subplots(figsize=(6.5, 6.5))
        box = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                         medianprops={"color": TEXT, "linewidth": 2.5},
                         whiskerprops={"color": TEXT, "linewidth": 1.5}, capprops={"color": TEXT, "linewidth": 1.5})
        rng = np.random.default_rng(0)
        for i, (patch, values, g) in enumerate(zip(box["boxes"], data, groups)):
            style = POSTER_STYLE[g]
            patch.set(facecolor=style["color"] + "33", edgecolor=style["color"], linewidth=2, hatch=style["hatch"])
            ax.scatter(i + 1 + rng.uniform(-0.15, 0.15, len(values)), values, s=90, marker=style["marker"],
                       color=style["color"], edgecolor="white", linewidth=1.2, zorder=3)
        ax.set_xticks(range(1, len(groups) + 1),
                      [f"{POSTER_STYLE[g]['label']}\n(n = {len(d)})" for g, d in zip(groups, data)])
        ax.set_ylabel(ylabel, color=TEXT)
        if title:
            ax.set_title(title, color=TEXT, loc="left")
        if note:
            fig.text(0.01, 0.01, _wrap(note, fig), fontsize=11, color="#666666", ha="left", va="bottom")
        _style(ax)
        return _save(fig, out_path, dpi=dpi, bottom_margin=0.09 if note else 0.0)


def plot_poster_activity_gap(
    gaps: pd.DataFrame, out_path: str | Path, groups: tuple[str, str] = ("female", "male"),
    title: str | None = None, note: str | None = None, dpi: int = 300,
) -> Path:
    """Poster bar chart: median F1 per activity for two groups, with delta = second - first.

    ``gaps`` comes from ``fairness.activity_median_gaps`` (columns median_f1_<group> and
    delta_f1_<second>_minus_<first>); rows without values for both groups are skipped and
    the order of ``gaps`` is kept (largest gap first).
    """
    first, second = groups
    delta_col = f"delta_f1_{second}_minus_{first}"
    rows = gaps.dropna(subset=[f"median_f1_{first}", f"median_f1_{second}"])
    labels = [a + ("\n(little data)" if n else "") for a, n in zip(rows["activity"], rows["note"] != "")]
    x = np.arange(len(rows))
    width = 0.38
    with plt.rc_context(POSTER_RC):
        fig, ax = plt.subplots(figsize=(max(9, 1.35 * len(rows) + 2.5), 6.8))
        for i, g in enumerate(groups):
            style = POSTER_STYLE[g]
            ax.bar(x + (i - 0.5) * width, rows[f"median_f1_{g}"], width * 0.94, label=style["label"],
                   color=style["color"], hatch=style["hatch"], edgecolor="white", linewidth=0)
        top = rows[[f"median_f1_{first}", f"median_f1_{second}"]].max(axis=1)
        for xi, t, d in zip(x, top, rows[delta_col]):
            ax.text(xi, t + 0.02, f"Δ {d:+.2f}", ha="center", va="bottom", fontsize=13, color=TEXT)
        ax.set_xticks(x, labels, rotation=30, ha="right")
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("Median F1 over persons", color=TEXT)
        if title:
            ax.set_title(title, color=TEXT, loc="left")
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        if note:
            fig.text(0.01, 0.01, _wrap(note, fig), fontsize=11, color="#666666", ha="left", va="bottom")
        _style(ax)
        return _save(fig, out_path, dpi=dpi, bottom_margin=0.07 if note else 0.0)


def plot_model_comparison(
    table: pd.DataFrame, panels: list[dict[str, str]], out_path: str | Path, note: str | None = None, dpi: int = 300,
) -> Path:
    """Dot plot with 95 % CIs: one row per model (column ``label``), one panel per measure.

    Each panel is a dict with ``value``, ``low``, ``high`` (columns of ``table``), ``title`` and
    ``xlabel``; panels with ``zero`` set get a line at 0 (no group gap).
    """
    y = np.arange(len(table))[::-1]
    with plt.rc_context(POSTER_RC):
        fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels) + 2, 0.75 * len(table) + 3), sharey=True)
        for ax, p in zip(np.atleast_1d(axes), panels):
            if p.get("zero"):
                ax.axvline(0, color=TEXT, linewidth=1.2, linestyle="--")
            ax.hlines(y, table[p["low"]], table[p["high"]], color=GROUP_COLORS[0], linewidth=2.5)
            ax.scatter(table[p["value"]], y, s=110, color=GROUP_COLORS[0], edgecolor="white", linewidth=1.5, zorder=3)
            fmt = "{:+.3f}" if p.get("zero") else "{:.3f}"
            for yi, v in zip(y, table[p["value"]]):
                ax.text(v, yi + 0.16, fmt.format(v).replace("-", "−"), ha="center", va="bottom", fontsize=13, color=TEXT,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
            ax.set_ylim(-0.5, len(table) - 0.3)
            ax.set_title(p["title"], color=TEXT, loc="left")
            ax.set_xlabel(p["xlabel"], color=TEXT)
            ax.locator_params(axis="x", nbins=5)
            _style(ax)
            ax.grid(axis="y", visible=False)
            ax.grid(axis="x", color=GRID, linewidth=0.8)
        np.atleast_1d(axes)[0].set_yticks(y, table["label"])
        if note:
            fig.text(0.01, 0.01, _wrap(note, fig), fontsize=11, color="#666666", ha="left", va="bottom")
        return _save(fig, out_path, dpi=dpi, bottom_margin=0.1 if note else 0.0)


def _wrap(note: str, fig: plt.Figure) -> str:
    """Wrap a footnote to the figure width (about 11 characters per inch at 11 pt)."""
    return textwrap.fill(note, width=int(fig.get_figwidth() * 11))


def _save(fig: plt.Figure, out_path: str | Path, dpi: int = 150, bottom_margin: float = 0.0) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, bottom_margin, 1, 1))
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path
