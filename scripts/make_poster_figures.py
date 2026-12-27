"""Figures for the Results (and Methods) section of the poster (#46), built from the final results.

No training: every figure reads CSV files written by the final run (#34). Poster: A1 portrait,
two columns of about 270 mm. Figures are drawn at their print size, so the font sizes below are
the printed sizes and the same in every figure: axis labels and tick labels 14 pt, annotations
and legends 12 pt (Arial). Same line widths and colours everywhere, white background, no titles;
the captions are in captions.md, the print sizes in figure_sizes.md.

Reads (from --results-dir, default results/):
    real/per_person_f1.csv, real/{sex,activity5}_summary.csv, real/hard_{sex,activity5}_summary.csv,
    real/{sex,activity5}_sensitivity.csv, real/{sex,activity5}_power_curve.csv,
    real/{sex,activity5}_equivalence_power.csv, real/{sex,activity5}_equivalence_n_grid.csv,
    real/attr_metrics.csv, real/attr_permutation_null.csv, real/subq2_height_comparison.csv,
    real/subq2_bootstrap.csv, real/four_joints/{sex,activity5}_summary.csv,
    balancing/balancing_comparison.csv, model_comparison/model_comparison.csv

Writes into results/poster/ (PNG 300 dpi and SVG, exactly at print size):
    fig0_pipeline            method flow for the Methods section
    fig1_per_person_f1       per-person macro-F1 by sex and by activity level
    fig2_gap_forest          median gaps with 95 % CI, range of the other models, ±0.03 equivalence band
    fig3_power               power to detect a gap at our sample size, power to show equivalence by n
    fig3_power_equivalence   only the right panel of fig3_power, full column width
    fig4_sex_prediction      balanced accuracy for sex: sensor data, height only, chance
    fig5_subq2               sex coefficient of the mixed model with and without height
    captions.md              one short caption per figure
    figure_sizes.md          print width and height of each figure in mm (for PowerPoint)

Usage:
    uv run python scripts/make_poster_figures.py
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # only write image files, never open windows

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

from har_fairness import plots  # noqa: E402

MM = 1 / 25.4  # inch per mm
COLUMN_MM = 270
HALF_MM = 130
PRINT_WIDTH_MM = {"fig0_pipeline": COLUMN_MM, "fig1_per_person_f1": COLUMN_MM, "fig2_gap_forest": COLUMN_MM,
                  "fig3_power": COLUMN_MM, "fig3_power_equivalence": COLUMN_MM, "fig4_sex_prediction": HALF_MM,
                  "fig5_subq2": HALF_MM}
MARGIN = 0.03  # equivalence margin in macro-F1 (docs/decisions.md)
TEXT, MUTED, BAND = plots.TEXT, "#767676", "#e6e6e6"
# One meaning per colour in figures 2-5: sex comparison petrol, activity-level comparison dark ochre
# (darker than the box fill #D4A72C so lines and text stay readable), equivalence band pastel blue;
# axes, chance line and the 0.8 power line stay grey.
SEX_C, ACTIVITY_C = "#1F6A85", "#A8801A"
EQ_BAND, NULL_FILL, NAVY = "#DDE5EE", "#C9D6E3", "#1F2A44"
COLORS = {"sex": SEX_C, "activity": ACTIVITY_C}
TEXT_COLORS = {"sex": SEX_C, "activity": "#8A6A14"}  # darker ochre for text only, readable on white
STYLE = plots.POSTER_STYLE  # women blue / men orange, less active green / active purple; circles vs hatched squares

AXIS_PT = 14  # axis labels and tick labels, printed size
NOTE_PT = 12  # annotations, legends, text in boxes
LW_MAIN = 2.4  # main estimate (main row, medians, Wald CI)
LW_DATA = 1.8  # data lines and CIs
LW_REF = 1.0  # axes, zero lines, reference lines
LW_GRID = 0.6
MARKER = 7  # marker size in pt
RC = {"font.size": NOTE_PT, "axes.labelsize": AXIS_PT, "xtick.labelsize": AXIS_PT, "ytick.labelsize": AXIS_PT,
      "legend.fontsize": NOTE_PT, "axes.edgecolor": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT,
      "ytick.color": TEXT, "text.color": TEXT, "legend.labelcolor": TEXT, "axes.linewidth": LW_REF, "xtick.major.width": LW_REF, "ytick.major.width": LW_REF,
      "figure.facecolor": "white", "axes.facecolor": "white", "svg.fonttype": "none",
      "font.family": ["Arial", "DejaVu Sans"]}
COMPARISONS = {  # name: (prefix of the result files, first group, second group, axis text)
    "sex": ("sex", "female", "male", "men − women"),
    "activity": ("activity5", "less_active", "active", "active − less active"),
}
CAPTIONS = {  # at most 20 words each
    "fig0_pipeline": "Processing steps from the raw sensor data to the group comparison; synchronisation uses the "
                     "course pipeline.",
    "fig1_per_person_f1": "Macro-F1 over 8 activities for each person (points), by sex and by activity level; "
                          "line and number: median.",
    "fig2_gap_forest": "Median gaps with 95 % CI; bar: range of the four other models; grey band: equivalence "
                       "margin ±0.03.",
    "fig3_power": "Left: power to detect a gap with our sample. Right: power to show equivalence by group size.",
    "fig3_power_equivalence": "Power to show equivalence within ±0.03 by persons per group; grey band: our group sizes.",
    "fig4_sex_prediction": "Balanced accuracy for predicting sex from sensor data and from height alone; grey: "
                           "shuffled labels. Null below 0.5: leave-one-person-out artefact.",
    "fig5_subq2": "Sex coefficient of the mixed model with and without body height as covariate, with 95 % CIs.",
}
TITLES = {"fig0_pipeline": "Fig. 0 – Pipeline (Methods)", "fig1_per_person_f1": "Fig. 1 – Macro-F1 per person",
          "fig2_gap_forest": "Fig. 2 – Group gaps", "fig3_power": "Fig. 3 – Power (two panels)",
          "fig3_power_equivalence": "Fig. 3 (alternative) – Power to show equivalence",
          "fig4_sex_prediction": "Fig. 4 – Predicting sex", "fig5_subq2": "Fig. 5 – Body height"}
SIZES_MM: dict[str, tuple[float, float]] = {}  # filled by save(): name -> (width, height) of the written file


def tint(color: str, share: float) -> str:
    """Lighter tint: mix the colour with white (share = part of the original colour)."""
    rgb = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(255 - share * (255 - c)):02x}" for c in rgb)


def minus(text: str) -> str:
    """Typographic minus sign for printed numbers."""
    return text.replace("-", "−")


def fmt_gap(value: float, low: float, high: float) -> str:
    return minus(f"{value:+.3f} [{low:+.3f}, {high:+.3f}]").replace("+", "")


def style_axes(ax: plt.Axes, grid: str | None = None) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=plots.GRID, linewidth=LW_GRID)
        ax.set_axisbelow(True)


def save(fig: plt.Figure, out_dir: Path, name: str) -> list[Path]:
    """Write PNG and SVG at exactly the figure size (no tight bounding box, so the print size stays exact)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    width, height = fig.get_size_inches() / MM
    SIZES_MM[name] = (round(width), round(height))
    paths = [out_dir / f"{name}.png", out_dir / f"{name}.svg"]
    for path in paths:
        fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return paths


def summary_gap(path: Path) -> dict:
    """Median gap, 95 % CI and n from a *_summary.csv of analyze_by_group.py."""
    df = pd.read_csv(path)
    diff = df[df["row"].str.contains("_minus_")].iloc[0]
    return {"gap": diff["median_diff"], "low": diff["median_diff_ci_low"], "high": diff["median_diff_ci_high"],
            "n": int(df["n"].sum())}


# ---------------------------------------------------------------- figure 0: pipeline

def fig0_pipeline(out_dir: Path) -> list[Path]:
    steps = ["4 sensors\nrecorded,\n3 used\n(acc + gyro)", "Synchroni-\nsation\n(course\npipeline)",
             "2 s windows\n(50 %\noverlap)", "Features\n(8 statistics)", "Random\nforest\n(leave-one-\nperson-out)",
             "Macro-F1\nper person", "Group\ncomparison"]
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(COLUMN_MM * MM, 30 * MM))
        ax.set_xlim(0, len(steps))
        ax.set_ylim(0, 1)
        ax.axis("off")
        for i, label in enumerate(steps):
            ax.add_patch(FancyBboxPatch((i + 0.03, 0.03), 0.86, 0.94, boxstyle="round,pad=0,rounding_size=0.06",
                                        facecolor="#EFEFEF", edgecolor="#555555", linewidth=LW_REF))
            ax.text(i + 0.46, 0.5, label, ha="center", va="center", fontsize=NOTE_PT, color=TEXT, linespacing=1.1)
            if i < len(steps) - 1:
                ax.add_patch(FancyArrowPatch((i + 0.89, 0.5), (i + 1.03, 0.5), arrowstyle="-|>", mutation_scale=12,
                                             color=TEXT, linewidth=LW_REF, shrinkA=0, shrinkB=0))
        fig.subplots_adjust(left=0.003, right=0.997, top=1, bottom=0)
        return save(fig, out_dir, "fig0_pipeline")


# ---------------------------------------------------------------- figure 1: per-person macro-F1

def fig1_per_person_f1(results: Path, out_dir: Path) -> list[Path]:
    per_person = pd.read_csv(results / "real" / "per_person_f1.csv")
    panels = [("sex", ("female", "male"), "Sex"), ("activity_level", ("less_active", "active"), "Activity level (≥ 5 days)")]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(COLUMN_MM * MM, 105 * MM), sharey=True)
        rng = np.random.default_rng(0)
        for ax, (col, groups, xlabel) in zip(axes, panels):
            data = [per_person.loc[per_person[col] == g, "macro_f1"].dropna().to_numpy() for g in groups]
            box = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                             medianprops={"color": TEXT, "linewidth": LW_MAIN},
                             whiskerprops={"color": TEXT, "linewidth": LW_REF}, capprops={"color": TEXT, "linewidth": LW_REF})
            for i, (patch, values, g) in enumerate(zip(box["boxes"], data, groups)):
                s = STYLE[g]
                patch.set(facecolor=s["color"] + "26", edgecolor=s["color"], linewidth=LW_DATA, hatch=s["hatch"])
                ax.scatter(i + 1 + rng.uniform(-0.13, 0.13, len(values)), values, s=MARKER ** 2, marker=s["marker"],
                           color=s["color"], edgecolor="white", linewidth=0.8, zorder=3)
                median = np.median(values)
                ax.text(i + 1.29, median, f"{median:.3f}", ha="left", va="center", fontsize=NOTE_PT, color=TEXT)
            ax.set_xticks([1, 2], [f"{STYLE[g]['label']}\n(n = {len(d)})" for g, d in zip(groups, data)])
            ax.set_xlim(0.45, 2.75)
            ax.set_xlabel(xlabel)
            style_axes(ax, grid="y")
        axes[0].set_ylabel("Macro-F1 per person")
        fig.tight_layout(w_pad=2.5)
        return save(fig, out_dir, "fig1_per_person_f1")


# ---------------------------------------------------------------- figure 2: forest plot of all gaps

def gap_rows(results: Path, comparison: str) -> list[dict]:
    prefix, first, second, _ = COMPARISONS[comparison]
    real = results / "real"
    rows = [{"label": "Main analysis", **summary_gap(real / f"{prefix}_summary.csv"), "main": True},
            {"label": "Hard activities only", **summary_gap(real / f"hard_{prefix}_summary.csv")}]
    balancing = pd.read_csv(results / "balancing" / "balancing_comparison.csv")
    grouping = "sex" if comparison == "sex" else "activity_level"
    for training, label in (("windows", "Balanced by windows"), ("participants", "Balanced by persons")):
        r = balancing[(balancing["grouping"] == grouping) & (balancing["training"] == training)].iloc[0]
        rows.append({"label": label, "gap": r["gap"], "low": r["gap_ci_low"], "high": r["gap_ci_high"],
                     "n": int(r["n_first"] + r["n_second"])})
    models = pd.read_csv(results / "model_comparison" / "model_comparison.csv")
    others = models[models["model"] != "random_forest"]  # the main row is the random forest
    col = "gap_sex" if comparison == "sex" else "gap_activity"
    rows.append({"label": "Other models (range)", "gap": float("nan"), "low": others[col].min(),
                 "high": others[col].max(), "n": int(others["n_persons"].min()), "range": True,
                 "n_models": len(others)})
    rows.append({"label": "Four sensors (+ right wrist)", **summary_gap(real / "four_joints" / f"{prefix}_summary.csv")})
    sens = pd.read_csv(real / f"{prefix}_sensitivity.csv").set_index("subset").loc["without_thigh_slipped"]
    rows.append({"label": "Without slipped thigh sensors", "gap": sens.filter(like="median_diff_").iloc[0],
                 "low": sens["median_diff_ci_low"], "high": sens["median_diff_ci_high"],
                 "n": int(sens[f"n_{first}"] + sens[f"n_{second}"])})
    return rows


def fig2_gap_forest(results: Path, out_dir: Path, n_all: int) -> list[Path]:
    blocks = [(c, gap_rows(results, c)) for c in COMPARISONS]
    n_rows = sum(len(rows) + 1 for _, rows in blocks)
    row_mm, top_mm, bottom_mm = 8, 6, 19
    height_mm = top_mm + bottom_mm + row_mm * (n_rows + 0.3)
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(COLUMN_MM * MM, height_mm * MM))
        header_x = blended_transform_factory(fig.transFigure, ax.transData)
        y, ticks, labels = n_rows, [], []
        for comparison, rows in blocks:
            header = "Sex (men − women)" if comparison == "sex" else "Activity level (active − less active)"
            y -= 0.35
            ax.text(0.004, y, header, transform=header_x, ha="left", va="center", fontsize=AXIS_PT,
                    fontweight="bold", color=TEXT)
            y -= 1.0  # one full row between heading and first row, same in both blocks
            color = COLORS[comparison]
            for r in rows:
                label = r["label"] + (f" (n = {r['n']})" if r["n"] != n_all else "")
                ticks.append(y)
                labels.append(label)
                main = r.get("main", False)
                if r.get("range", False):  # thin bar from the smallest to the largest model gap, no CI
                    ax.barh(y, r["high"] - r["low"], left=r["low"], height=0.2, color=tint(color, 0.5), linewidth=0)
                    value = minus(f"{r['low']:+.3f} to {r['high']:+.3f}").replace("+", "")
                else:
                    ax.hlines(y, r["low"], r["high"], color=color, linewidth=LW_MAIN if main else LW_DATA)
                    ax.plot(r["gap"], y, marker="D" if main else "o", markersize=MARKER + 1 if main else MARKER,
                            color=color, markeredgecolor="white", markeredgewidth=0.8, zorder=3)
                    value = fmt_gap(r["gap"], r["low"], r["high"])
                ax.text(1.02, y, value, transform=ax.get_yaxis_transform(), ha="left", va="center",
                        fontsize=NOTE_PT, color=TEXT_COLORS[comparison], fontweight="bold" if main else "normal")
                y -= 1
        ax.fill_betweenx([y + 0.4, n_rows], -MARGIN, MARGIN, color=EQ_BAND, zorder=0, linewidth=0)
        ax.vlines(0, y + 0.4, n_rows, color=TEXT, linewidth=LW_REF, zorder=1)
        ax.text(0, n_rows + 0.05, f"±{MARGIN}", ha="center", va="bottom", fontsize=NOTE_PT, color=MUTED)
        ax.text(1.02, n_rows + 0.05, "Median gap [95 % CI]", transform=ax.get_yaxis_transform(), ha="left",
                va="bottom", fontsize=NOTE_PT, color=MUTED)
        ax.set_yticks(ticks, labels)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(y + 0.4, n_rows + 0.7)
        ax.set_xlabel("Gap in median macro-F1 per person")
        style_axes(ax)
        ax.spines["left"].set_visible(False)
        fig.subplots_adjust(left=0.375, right=0.775, top=1 - top_mm / height_mm, bottom=bottom_mm / height_mm)
        return save(fig, out_dir, "fig2_gap_forest")


# ---------------------------------------------------------------- figure 3: power

LINES = {"sex": "-", "activity": "--"}
NAMES = {"sex": "Sex", "activity": "Activity level"}


def equivalence_panel(ax: plt.Axes, real: Path, wide: bool) -> None:
    """Power to show equivalence within the margin by persons per group, our group sizes marked."""
    for comparison, (prefix, *_ignored) in COMPARISONS.items():
        grid = pd.read_csv(real / f"{prefix}_equivalence_n_grid.csv")
        ax.plot(grid["n_per_group"], grid["power_both"], color=COLORS[comparison], linestyle=LINES[comparison], linewidth=LW_DATA,
                label=NAMES[comparison])
        reached = grid[grid["power_both"] >= 0.8]
        if len(reached):
            n80 = int(reached["n_per_group"].iloc[0])
            # the two dots lie almost on top of each other: smaller markers, activity hollow and drawn on top
            hollow = comparison == "activity"
            ax.plot(n80, 0.8, marker="o", color=COLORS[comparison], markersize=MARKER - 1.5,
                    markerfacecolor="white" if hollow else COLORS[comparison], markeredgewidth=LW_DATA if hollow else 1,
                    zorder=4 if hollow else 3)
            text = f"{NAMES[comparison]}:{' ' if wide else chr(10)}≈ {n80} per group"  # smallest simulated n with 80 % power
            # labels in the empty area below the curves (right of the dots, power < 0.8), thin leader to the dot
            where = ((95, 0.66) if comparison == "sex" else (95, 0.54)) if wide else \
                ((95, 0.68) if comparison == "sex" else (95, 0.46))
            ax.annotate(text, (n80, 0.8), xytext=where, textcoords="data", ha="left", va="top", fontsize=NOTE_PT,
                        color=TEXT_COLORS[comparison], arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": LW_REF,
                                                "shrinkA": 2, "shrinkB": 5, "relpos": (0, 0.5)})
    per_person = pd.read_csv(real / "per_person_f1.csv")
    sizes = sorted(set(per_person["sex"].value_counts()) | set(per_person["activity_level"].value_counts()))
    ax.axvspan(min(sizes), max(sizes), color=BAND, zorder=0, linewidth=0)  # grey: pastel blue means equivalence only
    ax.text(max(sizes) + 4, 0.98, f"our groups\n(n = {min(sizes)}–{max(sizes)})", ha="left", va="top",
            fontsize=NOTE_PT, color="#444444")
    ax.axhline(0.8, color=MUTED, linewidth=LW_REF, linestyle=":")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(0, 200)
    ax.set_xlabel("Persons per group")
    ax.set_ylabel(f"Power to show\nequivalence (±{MARGIN})")
    ax.legend(frameon=False, loc="lower right")
    style_axes(ax)


def fig3_power(results: Path, out_dir: Path) -> list[Path]:
    real = results / "real"
    with plt.rc_context(RC):
        fig, (left, right) = plt.subplots(1, 2, figsize=(COLUMN_MM * MM, 100 * MM))
        for comparison, (prefix, *_ignored) in COMPARISONS.items():
            curve = pd.read_csv(real / f"{prefix}_power_curve.csv")
            mde = pd.read_csv(real / f"{prefix}_equivalence_power.csv").set_index("quantity").loc["delta_f1", "value"]
            left.plot(curve["delta"], curve["power"], color=COLORS[comparison], linestyle=LINES[comparison], linewidth=LW_DATA,
                      label=NAMES[comparison])
            left.plot([mde], [0.8], marker="o", color=COLORS[comparison], markersize=MARKER, zorder=3)
            left.annotate(f"{NAMES[comparison]}: {mde:.3f}", (mde, 0.8),
                          xytext=(8, -8) if comparison == "sex" else (14, -30), textcoords="offset points",
                          va="top", fontsize=NOTE_PT, color=TEXT_COLORS[comparison])
        left.axvspan(0, MARGIN, color=EQ_BAND, zorder=0, linewidth=0)
        left.text(MARGIN / 2, 0.98, f"gap\n< {MARGIN}", ha="center", va="top", fontsize=NOTE_PT, color=MUTED)
        left.axhline(0.8, color=MUTED, linewidth=LW_REF, linestyle=":")
        left.set_xlim(0, 0.15)
        left.set_ylim(0, 1.02)
        left.set_xlabel("True gap in macro-F1")
        left.set_ylabel("Power to detect a gap\n(Mann-Whitney U, α = 0.05)")
        style_axes(left)
        equivalence_panel(right, real, wide=False)
        fig.tight_layout(w_pad=3)
        return save(fig, out_dir, "fig3_power")


def fig3_power_equivalence(results: Path, out_dir: Path) -> list[Path]:
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(COLUMN_MM * MM, 90 * MM))
        equivalence_panel(ax, results / "real", wide=True)
        fig.tight_layout()
        return save(fig, out_dir, "fig3_power_equivalence")


# ---------------------------------------------------------------- figure 4: sex prediction

def fig4_sex_prediction(results: Path, out_dir: Path) -> list[Path]:
    real = results / "real"
    metrics = pd.read_csv(real / "attr_metrics.csv")
    metrics = metrics[metrics["target"] == "sex"].set_index("model")
    null_path = real / "attr_permutation_null.csv"
    handles = []
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(HALF_MM * MM, 90 * MM))
        if null_path.is_file():
            null = pd.read_csv(null_path)
            null = null[(null["target"] == "sex") & (null["scope"] == "all")]["balanced_accuracy"].dropna()
            if len(null):
                ax.hist(null, bins=np.linspace(0, 1, 26), color=NULL_FILL, edgecolor="white", linewidth=LW_GRID,
                        weights=np.full(len(null), 1 / len(null)), zorder=0)
                handles.append(Patch(facecolor=NULL_FILL, edgecolor="none",
                                     label=f"Permutation null (sensor data, {len(null)} runs)"))
        top = ax.get_ylim()[1] if ax.get_ylim()[1] > 0.05 else 0.3
        ax.axvline(0.5, color=MUTED, linewidth=LW_REF, linestyle="--")
        handles.append(plt.Line2D([], [], color=MUTED, linewidth=LW_REF, linestyle="--", label="Chance (0.5)"))
        marks = [("rf_perm_trees", "Sensor data", "o", 1.0), ("height_logreg", "Height only", "s", 1.75)]
        for model, label, marker, level in marks:
            if model not in metrics.index:
                continue
            m = metrics.loc[model]
            color = SEX_C if model == "rf_perm_trees" else NAVY
            x = m["balanced_accuracy"]
            ax.plot([x] * 2, [0, top * level], color=color, linewidth=LW_DATA)
            ax.plot(x, top * level, marker=marker, color=color, markersize=MARKER)
            text_x = x
            if model == "rf_perm_trees" and "height_logreg" in metrics.index:
                # centre the label between the chance line and the height stem, so it touches neither
                text_x = (0.5 + metrics.loc["height_logreg", "balanced_accuracy"]) / 2 if x > 0.5 else x
            ax.text(text_x, top * level + top * 0.1, f"{label}\n{x:.2f}, p = {m['p_balanced_accuracy']:.3f}",
                    ha="center", va="bottom", fontsize=NOTE_PT, color=color)
        ax.set_ylim(0, top * 2.5)
        ax.set_xlim(0, 1)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Balanced accuracy for sex")
        ax.legend(handles=handles, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=1,
                  borderaxespad=0.2, handlelength=1.6)
        style_axes(ax)
        fig.tight_layout()
        return save(fig, out_dir, "fig4_sex_prediction")


# ---------------------------------------------------------------- figure 5: sub-question 2

def fig5_subq2(results: Path, out_dir: Path) -> list[Path]:
    real = results / "real"
    comp = pd.read_csv(real / "subq2_height_comparison.csv").set_index("model").loc["mixed"]
    boot = pd.read_csv(real / "subq2_bootstrap.csv").set_index("term")
    rows = [("With height", comp["sex_with_height"], (comp["ci_low_with_height"], comp["ci_high_with_height"]),
             (boot.loc["male", "boot_ci_low"], boot.loc["male", "boot_ci_high"]) if "male" in boot.index else None),
            ("Without height", comp["sex_without_height"],
             (comp["ci_low_without_height"], comp["ci_high_without_height"]), None)]
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(HALF_MM * MM, 66 * MM))
        for y, (label, est, wald, bootstrap) in zip((1, 0), rows):
            if bootstrap is not None:
                ax.hlines(y - 0.2, *bootstrap, color=tint(SEX_C, 0.6), linewidth=LW_DATA, linestyle=(0, (1, 1.5)))
            ax.hlines(y, *wald, color=SEX_C, linewidth=LW_MAIN)
            ax.plot(est, y, "D", color=SEX_C, markersize=MARKER, markeredgecolor="white")
            ax.text(est + 0.004, y + 0.12, minus(f"{est:.3f}"), ha="left", va="bottom", fontsize=NOTE_PT, color=SEX_C)
        ax.axvline(0, color=TEXT, linewidth=LW_REF)
        ax.set_yticks([1, 0], [r[0] for r in rows])
        ax.set_ylim(-0.6, 1.55)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Sex coefficient (men − women)")
        handles = [plt.Line2D([], [], color=SEX_C, linewidth=LW_MAIN, label="95 % Wald CI"),
                   plt.Line2D([], [], color=tint(SEX_C, 0.6), linewidth=LW_DATA, linestyle=(0, (1, 1.5)),
                                 label="95 % bootstrap CI")]
        ax.legend(handles=handles, frameon=False, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2,
                  handlelength=1.6, columnspacing=1.2)
        style_axes(ax)
        ax.spines["left"].set_visible(False)
        fig.tight_layout()
        return save(fig, out_dir, "fig5_subq2")


# ---------------------------------------------------------------- captions and sizes

def write_captions(results: Path, out_dir: Path) -> Path:
    per_person = pd.read_csv(results / "real" / "per_person_f1.csv")
    sex = per_person["sex"].value_counts()
    act = per_person["activity_level"].value_counts()
    lines = ["# Poster figure captions (#46)", "",
             f"Final run (#34): {len(per_person)} persons ({sex.get('female', 0)} women / {sex.get('male', 0)} men; "
             f"{act.get('active', 0)} active / {act.get('less_active', 0)} less active). Print sizes: figure_sizes.md.",
             ""]
    lines += [f"**{TITLES[name]}.** {caption}" + "\n" for name, caption in CAPTIONS.items()]
    path = out_dir / "captions.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_figure_sizes(out_dir: Path) -> Path:
    lines = ["# Poster figure sizes (#46)", "",
             "Each figure is drawn at its print size: insert the PNG (300 dpi) or SVG into PowerPoint and set",
             "width and height to exactly these values (Format > Size, aspect ratio locked). Then all text prints",
             "at the same size: axis and tick labels 14 pt, annotations and legends 12 pt.", "",
             "| Figure | File | Width (mm) | Height (mm) |", "|---|---|---|---|"]
    for name, (width, height) in SIZES_MM.items():
        lines.append(f"| {TITLES[name]} | {name}.png / .svg | {width} | {height} |")
    path = out_dir / "figure_sizes.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run(results: Path, out_dir: Path) -> list[Path]:
    n_all = len(pd.read_csv(results / "real" / "per_person_f1.csv"))
    SIZES_MM.clear()
    paths = []
    paths += fig0_pipeline(out_dir)
    paths += fig1_per_person_f1(results, out_dir)
    paths += fig2_gap_forest(results, out_dir, n_all)
    paths += fig3_power(results, out_dir)
    paths += fig3_power_equivalence(results, out_dir)
    paths += fig4_sex_prediction(results, out_dir)
    paths += fig5_subq2(results, out_dir)
    paths.append(write_captions(results, out_dir))
    paths.append(write_figure_sizes(out_dir))
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=Path("results"), help="folder with real/, balancing/, ...")
    parser.add_argument("--out-dir", type=Path, default=None, help="default: <results-dir>/poster")
    args = parser.parse_args()
    for path in run(args.results_dir, args.out_dir or args.results_dir / "poster"):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
