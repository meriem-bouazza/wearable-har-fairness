"""Figures for the Results (and Methods) section of the poster (#46), built from the final results.

No training: every figure reads CSV files written by the final run (#34). Poster: A1 portrait,
two columns of about 270 mm. Figures are drawn at their print size, so the font sizes below are
the printed sizes (axis labels 13 pt, tick labels 12 pt). No titles inside the figures; the
captions are in captions.md.

Reads (from --results-dir, default results/):
    real/per_person_f1.csv, real/{sex,activity5}_summary.csv, real/hard_{sex,activity5}_summary.csv,
    real/{sex,activity5}_sensitivity.csv, real/{sex,activity5}_power_curve.csv,
    real/{sex,activity5}_equivalence_power.csv, real/{sex,activity5}_equivalence_n_grid.csv,
    real/attr_metrics.csv, real/attr_permutation_null.csv, real/subq2_height_comparison.csv,
    real/subq2_bootstrap.csv, real/four_joints/{sex,activity5}_summary.csv,
    balancing/balancing_comparison.csv, model_comparison/model_comparison.csv

Writes into results/poster/ (PNG 300 dpi and SVG, print width in mm in PRINT_WIDTH_MM):
    fig0_pipeline         method flow for the Methods section
    fig1_per_person_f1    per-person macro-F1 by sex and by activity level
    fig2_gap_forest       all median gaps with 95 % CI and the ±0.03 equivalence band
    fig3_power            power to detect a gap at our sample size, power to show equivalence by n
    fig4_sex_prediction   balanced accuracy for sex: sensor data, height only, chance
    fig5_subq2            sex coefficient of the mixed model with and without height
    captions.md           one short factual caption per figure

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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from har_fairness import plots  # noqa: E402

MM = 1 / 25.4  # inch per mm
COLUMN_MM = 270
HALF_MM = 130
PRINT_WIDTH_MM = {"fig0_pipeline": COLUMN_MM, "fig1_per_person_f1": COLUMN_MM, "fig2_gap_forest": COLUMN_MM,
                  "fig3_power": COLUMN_MM, "fig4_sex_prediction": HALF_MM, "fig5_subq2": HALF_MM}
MARGIN = 0.03  # equivalence margin in macro-F1 (docs/decisions.md)
TEXT, MUTED, BAND = plots.TEXT, "#767676", "#e6e6e6"
STYLE = plots.POSTER_STYLE  # women blue / men orange, less active green / active purple; circles vs hatched squares
RC = {"font.size": 12, "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12,
      "legend.fontsize": 12, "axes.edgecolor": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT,
      "ytick.color": TEXT, "svg.fonttype": "none", "font.family": "DejaVu Sans"}
COMPARISONS = {  # name: (prefix of the result files, first group, second group, axis text)
    "sex": ("sex", "female", "male", "men − women"),
    "activity": ("activity5", "less_active", "active", "active − less active"),
}


def minus(text: str) -> str:
    """Typographic minus sign for printed numbers."""
    return text.replace("-", "−")


def fmt_gap(value: float, low: float, high: float) -> str:
    return minus(f"{value:+.3f} [{low:+.3f}, {high:+.3f}]").replace("+", "")


def style_axes(ax: plt.Axes, grid: str | None = None) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=plots.GRID, linewidth=0.6)
        ax.set_axisbelow(True)


def save(fig: plt.Figure, out_dir: Path, name: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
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
    steps = ["4 sensors\nrecorded, 3 used\n(acc + gyro)", "Synchronisation\n(course pipeline)", "2 s windows\n(50 % overlap)",
             "Features\n(8 statistics)", "Random forest\n(leave-one-\nperson-out)", "Macro-F1\nper person",
             "Group\ncomparison"]
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(COLUMN_MM * MM, 21 * MM))
        ax.set_xlim(0, len(steps))
        ax.set_ylim(0, 1)
        ax.axis("off")
        for i, label in enumerate(steps):
            ax.add_patch(FancyBboxPatch((i + 0.06, 0.04), 0.80, 0.92, boxstyle="round,pad=0,rounding_size=0.06",
                                        facecolor=plots.BLUE_RAMP[0], edgecolor=plots.BLUE_RAMP[4], linewidth=1.2))
            ax.text(i + 0.46, 0.5, label, ha="center", va="center", fontsize=9.5, color=TEXT, linespacing=1.15)
            if i < len(steps) - 1:
                ax.add_patch(FancyArrowPatch((i + 0.87, 0.5), (i + 1.05, 0.5), arrowstyle="-|>", mutation_scale=12,
                                             color=TEXT, linewidth=1.2))
        fig.subplots_adjust(left=0.005, right=0.995, top=1, bottom=0)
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
                             medianprops={"color": TEXT, "linewidth": 2.4},
                             whiskerprops={"color": TEXT, "linewidth": 1.1}, capprops={"color": TEXT, "linewidth": 1.1})
            for i, (patch, values, g) in enumerate(zip(box["boxes"], data, groups)):
                s = STYLE[g]
                patch.set(facecolor=s["color"] + "26", edgecolor=s["color"], linewidth=1.6, hatch=s["hatch"])
                ax.scatter(i + 1 + rng.uniform(-0.13, 0.13, len(values)), values, s=34, marker=s["marker"],
                           color=s["color"], edgecolor="white", linewidth=0.8, zorder=3)
                median = np.median(values)
                ax.text(i + 1.29, median, f"{median:.3f}", ha="left", va="center", fontsize=11, color=TEXT)
            ax.set_xticks([1, 2], [f"{STYLE[g]['label']}\n(n = {len(d)})" for g, d in zip(groups, data)])
            ax.set_xlim(0.45, 2.75)
            ax.set_xlabel(xlabel)
            style_axes(ax, grid="y")
        axes[0].set_ylabel("Macro-F1 per person (8 activities)")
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
    for training, label in (("windows", "Balanced by windows"), ("participants", "Balanced by participants")):
        r = balancing[(balancing["grouping"] == grouping) & (balancing["training"] == training)].iloc[0]
        rows.append({"label": label, "gap": r["gap"], "low": r["gap_ci_low"], "high": r["gap_ci_high"],
                     "n": int(r["n_first"] + r["n_second"])})
    models = pd.read_csv(results / "model_comparison" / "model_comparison.csv")
    col = "gap_sex" if comparison == "sex" else "gap_activity"
    for _, m in models[models["model"] != "random_forest"].iterrows():  # the main row is the random forest
        rows.append({"label": f"Model: {m['label']}", "gap": m[col], "low": m[f"{col}_ci_low"], "high": m[f"{col}_ci_high"],
                     "n": int(m["n_persons"])})
    rows.append({"label": "Four joints (+ right wrist)", **summary_gap(real / "four_joints" / f"{prefix}_summary.csv")})
    sens = pd.read_csv(real / f"{prefix}_sensitivity.csv").set_index("subset").loc["without_thigh_slipped"]
    rows.append({"label": "Without slipped thigh sensors", "gap": sens.filter(like="median_diff_").iloc[0],
                 "low": sens["median_diff_ci_low"], "high": sens["median_diff_ci_high"],
                 "n": int(sens[f"n_{first}"] + sens[f"n_{second}"])})
    return rows


def fig2_gap_forest(results: Path, out_dir: Path, n_all: int) -> list[Path]:
    blocks = [(c, gap_rows(results, c)) for c in COMPARISONS]
    n_rows = sum(len(rows) + 1 for _, rows in blocks)
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(COLUMN_MM * MM, (22 + 7.6 * n_rows) * MM))
        y, ticks, labels = n_rows, [], []
        for comparison, rows in blocks:
            header = "Sex (men − women)" if comparison == "sex" else "Activity level (active − less active)"
            y -= 0.35
            ax.text(-0.012, y, header, transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=12.5, fontweight="bold", color=TEXT)
            y -= 0.65
            for r in rows:
                label = r["label"] + (f" (n = {r['n']})" if r["n"] != n_all else "")
                ticks.append(y)
                labels.append(label)
                main = r.get("main", False)
                ax.hlines(y, r["low"], r["high"], color=TEXT, linewidth=2.2 if main else 1.4)
                ax.scatter(r["gap"], y, s=58 if main else 34, marker="D" if main else "o", color=TEXT,
                           edgecolor="white", linewidth=0.8, zorder=3)
                ax.text(1.01, y, fmt_gap(r["gap"], r["low"], r["high"]), transform=ax.get_yaxis_transform(),
                        ha="left", va="center", fontsize=10.5, color=TEXT, fontweight="bold" if main else "normal")
                y -= 1
        ax.fill_betweenx([y + 0.4, n_rows], -MARGIN, MARGIN, color=BAND, zorder=0, linewidth=0)
        ax.vlines(0, y + 0.4, n_rows, color=TEXT, linewidth=1, zorder=1)
        ax.text(0, n_rows + 0.05, f"±{MARGIN}", ha="center", va="bottom", fontsize=10.5, color=MUTED)
        ax.text(1.01, n_rows + 0.05, "Median gap [95 % CI]", transform=ax.get_yaxis_transform(), ha="left",
                va="bottom", fontsize=10.5, color=MUTED)
        ax.set_yticks(ticks, labels, fontsize=11)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(y + 0.4, n_rows + 0.7)
        ax.set_xlabel("Gap in median macro-F1 per person (men − women; active − less active)")
        style_axes(ax)
        ax.spines["left"].set_visible(False)
        fig.subplots_adjust(left=0.36, right=0.76, top=0.98, bottom=17 / (22 + 7.6 * n_rows))
        return save(fig, out_dir, "fig2_gap_forest")


# ---------------------------------------------------------------- figure 3: power

def fig3_power(results: Path, out_dir: Path) -> list[Path]:
    real = results / "real"
    lines = {"sex": "-", "activity": "--"}
    names = {"sex": "Sex", "activity": "Activity level"}
    with plt.rc_context(RC):
        fig, (left, right) = plt.subplots(1, 2, figsize=(COLUMN_MM * MM, 100 * MM))
        for comparison, (prefix, *_ignored) in COMPARISONS.items():
            curve = pd.read_csv(real / f"{prefix}_power_curve.csv")
            mde = pd.read_csv(real / f"{prefix}_equivalence_power.csv").set_index("quantity").loc["delta_f1", "value"]
            left.plot(curve["delta"], curve["power"], color=TEXT, linestyle=lines[comparison], linewidth=1.8)
            left.plot([mde], [0.8], marker="o", color=TEXT, markersize=6, zorder=3)
            left.annotate(f"{names[comparison]}: {mde:.3f}", (mde, 0.8),
                          xytext=(8, -18) if comparison == "sex" else (14, -38), textcoords="offset points",
                          fontsize=11, color=TEXT)
            grid = pd.read_csv(real / f"{prefix}_equivalence_n_grid.csv")
            right.plot(grid["n_per_group"], grid["power_both"], color=TEXT, linestyle=lines[comparison], linewidth=1.8,
                       label=names[comparison])
            reached = grid[grid["power_both"] >= 0.8]
            if len(reached):
                n80 = int(reached["n_per_group"].iloc[0])
                right.plot(n80, 0.8, marker="o", color=TEXT, markersize=6, zorder=3)
                right.annotate(f"{names[comparison]}: ≈ {int(5 * round(n80 / 5))} per group", (n80, 0.8),
                               xytext=(10, -22) if comparison == "sex" else (10, -40), textcoords="offset points",
                               fontsize=11, color=TEXT)
        left.axvspan(0, MARGIN, color=BAND, zorder=0, linewidth=0)
        left.text(MARGIN / 2, 0.97, f"gap\n< {MARGIN}", ha="center", va="top", fontsize=10.5, color=MUTED)
        left.axhline(0.8, color=MUTED, linewidth=0.9, linestyle=":")
        left.set_xlim(0, 0.15)
        left.set_ylim(0, 1.02)
        left.set_xlabel("True gap in macro-F1 (our sample size)")
        left.set_ylabel("Power (Mann-Whitney U, α = 0.05)")
        per_person = pd.read_csv(real / "per_person_f1.csv")
        sizes = sorted(set(per_person["sex"].value_counts()) | set(per_person["activity_level"].value_counts()))
        right.axvspan(min(sizes), max(sizes), color=BAND, zorder=0, linewidth=0)
        right.text(max(sizes) + 4, 0.97, f"our groups\n(n = {min(sizes)}–{max(sizes)})", ha="left", va="top",
                   fontsize=10.5, color=MUTED)
        right.axhline(0.8, color=MUTED, linewidth=0.9, linestyle=":")
        right.set_ylim(0, 1.02)
        right.set_xlim(0, 200)
        right.set_xlabel("Persons per group")
        right.set_ylabel(f"Power to show equivalence (±{MARGIN})")
        right.legend(frameon=False, loc="lower right")
        for ax in (left, right):
            style_axes(ax)
        fig.tight_layout(w_pad=3)
        return save(fig, out_dir, "fig3_power")


# ---------------------------------------------------------------- figure 4: sex prediction

def fig4_sex_prediction(results: Path, out_dir: Path) -> list[Path]:
    real = results / "real"
    metrics = pd.read_csv(real / "attr_metrics.csv")
    metrics = metrics[metrics["target"] == "sex"].set_index("model")
    null_path = real / "attr_permutation_null.csv"
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(HALF_MM * MM, 85 * MM))
        if null_path.is_file():
            null = pd.read_csv(null_path)
            null = null[(null["target"] == "sex") & (null["scope"] == "all")]["balanced_accuracy"].dropna()
            if len(null):
                ax.hist(null, bins=np.linspace(0, 1, 26), color=BAND, edgecolor="white", linewidth=0.6,
                        weights=np.full(len(null), 1 / len(null)), zorder=0)
                ax.text(0.30, ax.get_ylim()[1] * 0.92, f"permutation null\n(sensor data, {len(null)} runs)",
                        ha="center", va="top", fontsize=10, color=MUTED)
        top = ax.get_ylim()[1] if ax.get_ylim()[1] > 0.05 else 0.3
        ax.set_ylim(0, top * 1.35)
        ax.axvline(0.5, color=MUTED, linewidth=1, linestyle="--")
        ax.text(0.49, top * 1.7, "chance", ha="right", va="top", fontsize=10.5, color=MUTED)
        marks = [("rf_perm_trees", "Sensor data\n(10 trees)", "o", 1.0), ("height_logreg", "Height only", "s", 1.45)]
        for model, label, marker, level in marks:
            if model not in metrics.index:
                continue
            m = metrics.loc[model]
            ax.plot([m["balanced_accuracy"]] * 2, [0, top * level], color=TEXT, linewidth=1.6)
            ax.plot(m["balanced_accuracy"], top * level, marker=marker, color=TEXT, markersize=7)
            ax.text(m["balanced_accuracy"], top * level * 1.03, f"{label}\n{m['balanced_accuracy']:.2f}, "
                    f"p = {m['p_balanced_accuracy']:.3f}", ha="center", va="bottom", fontsize=10, color=TEXT)
        ax.set_ylim(0, top * 1.9)
        ax.set_xlim(0, 1)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Balanced accuracy for sex (per person, LOSO)")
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
        fig, ax = plt.subplots(figsize=(HALF_MM * MM, 62 * MM))
        for y, (label, est, wald, bootstrap) in zip((1, 0), rows):
            if bootstrap is not None:
                ax.hlines(y - 0.18, *bootstrap, color=TEXT, linewidth=1.2, linestyle=(0, (2, 1.5)))
            ax.hlines(y, *wald, color=TEXT, linewidth=2.4)
            ax.plot(est, y, "D", color=TEXT, markersize=6.5, markeredgecolor="white")
            ax.text(est + 0.004, y + 0.12, minus(f"{est:+.3f}"), ha="left", va="bottom", fontsize=10.5, color=TEXT)
        ax.axvline(0, color=TEXT, linewidth=0.9)
        ax.set_yticks([1, 0], [r[0] for r in rows])
        ax.set_ylim(-0.6, 1.5)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Sex coefficient (men − women, macro-F1)")
        handles = [plt.Line2D([], [], color=TEXT, linewidth=2.4, label="95 % Wald CI"),
                   plt.Line2D([], [], color=TEXT, linewidth=1.2, linestyle=(0, (2, 1.5)), label="95 % bootstrap CI")]
        ax.legend(handles=handles, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=10.5)
        style_axes(ax)
        ax.spines["left"].set_visible(False)
        fig.tight_layout()
        return save(fig, out_dir, "fig5_subq2")


# ---------------------------------------------------------------- captions

def write_captions(results: Path, out_dir: Path) -> Path:
    real = results / "real"
    per_person = pd.read_csv(real / "per_person_f1.csv")
    n = len(per_person)
    sex = per_person["sex"].value_counts()
    act = per_person["activity_level"].value_counts()
    nulls = pd.read_csv(real / "attr_permutation_null.csv") if (real / "attr_permutation_null.csv").is_file() else None
    n_null = 0 if nulls is None else int(((nulls["target"] == "sex") & (nulls["scope"] == "all")).sum())
    w = PRINT_WIDTH_MM
    text = f"""# Poster figure captions (#46)

All numbers from the final run (#34), {n} persons ({sex.get('female', 0)} women / {sex.get('male', 0)} men;
{act.get('active', 0)} active / {act.get('less_active', 0)} less active, active = at least 5 active days per week).
Print width in mm in brackets; the files are drawn at this size.

**Fig. 0 – Pipeline** ({w['fig0_pipeline']} mm, Methods). Processing steps from the raw sensor data to the group
comparison. Synchronisation uses the course pipeline; all later steps are our own.

**Fig. 1 – Macro-F1 per person** ({w['fig1_per_person_f1']} mm). Macro-F1 over 8 activities for each person (points),
by sex (left) and by activity level (right). Boxes: interquartile range; thick line and number: median; whiskers:
1.5 × IQR. Leave-one-person-out, mean over 5 seeds.

**Fig. 2 – Group gaps** ({w['fig2_gap_forest']} mm). Difference of the group medians of per-person macro-F1
(men − women; active − less active) with 95 % bootstrap CI, for the main analysis and all sensitivity analyses.
Grey band: equivalence margin ±{MARGIN}. n = {n} unless stated. Model rows: the other four models of the model
comparison, with the same features and leave-one-person-out.

**Fig. 3 – Power** ({w['fig3_power']} mm). Left: simulated power of the Mann-Whitney U test (α = 0.05) to detect a
gap at our group sizes; dots: gap detected with 80 % power. Right: simulated power to show equivalence within
±{MARGIN} (90 % CIs of median and mean gap inside the margin) for equal group sizes; grey band: our group sizes.
Dots on the right: smallest simulated group size with 80 % power (rounded to 5). Dotted line: 80 % power.

**Fig. 4 – Predicting sex** ({w['fig4_sex_prediction']} mm). Person-level balanced accuracy for sex, leave-one-person-out,
from the sensor features (random forest with 10 trees) and from body height alone (logistic regression).
p: permutation test, 1,000 permutations. Grey: balanced accuracy of the sensor model with shuffled labels
({n_null} permutations). Dashed line: chance level (0.5). The permutation null is centred below 0.5 because of
leave-one-person-out with unequal groups.

**Fig. 5 – Body height** ({w['fig5_subq2']} mm). Sex coefficient (men − women, macro-F1) of the mixed model on F1
per person and activity, with and without body height as covariate (both also include active days, scenario and
sensor set). Solid: 95 % Wald CI; dashed: 95 % cluster bootstrap CI (with height only).
"""
    path = out_dir / "captions.md"
    path.write_text(text, encoding="utf-8")
    return path


def run(results: Path, out_dir: Path) -> list[Path]:
    n_all = len(pd.read_csv(results / "real" / "per_person_f1.csv"))
    paths = []
    paths += fig0_pipeline(out_dir)
    paths += fig1_per_person_f1(results, out_dir)
    paths += fig2_gap_forest(results, out_dir, n_all)
    paths += fig3_power(results, out_dir)
    paths += fig4_sex_prediction(results, out_dir)
    paths += fig5_subq2(results, out_dir)
    paths.append(write_captions(results, out_dir))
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
