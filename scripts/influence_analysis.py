"""Leave-one-person-out influence analysis on the existing results (#34, no training).

Decision: docs/decisions.md, 2026-12-18 "Influence analysis and P24 check (#34)".

For each person, the group gaps and the mixed model of #23 are recomputed without that person's
scores. The scores themselves stay as they are: the other persons' models were trained with the
left-out person, so this shows who drives a comparison, not how that person's data affect training.

Writes into results/real/ (or --results-dir):
    influence_gaps.csv     per left-out person ("none" = all persons) and comparison (sex, activity level
                           >= 5 and >= 4): median gap (primary) and mean gap with 95 % bootstrap CIs, p
                           (Mann-Whitney), rank-biserial
    influence_models.csv   coefficients of sex (with and without height) and active_days (with height)
                           from the mixed model of analyze_confounders.py
    influence_changes.csv  left-out persons that change a conclusion against the full data
    influence_gaps.png     median and mean gap without each person (sex, activity level >= 5)

Usage:
    uv run python scripts/influence_analysis.py
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # only write image files, never open windows

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import analyze_by_group as abg  # noqa: E402
import analyze_confounders as ac  # noqa: E402
from har_fairness import fairness, plots  # noqa: E402
from har_fairness.config import load_config  # noqa: E402
from har_fairness.load_data import load_participants, load_sessions  # noqa: E402

NONE = "none"  # label of the row with all persons
COMPARISONS = (("sex", None), ("activity", 5), ("activity", 4))
ALPHA = 0.05


def gap_row(scores: pd.DataFrame, g: abg.Grouping) -> dict:
    """Median and mean gap (first - second) with bootstrap CIs for one set of persons."""
    comp = fairness.group_summary(scores, g.column, g.first, g.second, n_boot=abg.BOOTSTRAP_REPS,
                                  seed=abg.BOOTSTRAP_SEED).set_index("row").loc[f"{g.first}_minus_{g.second}"]
    a, b = (scores.loc[scores[g.column] == x, "macro_f1"].to_numpy() for x in (g.first, g.second))
    boot = fairness.bootstrap_group_differences(a, b, n_boot=abg.BOOTSTRAP_REPS, seed=abg.BOOTSTRAP_SEED)
    return {"n_first": len(a), "n_second": len(b), "median_gap": comp["median_diff"],
            "median_ci_low": comp["median_diff_ci_low"], "median_ci_high": comp["median_diff_ci_high"],
            "mean_gap": float(a.mean() - b.mean()), "mean_ci_low": boot["mean_diff_ci_low"],
            "mean_ci_high": boot["mean_diff_ci_high"], "p_value": comp["p_value"],
            "rank_biserial": comp["rank_biserial"]}


def influence_gaps(per_person: pd.DataFrame, participants: pd.DataFrame) -> pd.DataFrame:
    """Gaps with all persons and without each person, for every comparison."""
    rows = []
    for group, threshold in COMPARISONS:
        g = abg.make_grouping(group, threshold)
        scores = abg.join_groups(per_person, participants, g)
        for pid in [NONE, *sorted(scores["participant_id"])]:
            subset = scores[scores["participant_id"] != pid]
            rows.append({"comparison": g.prefix, "left_out": pid, **gap_row(subset, g)})
    return pd.DataFrame(rows)


def model_rows(per_person: pd.DataFrame, per_activity: pd.DataFrame, participants: pd.DataFrame,
               sessions: pd.DataFrame, loso: pd.DataFrame, little_data: list[str]) -> list[dict]:
    """Sex coefficient (with and without height) and active_days of the #23 mixed model."""
    used = ac.sessions_in_run(sessions, loso, per_person)
    persons, terms, _ = ac.session_terms(ac.person_table(per_person, participants, used))
    data = ac.activity_table(per_activity, persons, little_data)
    rows = []
    for model, height, wanted in (("mixed", True, ("male", "active_days")), ("mixed_no_height", False, ("male",))):
        result, info = ac.fit_main(data, terms, height=height)
        table = ac.coefficient_table(result, model).set_index("term")
        for term in wanted:
            rows.append({"model": model, "term": term, "n_persons": len(persons),
                         **table.loc[term, ["estimate", "ci_low", "ci_high", "p_value"]].to_dict(),
                         "converged": info["converged"], "simplified": info["simplified"]})
    return rows


def influence_models(per_person: pd.DataFrame, per_activity: pd.DataFrame, participants: pd.DataFrame,
                     sessions: pd.DataFrame, loso: pd.DataFrame, little_data: list[str]) -> pd.DataFrame:
    rows = []
    for pid in [NONE, *sorted(per_person["participant_id"])]:
        pp, pa = (df[df["participant_id"] != pid] for df in (per_person, per_activity))
        rows += [{"left_out": pid, **r} for r in model_rows(pp, pa, participants, sessions, loso, little_data)]
    return pd.DataFrame(rows)


def _excludes_zero(low: float, high: float) -> bool:
    return bool(low > 0 or high < 0)


def conclusion_changes(gaps: pd.DataFrame, models: pd.DataFrame) -> pd.DataFrame:
    """One row per left-out person and conclusion that differs from the full data: CI excluding 0
    (gaps and coefficients), sign of the gaps, and active_days p < 0.05."""
    rows = []

    def compare(where: str, full: dict, part: dict, pid: str, text: str) -> None:
        for what, value in part.items():
            if value != full[what]:
                rows.append({"left_out": pid, "result": where, "conclusion": what, "all_persons": full[what],
                             "without_person": value, "value_without_person": text})

    def gap_facts(r: pd.Series) -> dict:
        return {"median CI excludes 0": _excludes_zero(r["median_ci_low"], r["median_ci_high"]),
                "mean CI excludes 0": _excludes_zero(r["mean_ci_low"], r["mean_ci_high"]),
                "median gap > 0": bool(r["median_gap"] > 0), "mean gap > 0": bool(r["mean_gap"] > 0)}

    def model_facts(r: pd.Series) -> dict:
        facts = {"CI excludes 0": _excludes_zero(r["ci_low"], r["ci_high"])}
        return facts | ({"p < 0.05": bool(r["p_value"] < ALPHA)} if r["term"] == "active_days" else {})

    for name, sub in gaps.groupby("comparison", sort=False):
        full = gap_facts(sub[sub["left_out"] == NONE].iloc[0])
        for _, r in sub[sub["left_out"] != NONE].iterrows():
            compare(name, full, gap_facts(r), r["left_out"],
                    f"median {r['median_gap']:+.3f} [{r['median_ci_low']:+.3f}, {r['median_ci_high']:+.3f}], "
                    f"mean {r['mean_gap']:+.3f} [{r['mean_ci_low']:+.3f}, {r['mean_ci_high']:+.3f}]")
    for (model, term), sub in models.groupby(["model", "term"], sort=False):
        full = model_facts(sub[sub["left_out"] == NONE].iloc[0])
        for _, r in sub[sub["left_out"] != NONE].iterrows():
            compare(f"{model}: {term}", full, model_facts(r), r["left_out"],
                    f"{r['estimate']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}], p = {r['p_value']:.3f}")
    return pd.DataFrame(rows, columns=["left_out", "result", "conclusion", "all_persons", "without_person",
                                       "value_without_person"])


def plot_influence(gaps: pd.DataFrame, out_path: Path) -> Path:
    """Median gap with CI and mean gap without each person; dashed lines: gaps with all persons."""
    panels = (("sex", "Sex: men − women"), ("activity5", "Activity level ≥ 5: active − less active"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 8.2), sharey=True, sharex=True)
    for ax, (name, title) in zip(axes, panels):
        sub = gaps[gaps["comparison"] == name]
        full, rows = sub[sub["left_out"] == NONE].iloc[0], sub[sub["left_out"] != NONE].sort_values("left_out")
        y = np.arange(len(rows))
        ax.axvline(0, color="#666666", linewidth=0.9)
        for key, color in (("median_gap", plots.GROUP_COLORS[0]), ("mean_gap", plots.GROUP_COLORS[1])):
            ax.axvline(full[key], color=color, linewidth=1.2, linestyle="--")
        ax.hlines(y, rows["median_ci_low"], rows["median_ci_high"], color=plots.GROUP_COLORS[0], linewidth=1.4, alpha=0.5)
        ax.plot(rows["median_gap"], y, "o", color=plots.GROUP_COLORS[0], markersize=7, markeredgecolor="white",
                label="median gap with 95 % CI (primary)")
        ax.plot(rows["mean_gap"], y, "D", color=plots.GROUP_COLORS[1], markersize=6, markeredgecolor="white",
                label="mean gap")
        ax.set_yticks(y, rows["left_out"])
        ax.set_title(title, loc="left", color=plots.TEXT)
        ax.set_xlabel("gap in macro-F1 without this person")
        plots._style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=plots.GRID, linewidth=0.8)
    axes[0].invert_yaxis()  # shared axis: P01 on top
    axes[0].set_ylabel("left-out person")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.01, 0.065), ncol=2, frameon=False, fontsize=9)
    note = "Dashed lines: gaps with all persons. Existing LOSO scores, no retraining; bootstrap over persons."
    fig.text(0.015, 0.02, plots._wrap(note, fig), fontsize=8, color=plots.TEXT, va="bottom")
    return plots._save(fig, out_path, dpi=300, bottom_margin=0.1)


def run(config: Path | None = None, results_dir: Path | None = None) -> None:
    cfg = load_config(config)
    results_dir = Path(results_dir or Path(cfg["results_dir"]) / "real")
    participants = load_participants(cfg["metadata_path"])
    sessions = load_sessions(Path(cfg["metadata_path"]).with_name("sessions.csv"))
    per_person, per_activity = abg.read_results(results_dir)
    loso = pd.read_csv(results_dir / "loso_sessions.csv")
    little_data = list(cfg.get("macro_f1_excluded_activities") or [])

    gaps = influence_gaps(per_person, participants)
    models = influence_models(per_person, per_activity, participants, sessions, loso, little_data)
    changes = conclusion_changes(gaps, models)
    gaps.to_csv(results_dir / "influence_gaps.csv", index=False)
    models.to_csv(results_dir / "influence_models.csv", index=False)
    changes.to_csv(results_dir / "influence_changes.csv", index=False)
    plot_influence(gaps, results_dir / "influence_gaps.png")
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.max_rows", 200,
                           "display.max_colwidth", 90):
        print(gaps.round(4).to_string(index=False))
        print("\n" + models.round(4).to_string(index=False))
        print("\nChanged conclusions:\n" + changes.to_string(index=False))
    print(f"\nWrote influence_* to {results_dir}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None, help="path to config.yaml")
    parser.add_argument("--results-dir", type=Path, default=None, help="results folder (default: results/real)")
    args = parser.parse_args(argv)
    run(args.config, args.results_dir)


if __name__ == "__main__":
    main()
