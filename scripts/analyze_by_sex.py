"""Compare recognition accuracy by sex from existing LOSO results (no training).

Same as ``analyze_by_group.py --group sex``; kept so that existing commands keep working.
Writes sex_summary.csv, sex_boxplot.png, sex_activity_gap.csv/.png, sex_activity_crosstab.csv,
sex_equivalence_power.csv, sex_power_curve.csv, sex_equivalence_n_grid.csv and, with
data/metadata/sessions.csv, sex_confounders.csv, sex_sensitivity.csv and
sitting_by_session_factors.csv. Details: scripts/analyze_by_group.py.

Usage:
    uv run python scripts/analyze_by_sex.py                       # results/real
    uv run python scripts/analyze_by_sex.py --results-dir results/<run>
    uv run python scripts/analyze_by_sex.py --skip-power          # without the slow simulations
"""

from analyze_by_group import main

if __name__ == "__main__":
    main(group="sex")
