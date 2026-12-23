# Usage

Details for the [README](../README.md): the pipeline modules, the main metric, all single
script commands and options, and the output files of each script. Decisions and their
reasons are in [decisions.md](decisions.md).

## Pipeline modules

| Step | Module | What happens |
|---|---|---|
| Load | `load_data.py` | Read every trial with the shared course repo's synchronizer: all joints are aligned at the first `sync_flip` (t = 0 s) and resampled to 50 Hz. Activity labels are mapped to every sample. |
| Windows | `windowing.py` | 2 s windows with 50 % overlap. A window is kept only if every sample has a label, no channel is NaN, and one label covers ≥ `label_purity` of the window (default 1.0, so mixed windows are dropped). |
| Features | `features.py` | Per axis and per vector magnitude of each sensor: mean, std, min, max, median, IQR, energy and dominant frequency. All joints keep all axes (`norm_only_joints: []`); the option to use only the rotation-invariant magnitude of a joint is kept for comparison runs. |
| Model | `train_eval.py` | Random forest (`class_weight="balanced"`), leave-one-subject-out (LOSO) with `LeaveOneGroupOut` grouped by participant, repeated once per seed (`seeds: [0, 1, 2, 3, 4]`). The result is one macro-F1 per person, one F1 per person and activity, one F1 per activity over all persons and a confusion matrix. |
| Fairness | `fairness.py` | Groups: `sex` and `activity_level` (active = `active_days >= 5`). Mann-Whitney U test with rank-biserial effect size, median F1 gap per activity (all differences men − women and active − less active), and OLS `macro_f1 ~ C(sex) + active_days + height_cm`. |
| Group comparison | `scripts/analyze_by_group.py`, `fairness.py`, `power.py` | Reads the LOSO results (no training). Medians, Mann-Whitney U, rank-biserial r and 95 % bootstrap CIs (men − women, active − less active), equivalence check (±0.03 macro-F1, 90 % bootstrap CI), power simulations, confounder and sensitivity checks. |
| Confounders | `scripts/analyze_confounders.py` | Linear mixed-effects model on F1 per person and activity, with and without height, with active days, scenario and sensor set as covariates. Person-level OLS as counter-check, cluster bootstrap for the CIs. |
| Balanced training | `balanced.py`, `scripts/compare_balancing.py` | Same LOSO, but every training set is downsampled so that both groups contribute equally (`balance_on: windows` or `participants`), once per seed. |
| Model comparison | `models.py`, `scripts/compare_models.py` | Same features and LOSO with five models (random forest, logistic regression, SVM, kNN, HistGradientBoosting), each with a StandardScaler fitted on the training persons. Accuracy and group gaps per model, with CIs. |
| Attribute prediction | `scripts/predict_attributes.py` | Can sex and activity level be predicted from the same features? LOSO, person-level balanced accuracy, permutation test; height alone as counter-check for sex. |
| Influence analysis | `scripts/influence_analysis.py` | Recomputes the group gaps and the mixed model without each person in turn (no retraining). |
| Plots | `plots.py` | Boxplot of per-person macro-F1 by group, bar chart of F1 per activity by group, confusion matrix. Poster versions (300 dpi, colour plus hatch/marker per group): `plot_poster_group_boxplot`, `plot_poster_activity_gap` (used for `sex_boxplot.png`, `sex_activity_gap.png`). |

## Main metric: per-person macro-F1

- Averaged over 8 activities: `jumping_jacks`, `running`, `sitting`, `squats`,
  `stairs_down`, `stairs_up`, `walking`, `wash_hands`, and only over those the
  person still has after all exclusions. A missing activity is not counted as
  F1 = 0; it is listed in `missing_activities` in `per_person_f1.csv`. With the
  current data no person misses one.
- `drinking` is trained and predicted, but left out of the per-person macro-F1
  (`macro_f1_excluded_activities`), because 8 of 24 persons have fewer than 5
  drinking windows. It is reported only as one F1 over all persons, always with
  the note "little data" (`overall_class_f1.csv`).
- Every LOSO run is repeated with 5 seeds. Per person, macro-F1 is the mean over
  the seeds; all group comparisons use these per-person means.

Reasons and rejected alternatives: [decisions.md](decisions.md).

## Single scripts

For the complete analysis see [How to reproduce](../README.md#how-to-reproduce). Single parts:

```bash
# Test the whole pipeline with synthetic data (no real data needed)
uv run python scripts/run_pipeline.py --synthetic

# Real data: only load + windowing, prints per-trial and per-person window counts
uv run python scripts/run_pipeline.py --load-only

# Main LOSO run on real data (needs data/metadata/participants.csv)
uv run python scripts/run_pipeline.py --skip-balanced

# Group comparisons from the LOSO results above (no training)
uv run python scripts/analyze_by_group.py --group sex
uv run python scripts/analyze_by_group.py --group activity --threshold 5

# Sub-question 2: height as confounder (no training)
uv run python scripts/analyze_confounders.py

# Sub-question 3: balanced training
uv run python scripts/compare_balancing.py

# Model comparison, prediction of sex and activity level
uv run python scripts/compare_models.py
uv run python scripts/predict_attributes.py
```

Options of `run_pipeline.py`:

| Option | Effect |
|---|---|
| `--skip-balanced` | Skip the balanced-training experiment |
| `--set KEY=VALUE` | Override one config value for this run (value parsed as YAML, repeatable; paths cannot be changed) |
| `--run-name NAME` | Write to `results/NAME/` instead of `results/real/` |
| `--config PATH` | Use another config file |

Example (check run with norm-only thigh features, without P06):

```bash
uv run python scripts/run_pipeline.py --skip-balanced --run-name check_thigh_norm_only_without_P06 \
    --set "excluded_participants=[P06]" --set "norm_only_joints=[right_thigh]"
```

Options of `analyze_by_sex.py`: `--results-dir results/<run>` (default
`results/real`), `--skip-power` (no equivalence check and power simulations),
`--participants`, `--sessions`, `--config`.

Results of `run_pipeline.py` are written to `results/synthetic/` or `results/real/`:

| File | Content |
|---|---|
| `recording_summary.csv`, `windows_per_participant.csv` | Data checks: NaN share per joint, windows per person and activity |
| `per_person_f1.csv`, `per_person_activity_f1.csv` | LOSO scores with group information (mean over seeds; `macro_f1_sd_seeds`, `missing_activities`) |
| `per_person_f1_per_seed.csv` | Per-person scores of every seed |
| `loso_sessions.csv`, `loso_predictions.csv` | Windows per session in the LOSO run; true and predicted label of every window and seed |
| `loso_summary.csv` | Mean, SD across persons, median, IQR, min, max of the per-person macro-F1; mean and max SD across seeds; pooled drinking F1 |
| `overall_class_f1.csv` | F1 per activity over all persons (mean and SD over seeds), drinking with the note "little data" |
| `confusion_matrix.png`, `confusion_matrix.csv` | Confusion matrix over all persons (rows = true activity, mean counts over seeds; the plot shows % per row) |
| `most_confused_pairs.csv` | Off-diagonal cells, sorted by the share of the true activity's windows |
| `group_tests.csv` | Mann-Whitney U, p-value, rank-biserial r and median difference for sex (men − women) and activity level (active − less active) |
| `activity_gaps_<group>.csv` | Median F1 per activity and group and the gap (men − women, active − less active), ranked by absolute gap |
| `ols_coefficients.csv`, `ols_summary.txt` | OLS model `macro_f1 ~ C(sex) + active_days + height_cm` |
| `ols_coefficients_no_height.csv` | Same model without height. Compare the sex coefficient with and without height (sub-question 2) |
| `balanced_<group>_*` | Same outputs with balanced training |
| `*.png` | Boxplots and bar charts |

`analyze_by_sex.py` adds `sex_*` files to the same folder: `sex_summary.csv`
(medians, differences and rank-biserial r with bootstrap CIs, Mann-Whitney U),
`sex_boxplot.png`, `sex_activity_gap.csv/.png`, `sex_activity_crosstab.csv`,
`sex_equivalence_power.csv`, `sex_power_curve.csv`, `sex_equivalence_n_grid.csv`,
and, with `sessions.csv`, `sex_confounders.csv`, `sex_sensitivity.csv` and
`sitting_by_session_factors.csv`. The full list is in the script's docstring.

`analyze_by_sex.py` is the same as `scripts/analyze_by_group.py --group sex`.
`analyze_by_group.py --group activity --threshold 5` (main analysis) and
`--threshold 4` (counter-check) compare active (`active_days >= T`) with less
active persons in the same way (differences active − less active) and write
`activity5_*` / `activity4_*`: `_summary.csv`, `_boxplot.png`,
`_activity_gap.csv/.png`, `_equivalence_power.csv`, `_power_curve.csv`,
`_equivalence_n_grid.csv`, `_sex_crosstab.csv` (persons per sex × activity
level), `_subgroups.csv` (median macro-F1 of the four sex × activity-level
subgroups with n, descriptive only) and, with `sessions.csv`,
`_confounders.csv` and `_sensitivity.csv`.

Second outcome (`--outcome hard`, default `main`): per-person macro-F1 over
`sitting`, `stairs_up`, `stairs_down` and `walking`, the mean of these
activities' F1 in `per_person_activity_f1.csv` (same 9-class model, mean over
seeds, no retraining). It writes `hard_per_person_f1.csv` (hard and main score
per person, missing hard activities), `hard_outcome_summary.csv` (mean, SD,
median, min, max of both outcomes) and, with the prefix `hard_sex_`,
`hard_activity5_` or `hard_activity4_`: `_summary.csv`, `_boxplot.png`,
`_equivalence_power.csv`, `_power_curve.csv`, `_equivalence_n_grid.csv` and
`_sensitivity.csv`. Per-activity gaps, crosstabs and confounders are not
repeated, because the groups and per-activity scores are the same.

Two checks on drinking (#5, #16), both on real data only:
`scripts/check_drinking_overlap.py` reports how drinking and sitting labels
overlap in time and writes `results/drinking_overlap/`.
`scripts/compare_right_wrist.py --exclude P03 P04` runs LOSO on the 22 persons with
right_wrist data (without `--exclude` it also leaves out P02) with and without the right_wrist features on the
same windows and seeds, and writes `results/right_wrist/`: `summary.csv`
(macro-F1, drinking F1 and recall, drinking ↔ sitting confusion per model),
`per_person.csv`, `drinking_recall_by_handedness.csv` and
`confusion_3_joints.csv` / `confusion_4_joints.csv`.

Model comparison (#28): `scripts/compare_models.py` runs LOSO for all five models
and writes `results/model_comparison/`: `model_comparison.csv` and `.png` (mean
per-person macro-F1, drinking F1, runtime of one LOSO run, gaps by sex and activity
level with 95 % CIs), `model_vs_reference.csv` (paired differences to the random
forest, same persons) and one folder per model with its scores and the outputs of
`analyze_by_group.py`. `--models` selects single models, `--run-name` another output
folder, `--synthetic` tests the script without real data. HistGradientBoosting takes
by far the longest.

Balanced training (#24): `scripts/compare_balancing.py` compares unbalanced training
with balancing by windows (main) and by participants (counter-check), for sex and
activity level, and writes `results/balancing/`: `balancing_comparison.csv` and `.png`
(gap and mean macro-F1 before and after, paired changes with 95 % CIs),
`balancing_activity_gaps.csv` (exploratory) and one folder per variant.

Confounders (#23): `scripts/analyze_confounders.py` writes `subq2_*` files to
`results/real/`, e.g. `subq2_mixed_coefficients.csv`, `subq2_height_comparison.csv`
(sex coefficient with and without height), `subq2_bootstrap.csv` and
`subq2_forest.png`. `--n-boot` sets the number of bootstrap resamples.

Attribute prediction (#29): `scripts/predict_attributes.py` writes `attr_*` files to
`results/real/`, e.g. `attr_metrics.csv`, `attr_persons.csv`, `attr_per_activity.csv`
and `attr_permutation_plot.png`. It is the longest step (almost 2 h in the final
run); an interrupted run continues from its checkpoints, `--restart` starts again.

Influence analysis and P24 check (#34): `scripts/influence_analysis.py` writes
`influence_*` files and `scripts/check_p24_stairs.py` writes `p24_stairs_*` files to
`results/real/`.

The synthetic data (sine waves plus noise) mean nothing. Their group results
only show that the code runs.

`notebooks/01_explore_data.ipynb` (`uv run jupyter lab`) shows one recording
and the data quality overview (NaN share per joint, windows per person and
activity).
