# wearable-har-fairness

## Research question

**Does wearable activity recognition work equally well for everyone? Comparing
recognition accuracy by sex and physical activity level.**

1. Does macro-F1 differ between women and men, and between physically active and
   less active people? For which activities is the gap largest?
2. Are the differences explained by sex or activity level themselves, or by body
   height as a confounder?
3. Does balanced training reduce the differences?

## Results

Final run of 18/19 Dec 2026: 24 persons (10 women / 14 men; 10 active / 14 less
active), 6458 windows, random forest, leave-one-subject-out, 5 seeds. The mean
per-person macro-F1 is 0.919 (median 0.941, range 0.711 to 0.980).

**1. Gaps by sex and activity level.** No difference was detected.

| Comparison | Medians (first / second group) | Median gap [95 % CI] | p | Rank-biserial r |
|---|---|---|---|---|
| Sex (men − women) | 0.935 / 0.944 | −0.009 [−0.037, 0.099] | 0.50 | +0.17 |
| Activity level (active − less active) | 0.931 / 0.944 | −0.014 [−0.039, 0.048] | 0.62 | +0.13 |

The median gaps and the rank-biserial r point in opposite directions: a few
low scores pull down one group without moving its median much; see "Influence
of single persons" under "Limitations". Equivalence within ±0.03 was not
shown, so the result is inconclusive and does not prove equal performance. The
largest per-activity gaps are `stairs_down`
by sex (+0.087) and `sitting` by activity level (−0.073); these are exploratory.

**2. Body height as a confounder.** The sex coefficient of the mixed model is not
detectable with height (+0.019 [−0.051, 0.090]) or without it
(+0.006 [−0.046, 0.058]). Sex and height are strongly correlated (r = 0.70).

**3. Balanced training.** No detectable change of either gap. When balancing by
windows, the gap changes by +0.006 [−0.013, 0.019] (sex) and
−0.006 [−0.023, 0.012] (activity level). The mean macro-F1 is 0.912 to 0.917
with balancing and 0.919 without.

**Further questions.** None of the five models shows a detectable group gap.
Predicting sex or activity level from the sensor data is not detectably better
than chance (permutation test with a smaller random forest of 10 trees:
p = 0.075 and 0.74). Body height alone predicts sex well (balanced accuracy 0.86,
p = 0.002).

## Method overview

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

### Main metric: per-person macro-F1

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

Reasons and rejected alternatives: [docs/decisions.md](docs/decisions.md).

## Setup

You need [uv](https://docs.astral.sh/uv/). Clone both repositories into the
same parent folder, because the code finds the course repo through the
relative path in `config.yaml`:

```text
parent/
├── human_activity_recognition_zdd2026/   # shared course repo (read-only for us)
└── wearable-har-fairness/                # this repo
```

```bash
git clone <course-repo-url> human_activity_recognition_zdd2026
git clone <this-repo-url> wearable-har-fairness
git -C human_activity_recognition_zdd2026 checkout 2684eee   # version used for all results
cd wearable-har-fairness
uv sync              # creates .venv with Python 3.12 and all dependencies
uv run pytest        # quick check
```

The Python version is pinned in `.python-version` (3.12.16).

On OneDrive or another synced folder, set `UV_LINK_MODE=copy` if uv warns
about hardlinks.

### How the course repo is used

The course repo cannot be installed as a package. It has no `[build-system]`,
its code lives in the hyphenated folder `src/pre-processing/` without
`__init__.py`, and its modules import each other as top-level modules
(`import importer`). `uv add --editable` would therefore not make its code
importable.

Instead, `har_fairness.load_data` puts `<shared_repo_dir>/src/pre-processing`
on `sys.path` at runtime and imports `syncronizer` and `event_exporter` from
there. The path comes from `config.yaml`. The import happens only when real
data are loaded, so tests and `--synthetic` runs do not need the course repo.
Because `syncronizer` imports `importer`, which needs `openmovement`, that
package is one of our dependencies. We never change files in the course repo.
Results were computed with the course repository at commit 2684eee;
`run_all.py` stops if another commit is checked out.

## How to reproduce

You need the setup above, the raw recordings in the course repo's `data/raw/`, and
`participants.csv` and `sessions.csv` in `data/metadata/` (all described under
"Data"). Then one command runs all analyses:

```bash
uv run python scripts/run_all.py
```

It first checks the course repo commit and the data (27 recordings, 24 persons,
10 women / 14 men) and moves old results to `results/archive/<timestamp>/`. The
final run took about 3 h 20 min. The numbers are collected in
`results/real/final_summary.md`; all outputs are also packed into
`results/final_results_<date>.zip`, and the console output goes to
`results/run_all_<timestamp>.log`.

If a step fails, the script prints how to resume, e.g. `--from-step 7`.
`--only-step 5` runs a single step on the existing results; the steps are listed
at the top of the script.

Two checks were added after the final run and are started separately. Both use the
outputs in `results/real/` or the raw data and train nothing:

```bash
uv run python scripts/influence_analysis.py   # group gaps without each person
uv run python scripts/check_p24_stairs.py     # raw stair signals of P24
```

All reported numbers come from one machine. On another platform, single values can
differ slightly (median and minimum by up to 0.003 in our comparison of macOS and
Windows).

## Data

### Raw recordings

The raw data are shared in the course Teams channel. Unpack them locally to
`../human_activity_recognition_zdd2026/data/raw/`, one folder per trial:

```text
data/raw/20261117_P03_S03_SC01/
├── 20261117_P03_S03_SC01_labels.csv          # trial_id, subject, label, type, start_s, end_s, ...
├── 20261117_P03_S03_SC01_<joint>_acc.csv     # epoch_ms, acc_x_g, acc_y_g, acc_z_g        (g)
├── 20261117_P03_S03_SC01_<joint>_gyro.csv    # epoch_ms, gyro_x_dps, gyro_y_dps, gyro_z_dps (deg/s)
└── 20261117_P03_S03_SC01_stop_times.json
```

- Trial ID: `YYYYMMDD_Pxx_Sxx_SCxx` = date, participant, session, scenario.
  LOSO groups by `Pxx`, because one person can have several sessions (P12: S12
  and S17, P17: S19 and S29, P03: S03 and S28).
- Joints recorded: `left_wrist`, `right_wrist`, `torso`, `right_thigh`.
  Sampling is about 50 Hz but not exactly even; the synchronizer resamples to
  exactly 50 Hz.
- Joints used as model input: `left_wrist`, `torso`, `right_thigh` (`joints`
  in `config.yaml`). `right_wrist` is left out because its battery ran empty in
  S03 and S04 (see "Known data issues"); with it, P03 and P04 would lose all
  their windows. A sensitivity analysis with all four joints is step 9 of
  `run_all.py`.
- Labels: rows with `type == "activity"` become classes. Events (`sync_flip`,
  `sit_down`, `stand_up`, ...) are ignored.
- Nested labels (drinking rule): `drinking` lies inside `sitting`. When two
  activity intervals overlap, the shorter one wins for the overlapping samples,
  so drinking windows are labelled `drinking` and the rest of the sitting
  interval stays `sitting`. Without this rule every window around a drink would
  count as mixed and be dropped, and the class would disappear.
- Excluded activities: `throw_ball`, `catch_ball`, `shaking_hands` and
  `open_door` (`excluded_activities` in `config.yaml`, reason under
  "Limitations"). Their samples count as unlabelled, so every window that
  touches them is dropped instead of getting a neighbouring label.
- Excluded time ranges: windows that overlap a range in `excluded_time_ranges`
  are dropped. The ranges use the clock of the trial's `*_labels.csv` (the
  recording protocol), not seconds since the sync flip; the code converts them
  with the same offset as the course repo. `end_s: null` means until the end of
  the recording. Currently: P06 from 650 s on (see "Known data issues").

Data are never committed. `data/*` and `results/*` are in `.gitignore`.

### Excluded participants and sessions

Two lists in `config.yaml` leave data out of the analysis. Matching trials are
skipped when the raw data are loaded; the raw files stay untouched.

| Setting | Value | Reason |
|---|---|---|
| `excluded_participants` | `[]` | No participant is excluded. |
| `excluded_sessions` | `[S01, S02]` | Test runs of P01. P01's valid recording is session S18. There are no S01/S02 trials in the current raw data. |

Both lists are applied to the trial ID (`YYYYMMDD_Pxx_Sxx_SCxx`), so they also
work if such trials are added to `data/raw` later.

### Known data issues (final data set, 2026-12-18)

`uv run python scripts/run_pipeline.py --load-only` loads 27 trials from 24
participants. With the current settings (three joints, four excluded activities,
P06 cut from 650 s) 26 of them give windows, 6458 in total; every participant has
between 157 (P24) and 631 (P12) windows.

- **No windows from S28:** in the second session of P03 the sync flips on
  `left_wrist` do not match the labels file (679 s instead of 618.9 s apart), so
  this sensor is set to NaN and every window is dropped. P03 is represented by S03.
- **Folder/file name mismatch:** in the zip from Teams, the folders
  `20261130_P20_S22_SC01` and `20261130_P21_S23_SC02` contain files named
  `20261201_...`. The course repo's `load_trial` looks for files by folder name
  and would fail. We take the trial ID from the labels file name instead, so
  both the original and the renamed (`20261201_...`) folders work.
- **Empty battery on sensor 3 (`right_wrist`) in S03 and S04 on 17 Nov:** in
  `20261117_P03_S03_SC01` and `20261117_P04_S04_SC02` the right-wrist sensor
  stopped early. P03's file is too short for both sync flips, and P04's has only
  about 380 rows, which crashes the course repo's `detect_flip`. Sensor files
  with fewer than 1000 rows are treated as missing. The synchronizer fills such
  joints with NaN, and with all four joints as input P03 and P04 would lose
  all their windows. Dropping people because of sensor failures would itself be
  a possible bias, so `right_wrist` is not used as input (decision of
  2026-12-06). P03 now has 256 windows and P04 211.
- **`right_thigh` came off in P06:** in `20261117_P06_S06_SC01` the thigh
  sensor fell off at about 656 s (label-file time) and was reattached rotated.
  All P06 windows from 650 s to the end of the recording are dropped
  (203 → 171 windows); every activity still occurs before 650 s. The other
  persons keep all thigh axes, because rotation-invariant thigh features cost
  about 0.04 macro-F1 for everyone. Details in `docs/decisions.md`.
- **Slipped thigh sensors:** in 8 persons the thigh sensor slipped during the
  activities (`thigh_slipped` in `sessions.csv`). Apart from the P06 cut, their
  windows stay in the main analysis; a sensitivity analysis leaves out the other
  seven.
- **`active_days`:** filled in for all 24 participants.
- **Very short activities:** `throw_ball`, `catch_ball`, `shaking_hands` and
  `open_door` give almost no clean 2 s windows. They are excluded, see
  "Limitations".
- **Few `drinking` windows for some people:** drinking lasts only a few
  seconds, so some participants have very few drinking windows (P04: 1, P08: 2,
  P03/P05/P06/P14: 3, P09/P12: 4). Their drinking F1 is therefore unstable, so drinking is
  not part of the per-person macro-F1 (see "Main metric").

### Participant metadata (`data/metadata/participants.csv`)

This file stays local because it holds personal data. Create it from
`data/metadata/participants_example.csv`, which contains fake values only.

```csv
participant_id,sex,age,height_cm,handedness,active_days
P01,female,22,165,right,5
```

| Column | Type | Meaning |
|---|---|---|
| `participant_id` | `Pxx` | Pseudonym, same as in the trial IDs |
| `sex` | `female` / `male` | Self-reported sex |
| `age` | int | Years |
| `height_cm` | int | Body height in cm |
| `handedness` | `right` / `left` / `ambidextrous` | Dominant hand |
| `active_days` | int 0–7 | Number of days in the last week with at least 30 minutes of physical activity that raised the breathing rate (single-item measure, Milton et al. 2011). |

`active_threshold_days` in `config.yaml` (default 5) sets the active / less
active split.

### Session metadata (`data/metadata/sessions.csv`)

Also local only; used by `scripts/analyze_by_group.py` for the confounder and
sensitivity checks, which are skipped if the file is missing, and required by
`scripts/analyze_confounders.py`. Format (fake values): `data/metadata/sessions_example.csv`.

```csv
session_id,participant_id,scenario,sensor_set,thigh_slipped
S01,P01,SC01,A,false
```

| Column | Type | Meaning |
|---|---|---|
| `session_id` | `Sxx` | Session, same as in the trial IDs |
| `participant_id` | `Pxx` | Person of the session |
| `scenario` | `SC01` / `SC02` | Recording scenario |
| `sensor_set` | `A` / `B` | Sensor set used |
| `thigh_slipped` | `true` / `false` | Thigh sensor slipped during the activities |

## Usage

For the complete analysis see "How to reproduce". Single parts:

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

## Project structure

```text
config.yaml                 # paths and parameters
src/har_fairness/           # config, load_data, windowing, features, models, train_eval, fairness, balanced, power, plots
scripts/run_all.py          # final run: all analyses in a fixed order
scripts/run_pipeline.py     # loading, windowing, main LOSO run
scripts/analyze_by_group.py # group comparison by sex or activity level
scripts/analyze_by_sex.py   # same as analyze_by_group.py --group sex
scripts/analyze_confounders.py     # height as confounder (sub-question 2)
scripts/predict_attributes.py      # predict sex and activity level from sensor data
scripts/influence_analysis.py      # group gaps without each person in turn
scripts/check_p24_stairs.py        # raw-data check of P24's stair segments
scripts/check_drinking_overlap.py  # drinking/sitting label overlap
scripts/compare_right_wrist.py     # 3 vs 4 joints on the persons with right_wrist
scripts/compare_models.py   # accuracy and group gaps of five models
scripts/compare_balancing.py  # group gaps before and after balanced training
notebooks/                  # exploration
tests/                      # pytest
docs/decisions.md           # decision log: what we decided, when and why
data/metadata/              # participants.csv, sessions.csv (local only) + fake examples
results/                    # generated outputs (not committed)
```

Analysis decisions and open questions are logged in
[docs/decisions.md](docs/decisions.md).

## Limitations

- **Excluded activities:** `throw_ball`, `catch_ball`, `shaking_hands` and
  `open_door` are left out (`excluded_activities` in `config.yaml`). They last
  only 1–3 s, so the 2 s windows with a single label are very few (before the
  exclusion: 3, 3, 20 and 30 windows over the first 20 participants). They would also
  distort the per-person macro-F1: it averages over the classes a person has,
  so someone with a single `catch_ball` window gets that class, often with
  F1 = 0, as one of their classes, while people without such a window do not.
  That adds noise from labelling luck to exactly the number we compare between
  groups. As a result, the model does not cover short gestures.
- **No right-wrist sensor:** the model uses three of the four joints (see
  "Data"), which mainly affects `drinking`. With the right wrist added, the mean
  macro-F1 of the 22 persons with usable data is 0.932 instead of 0.926, and no
  group gap is detectable (sex −0.006 [−0.048, 0.117], activity level
  +0.047 [−0.016, 0.072]).
- **Groups too small to show equivalence:** with 10 women and 14 men, a difference
  is detected with 80 % power only from about 0.055 macro-F1 (activity level: about
  0.065). Equivalence within ±0.03 is not shown (90 % CI of the median difference
  −0.032 to +0.074 for sex, −0.029 to +0.040 for activity level); about 70 persons
  per group would be needed. A non-significant difference therefore does not mean
  "no difference". We report effect sizes and bootstrap CIs, not only p-values.
- **Overlapping factors:** 8 of the 10 active persons are men, and 8 of the 10 were
  recorded only in scenario SC01 (less active: 6 of 14). Sex, activity level and
  scenario can therefore not be separated cleanly.
- **Influence of single persons:** leaving out any one person makes no group gap
  detectable, but the mean gaps depend strongly on P24, who has the lowest macro-F1
  (0.711): without P24 the mean gap falls from +0.029 to +0.008 (sex) and from
  +0.019 to +0.004 (activity level). Most of P24's stair windows are predicted as
  walking; the raw data show no recording error, so P24 stays in all main results.
- **Two kinds of spread:** the SD of the per-person macro-F1 across persons
  (0.062) is much larger than the SD across seeds within a person (mean 0.008,
  max 0.017). Group differences are compared against the spread across persons;
  the seed spread only shows that the per-person scores are stable.
- **P06 has fewer windows:** after the 650 s cut P06 has 171 windows (only
  P24 has fewer), so P06's scores rest on less data than most others'.
- **drinking vs sitting:** the model confuses the two seated activities (31 %
  of drinking windows predicted as sitting, 18 % of sitting windows as
  drinking). This is not caused by overlapping labels: in the first 20 persons
  no sitting window overlaps a drinking segment.
