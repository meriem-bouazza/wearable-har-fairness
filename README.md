# wearable-har-fairness

## Research question

**Does wearable activity recognition work equally well for everyone? Comparing
recognition accuracy by sex and physical activity level.**

1. Does macro-F1 differ between women and men, and between physically active and
   less active people? For which activities is the gap largest?
2. Are the differences explained by sex or activity level themselves, or by body
   height as a confounder?
3. Does balanced training reduce the differences?

## Method overview

| Step | Module | What happens |
|---|---|---|
| Load | `load_data.py` | Read every trial with the shared course repo's synchronizer: all joints are aligned at the first `sync_flip` (t = 0 s) and resampled to 50 Hz. Activity labels are mapped to every sample. |
| Windows | `windowing.py` | 2 s windows with 50 % overlap. A window is kept only if every sample has a label, no channel is NaN, and one label covers ≥ `label_purity` of the window (default 1.0, so mixed windows are dropped). |
| Features | `features.py` | Per axis and per vector magnitude of each sensor: mean, std, min, max, median, IQR, energy and dominant frequency. All joints keep all axes (`norm_only_joints: []`); the option to use only the rotation-invariant magnitude of a joint is kept for comparison runs. |
| Model | `train_eval.py` | Random forest (`class_weight="balanced"`), leave-one-subject-out (LOSO) with `LeaveOneGroupOut` grouped by participant, repeated once per seed (`seeds: [0, 1, 2, 3, 4]`). The result is one macro-F1 per person, one F1 per person and activity, one F1 per activity over all persons and a confusion matrix. |
| Fairness | `fairness.py` | Groups: `sex` and `activity_level` (active = `active_days >= 5`). Mann-Whitney U test with rank-biserial effect size, median F1 gap per activity (all differences men − women and active − less active), and OLS `macro_f1 ~ C(sex) + active_days + height_cm`. |
| Analysis by sex | `scripts/analyze_by_sex.py`, `fairness.py`, `power.py` | Reads the LOSO results (no training). Medians, Mann-Whitney U, rank-biserial r and 95 % bootstrap CIs (men − women), equivalence check (±0.03 macro-F1, 90 % bootstrap CI), power simulations, confounder and sensitivity checks. |
| Balanced training | `balanced.py` | Same LOSO, but every training set is downsampled so that both groups contribute equally (`balance_on: windows` or `participants`), once per seed. |
| Model comparison | `models.py`, `scripts/compare_models.py` | Same features and LOSO with five models (random forest, logistic regression, SVM, kNN, HistGradientBoosting), each with a StandardScaler fitted on the training persons. Accuracy and group gaps per model, with CIs. |
| Plots | `plots.py` | Boxplot of per-person macro-F1 by group, bar chart of F1 per activity by group, confusion matrix. Poster versions (300 dpi, colour plus hatch/marker per group): `plot_poster_group_boxplot`, `plot_poster_activity_gap` (used for `sex_boxplot.png`, `sex_activity_gap.png`). |

### Main metric: per-person macro-F1

- Averaged over 8 activities: `jumping_jacks`, `running`, `sitting`, `squats`,
  `stairs_down`, `stairs_up`, `walking`, `wash_hands`, and only over those the
  person still has after all exclusions. A missing activity is not counted as
  F1 = 0; it is listed in `missing_activities` in `per_person_f1.csv`. With the
  current data no person misses one.
- `drinking` is trained and predicted, but left out of the per-person macro-F1
  (`macro_f1_excluded_activities`), because 8 of 20 persons have fewer than 5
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
cd wearable-har-fairness
uv sync              # creates .venv with Python 3.12 and all dependencies
uv run pytest        # quick check
```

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
Results were computed with the course repository at commit 2684eee.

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
  LOSO groups by `Pxx`, because one person can have several sessions (P12 has
  S12 and S17).
- Joints recorded: `left_wrist`, `right_wrist`, `torso`, `right_thigh`.
  Sampling is about 50 Hz but not exactly even; the synchronizer resamples to
  exactly 50 Hz.
- Joints used as model input: `left_wrist`, `torso`, `right_thigh` (`joints`
  in `config.yaml`). `right_wrist` is left out because its battery ran empty in
  S03 and S04 (see "Known data issues"); with it, P03 and P04 would lose all
  their windows. The list stays configurable, so a comparison with all four
  joints only needs a change in `config.yaml`.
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

Two lists in `config.yaml` leave test data out of the analysis. Matching trials
are skipped when the raw data are loaded; the raw files stay untouched.

| Setting | Value | Reason |
|---|---|---|
| `excluded_participants` | `[P02]` | P02 was a test person. There is no P02 trial in the current raw data. |
| `excluded_sessions` | `[S01, S02]` | Test runs of P01. P01's valid recording is session S18. There are no S01/S02 trials in the current raw data. |

Both lists are applied to the trial ID (`YYYYMMDD_Pxx_Sxx_SCxx`), so they also
work if such trials are added to `data/raw` later. `20261117_P03_S03_SC01` is a
valid recording of P03 and is included.

### Known data issues (status 2026-12-08)

`uv run python scripts/run_pipeline.py --load-only` loads 21 trials from 20
participants (P12 has two sessions, S12 and S17). With the current settings
(three joints, four excluded activities, P06 cut from 650 s) this gives 5383
windows; every participant has between 171 (P06) and 631 (P12) windows.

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
- **`active_days`:** filled in for all 20 participants.
- **Very short activities:** `throw_ball`, `catch_ball`, `shaking_hands` and
  `open_door` give almost no clean 2 s windows. They are excluded, see
  "Limitations".
- **Few `drinking` windows for some people:** drinking lasts only a few
  seconds, so some participants have very few drinking windows (P04: 1, P08: 2,
  P03/P05/P14: 3). Their drinking F1 is therefore unstable, so drinking is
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

Also local only; used by `scripts/analyze_by_sex.py` for the confounder and
sensitivity checks, which are skipped if the file is missing. Format (fake
values): `data/metadata/sessions_example.csv`.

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

```bash
# Test the whole pipeline with synthetic data (no real data needed)
uv run python scripts/run_pipeline.py --synthetic

# Real data: only load + windowing, prints per-trial and per-person window counts
uv run python scripts/run_pipeline.py --load-only

# Full analysis on real data (needs data/metadata/participants.csv)
uv run python scripts/run_pipeline.py

# Analysis by sex from the LOSO results above (no training, about 1 min)
uv run python scripts/analyze_by_sex.py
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
    --set "excluded_participants=[P02, P06]" --set "norm_only_joints=[right_thigh]"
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
`scripts/compare_right_wrist.py` runs LOSO on the 18 persons with right_wrist
data (without P02, P03, P04) with and without the right_wrist features on the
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

The synthetic data (sine waves plus noise) mean nothing. Their group results
only show that the code runs.

`notebooks/01_explore_data.ipynb` (`uv run jupyter lab`) shows one recording
and the data quality overview (NaN share per joint, windows per person and
activity).

## Project structure

```text
config.yaml                 # paths and parameters
src/har_fairness/           # config, load_data, windowing, features, models, train_eval, fairness, balanced, power, plots
scripts/run_pipeline.py     # end-to-end run
scripts/analyze_by_sex.py   # group comparison by sex from the LOSO results
scripts/analyze_by_group.py # group comparison by sex or activity level
scripts/check_drinking_overlap.py  # drinking/sitting label overlap
scripts/compare_right_wrist.py     # 3 vs 4 joints on the 18 persons with right_wrist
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
  exclusion: 3, 3, 20 and 30 windows over all participants). They would also
  distort the per-person macro-F1: it averages over the classes a person has,
  so someone with a single `catch_ball` window gets that class, often with
  F1 = 0, as one of their classes, while people without such a window do not.
  That adds noise from labelling luck to exactly the number we compare between
  groups. As a result, the model does not cover short gestures.
- **No right-wrist sensor:** the model uses three of the four joints (see
  "Data"), so results for wrist-heavy activities (e.g. `wash_hands`,
  `drinking`) may be lower than with both wrists.
- **Groups too small to show equivalence:** with 9 women and 11 men, a
  difference is detected with 80 % power only from about 0.0625 macro-F1.
  Equivalence within ±0.03 is not shown (90 % CI of the median difference
  −0.045 to +0.028); about 46–56 persons per group would be needed (56 for
  median and mean together, 48 for the median only, 46 for the mean only). A
  non-significant difference therefore does not mean "no difference". We report
  effect sizes and bootstrap CIs, not only p-values (status 2026-12-08, by sex).
- **Two kinds of spread:** the SD of the per-person macro-F1 across persons
  (0.050) is much larger than the SD across seeds within a person (mean 0.010,
  max 0.030). Group differences are compared against the spread across persons;
  the seed spread only shows that the per-person scores are stable.
- **P06 has fewer windows:** after the 650 s cut P06 has 171 windows (the
  fewest), so P06's scores rest on less data than the others'.
- **drinking vs sitting:** the model confuses the two seated activities (34 %
  of drinking windows predicted as sitting, 19 % of sitting windows as
  drinking). This is not caused by overlapping labels: no sitting window
  overlaps a drinking segment.
