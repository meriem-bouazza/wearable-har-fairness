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
| Features | `features.py` | Per axis and per vector magnitude of each sensor: mean, std, min, max, median, IQR, energy and dominant frequency. |
| Model | `train_eval.py` | Random forest (`class_weight="balanced"`), leave-one-subject-out (LOSO) with `LeaveOneGroupOut` grouped by participant. The result is one macro-F1 per person and one F1 per person and activity. |
| Fairness | `fairness.py` | Groups: `sex` and `activity_level` (active = `active_days >= 5`). Mann-Whitney U test with rank-biserial effect size, mean F1 gap per activity, and OLS `macro_f1 ~ C(sex) + active_days + height_cm`. |
| Balanced training | `balanced.py` | Same LOSO, but every training set is downsampled so that both groups contribute equally (`balance_on: windows` or `participants`). |
| Plots | `plots.py` | Boxplot of per-person macro-F1 by group and bar chart of F1 per activity by group. |

Per-person macro-F1 averages only over the activities that person actually
performed.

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

### Known data issues (status 2026-12-06)

`uv run python scripts/run_pipeline.py --load-only` loads 21 trials from 20
participants (P12 has two sessions, S12 and S17). With the current settings
(three joints, four excluded activities) this gives 5415 windows; every
participant has between 182 and 631 windows.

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
- **Missing `active_days`:** 4 of 20 people in `participants.csv` have no value
  yet. They stay in the sex comparison but are left out of the activity-level
  comparison and the OLS model until the value is known.
- **Very short activities:** `throw_ball`, `catch_ball`, `shaking_hands` and
  `open_door` give almost no clean 2 s windows. They are excluded, see
  "Limitations".
- **Few `drinking` windows for some people:** drinking lasts only a few
  seconds, so some participants have very few drinking windows (P04: 1, P08: 2,
  P03/P05/P14: 3). Their drinking F1 is therefore unstable.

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
| `handedness` | `right` / `left` | Dominant hand |
| `active_days` | int 0–7 | Number of days in the last week with at least 30 minutes of physical activity that raised the breathing rate (single-item measure, Milton et al. 2011). |

`active_threshold_days` in `config.yaml` (default 5) sets the active / less
active split.

## Usage

```bash
# Test the whole pipeline with synthetic data (no real data needed)
uv run python scripts/run_pipeline.py --synthetic

# Real data: only load + windowing, prints per-trial and per-person window counts
uv run python scripts/run_pipeline.py --load-only

# Full analysis on real data (needs data/metadata/participants.csv)
uv run python scripts/run_pipeline.py
```

Results are written to `results/synthetic/` or `results/real/`:

| File | Content |
|---|---|
| `recording_summary.csv`, `windows_per_participant.csv` | Data checks: NaN share per joint, windows per person and activity |
| `per_person_f1.csv`, `per_person_activity_f1.csv` | LOSO scores with group information |
| `group_tests.csv` | Mann-Whitney U, p-value and rank-biserial r for sex and activity level |
| `activity_gaps_<group>.csv` | Mean F1 per activity and group, sorted by gap |
| `ols_coefficients.csv`, `ols_summary.txt` | OLS model `macro_f1 ~ C(sex) + active_days + height_cm` |
| `ols_coefficients_no_height.csv` | Same model without height. Compare the sex coefficient with and without height (sub-question 2) |
| `balanced_<group>_*` | Same outputs with balanced training |
| `*.png` | Boxplots and bar charts |

The synthetic data (sine waves plus noise) mean nothing. Their group results
only show that the code runs.

Explore one recording in `notebooks/01_explore_data.ipynb`
(`uv run jupyter lab`).

## Project structure

```text
config.yaml                 # paths and parameters
src/har_fairness/           # config, load_data, windowing, features, train_eval, fairness, balanced, plots
scripts/run_pipeline.py     # end-to-end run
notebooks/                  # exploration
tests/                      # pytest
docs/decisions.md           # decision log: what we decided, when and why
data/metadata/              # participants.csv (local only) + fake example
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
- About 20 participants: group tests have low power. Report effect sizes and
  confidence intervals, not only p-values.
- The balanced experiment downsamples randomly with one seed. TODO: repeat
  with several seeds.
