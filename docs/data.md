# Data

Details on the data behind the [README](../README.md): raw recordings, labels, exclusions,
known data issues and the local metadata files. Decisions and their reasons are in
[decisions.md](decisions.md).

## Raw recordings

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
- Sensors: MbientLab MetaMotionS (accelerometer and gyroscope) at four positions; two sensor sets (A/B) of the same type.
- Joints recorded: `left_wrist`, `right_wrist`, `torso`, `right_thigh`.
  Sampling is about 50 Hz but not exactly even; the synchronizer resamples to
  exactly 50 Hz.
- Joints used as model input: `left_wrist`, `torso`, `right_thigh` (`joints`
  in `config.yaml`). `right_wrist` is left out because its battery ran empty in
  S03 and S04 (see [Known data issues](#known-data-issues-final-data-set-2026-12-18)); with it, P03 and P04 would lose all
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
  [Limitations in detail](#limitations-in-detail)). Their samples count as unlabelled, so every window that
  touches them is dropped instead of getting a neighbouring label.
- Excluded time ranges: windows that overlap a range in `excluded_time_ranges`
  are dropped. The ranges use the clock of the trial's `*_labels.csv` (the
  recording protocol), not seconds since the sync flip; the code converts them
  with the same offset as the course repo. `end_s: null` means until the end of
  the recording. Currently: P06 from 650 s on (see [Known data issues](#known-data-issues-final-data-set-2026-12-18)).

Data are never committed. `data/*` and `results/*` are in `.gitignore`.

## Excluded participants and sessions

Two lists in `config.yaml` leave data out of the analysis. Matching trials are
skipped when the raw data are loaded; the raw files stay untouched.

| Setting | Value | Reason |
|---|---|---|
| `excluded_participants` | `[]` | No participant is excluded. |
| `excluded_sessions` | `[S01, S02]` | Test runs of P01. P01's valid recording is session S18. There are no S01/S02 trials in the current raw data. |

Both lists are applied to the trial ID (`YYYYMMDD_Pxx_Sxx_SCxx`), so they also
work if such trials are added to `data/raw` later.

## Known data issues (final data set, 2026-12-18)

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
  about 0.04 macro-F1 for everyone. Details in [decisions.md](decisions.md).
- **Slipped thigh sensors:** in 8 persons the thigh sensor slipped during the
  activities (`thigh_slipped` in `sessions.csv`). Apart from the P06 cut, their
  windows stay in the main analysis; a sensitivity analysis leaves out the other
  seven.
- **`active_days`:** filled in for all 24 participants.
- **Very short activities:** `throw_ball`, `catch_ball`, `shaking_hands` and
  `open_door` give almost no clean 2 s windows. They are excluded, see
  [Limitations in detail](#limitations-in-detail).
- **Few `drinking` windows for some people:** drinking lasts only a few
  seconds, so some participants have very few drinking windows (P04: 1, P08: 2,
  P03/P05/P06/P14: 3, P09/P12: 4). Their drinking F1 is therefore unstable, so drinking is
  not part of the per-person macro-F1 (see [Main metric](usage.md#main-metric-per-person-macro-f1)).

## Participant metadata (`data/metadata/participants.csv`)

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

## Session metadata (`data/metadata/sessions.csv`)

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

## How the course repo is used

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

## Limitations in detail

The [README](../README.md#limitations) lists the limitations in short form; this is the
full text.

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
  [Raw recordings](#raw-recordings)), which mainly affects `drinking`. With the right wrist added, the mean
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
  walking; the stair labels and signals show no recording error (P24's thigh sensor
  slipped later, during running), so P24 stays in all main results.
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
