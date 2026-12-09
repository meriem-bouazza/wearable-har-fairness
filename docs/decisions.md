# Decisions

| Date | Decision | Reason | Who |
|---|---|---|---|
| 2026-12-09 | Per-activity gaps use the median per group (as in analyze_by_sex.py); the mean-based gap in run_pipeline.py is to be aligned in the balanced-training issue | Median is robust with small groups; one definition for all results | Meriem |
| 2026-12-09 | Sign convention men − women everywhere; run_pipeline.py/fairness.py currently use female − male and will be aligned in the balanced-training issue | Avoid contradicting results | Meriem |
| 2026-12-07 | Active = active_days ≥ 5; sensitivity check with ≥ 4; regression uses active_days as number | 5 × 30 min = 150 min/week (WHO recommendation); decided before looking at F1 results | Meriem, Vipu |
| 2026-12-07 | Compare groups with median, Mann-Whitney U, rank-biserial r and 95 % bootstrap CI (10,000 resamples within each group, seed 42); all differences as men − women | Few persons per group, F1 not normally distributed; CI shows uncertainty | Meriem |
| 2026-12-07 | Reproduced baseline on a second machine: mean, SD, max identical; median and min differ by ≤ 0.003; accepted | Smaller than SD across seeds (0.010); package versions to be compared | Meriem |
| 2026-12-07 | Equivalence margin ±0.03 macro-F1, tested with 90 % bootstrap CI (TOST logic) | 3 × SD across seeds; a gap below 0.03 is not practically relevant. Note: set after the first comparison by sex, before this test was run | Meriem |
| 2026-12-07 | Check confounders scenario, sensor set, slipped thigh sensor, handedness; sensitivity analysis without sessions with slipped thigh sensor | Could explain group differences, especially the sitting gap | Meriem |
| 2026-12-07 | Per-activity gaps are exploratory (8 comparisons, no correction) | Avoid over-interpreting single gaps like sitting | Meriem |
| 2026-12-07 | Equivalence = 90 % CI of median AND mean difference strictly inside ±0.03 | Avoids picking the more favourable statistic | Meriem |
| 2026-12-07 | Power simulations resample residuals around each group median, seed 42 | Keeps observed spread without the observed gap; values not capped at 1 | Meriem |
| 2026-12-07 | Session factors in local data/metadata/sessions.csv; fake sessions_example.csv tracked | Study metadata, like participants.csv | Meriem |
| 2026-12-07 | Count persons, not sessions; P12 = "both" where sessions differ | Persons are the unit of comparison | Meriem |
| 2026-12-07 | Sensitivity without slipped thigh (except P06), no retraining | Tests whether these persons drive the result, not model distortion | Meriem |
| 2026-12-07 | sitting by scenario and sensor set: descriptive medians only | Too few persons per cell for tests | Meriem |
| 2026-12-07 | S15 excluded from thigh_slipped | Sensors fell off only at the end, after the activities | Meriem |
| 2026-12-07 | Each LOSO run (baseline and balanced) is repeated with 5 seeds (`seeds: [0, 1, 2, 3, 4]`). Per person, macro-F1 is the mean over the seeds; all group comparisons use these per-person means. We report each person's SD across seeds and the SD of the per-person means across persons | One seed mixes random-forest and downsampling noise into the per-person scores we compare between groups | Meriem and Vipu |
| 2026-12-07 | drinking stays in training and prediction, but the per-person macro-F1 is computed over the other 8 activities only (explicit label list), and only over those that still occur for the person after all exclusions; missing ones are listed in the output (`missing_activities`). drinking is reported only as one F1 over all persons, always with the note "little data" (`macro_f1_excluded_activities`) | 8 of 20 persons have fewer than 5 drinking windows (P04: 1), so a per-person drinking F1 is noise from labelling luck in our main metric (#4, #7). See details below | Meriem and Vipu |
| 2026-12-07 | right_thigh: all axes; P06 windows from 650 s onward discarded (`norm_only_joints: []`, `excluded_time_ranges` with `end_s: null`) | Norm-only features cost about 0.04 macro-F1 for everyone (0.880 vs 0.921, 19 persons, one seed). See details below | Meriem and Vipu |
| 2026-12-06 | Use 3 joints (no right wrist) | Sensor 3 battery empty in S03/S04, otherwise P03 and P04 drop out | Meriem |
| 2026-12-06 | Exclude throw_ball, catch_ball, shaking_hands, open_door | Too few windows, make macro-F1 per person unstable | Meriem |
| 2026-12-06 | drinking inside sitting: shorter label wins | Otherwise drinking windows are dropped as mixed | Meriem |
| 2026-12-06 | Exclude P02, S01, S02 | Test entry / test runs; P01 uses S18 | Meriem |
| 2026-12-06 | Recording ..._P03_S03_SC01 is P03, P07 not assigned | Checked against schedule and session table | Meriem |
| 2026-12-06 | P20/P21 folders renamed to 20261201 | Folder date did not match file names | Meriem |
| 2026-12-05 | Use course repo via adapter, raw data not in this repo | Course repo not installable; data is personal | Meriem |
| 2026-11-26 | Activity level as single item (Milton et al. 2011) | Short, easy to collect afterwards | Meriem, Vipu, approved by Prof |
| 2026-11-26 | Research question: fairness by sex and activity level, Random Forest, LOSO | Approved by Prof | Meriem, Vipu |

## Open
- Second outcome macro-F1 over harder activities (sitting, stairs_up, stairs_down, walking): decide before computing (by 14 Dec)
- Window-level mixed-effects model (correct ~ sex × activity + (1|person)) as alternative to person-level regression (discuss with Prof on 11 Dec, decide by 18 Dec)
- Compare package versions with Vipu (numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, scipy 1.18.1)

## Details

### 2026-12-07: 5 seeds, mean per person

- `seeds` in `config.yaml` replaces the single `random_state` for the model; `random_state`
  now only seeds the synthetic data. Each seed sets the random forest and, in the balanced
  experiment, the downsampling.
- Outputs: `per_person_f1.csv` (macro_f1 = mean over seeds, macro_f1_sd_seeds),
  `per_person_f1_per_seed.csv`, and `loso_summary.csv` (SD of the per-person means across
  persons, mean and max SD across seeds within a person).
- First run (2026-12-07, 20 persons): SD across seeds within a person is 0.010 on average
  (max 0.030, P03), much smaller than the SD across persons (0.050).

### 2026-12-07: drinking only as an overall class score

- drinking is a real activity of the protocol, so the model is still trained on it and
  predicts it. A drinking window predicted as e.g. sitting still lowers sitting's precision
  in the per-person macro-F1.
- The per-person macro-F1 (main metric) averages over an explicit list of the other
  8 activities: jumping_jacks, running, sitting, squats, stairs_down, stairs_up, walking,
  wash_hands, and only over those the person still has after all exclusions (e.g. P06 after
  650 s). An activity that is missing is not counted as F1 = 0; it is listed in
  `missing_activities` in `per_person_f1.csv` and printed by the pipeline. With the current
  data no person misses one of the 8 activities.
- drinking gets one F1 over the pooled LOSO predictions of all persons
  (`results/<run>/overall_class_f1.csv`, mean and SD over seeds), always reported with the
  note "little data".
- Rejected alternatives:
  - Exclude drinking completely, like the short gestures: loses a real activity, and the
    model would no longer have to tell drinking apart from sitting.
  - Keep drinking in the per-person macro-F1: with 1–4 windows its F1 is 0 or 1 by chance
    and adds noise to exactly the number we compare between groups.
  - Macro-F1 per person only over activities with ≥ 5 windows: the activity set would differ
    between persons, so their scores would not be comparable.

### 2026-12-07: right_thigh with all axes, P06 cut from 650 s

- The protocol times (656 s, 700 s) are in the clock of the labels file (`start_s` in
  `*_labels.csv`), not in seconds since the sync flip. Checked on the signal: in P06 the
  first sync_flip is at 114.8 s label-file time. The thigh sensor is still (gyro SD ≈ 0.1 dps)
  while the torso moves at 550–570 s after the sync flip (= 665–685 s label-file time),
  starts to come off during running at ca. 540 s (= 655 s) and points the other way after
  reattachment (mean acc y changes from about -1.0 g to +0.9 g). The config stores 650 s in
  label-file time with `end_s: null` (= end of recording); the code subtracts the same offset
  as the shared repo's `shift_times_to_sync_flip` (here from 535.2 s after the sync flip).
- P06 windows per activity (no exclusion / 650–705 s only / 650 s to end): drinking 5/5/3,
  jumping_jacks 24/24/24, running 19/7/7, sitting 8/8/7, squats 27/27/27, stairs_down 9/9/9,
  stairs_up 11/11/11, walking 94/94/77, wash_hands 6/6/6; total 203/191/171. No activity is
  missing for P06, because every activity also occurs before 650 s.
- Why not norm-only for right_thigh (option A): it would keep P06's rotated windows usable,
  but costs about 0.04 macro-F1 for everyone. Runs without P06:
  - one seed (2026-12-07): 0.880 norm-only vs 0.921 all axes, 16 of 19 persons lower.
  - 5 seeds (2026-12-07): 0.877 vs 0.918; 18 of 19 persons lower. Largest drops in pooled F1:
    stairs_up 0.657 vs 0.831, sitting 0.717 vs 0.795, wash_hands 0.912 vs 0.962.
  - Reproduce (results in `results/check_thigh_*_without_P06/`):
    `uv run python scripts/run_pipeline.py --skip-balanced --run-name check_thigh_all_axes_without_P06 --set "excluded_participants=[P02, P06]"`
    and the same with `--run-name check_thigh_norm_only_without_P06 --set "norm_only_joints=[right_thigh]"`.
- Rejected alternatives:
  - Norm-only right_thigh features for everyone (option A): see the cost above.
  - Drop P06: loses one of 20 persons for a sensor problem, the same reason we did not drop
    P03/P04 for the right wrist.
  - Cut only 650–705 s: P06's thigh windows after reattachment would have rotated axes that
    do not match the training data.
  - Rotate P06's thigh signal back after reattachment: not done now, only an outlook
    (needs an estimate of the rotation, e.g. from the gravity direction while walking).
