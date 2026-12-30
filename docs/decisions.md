# Decisions

Newest first. Add new decisions at the top in the same format.

- **2026-12-30 – New course dataset version not used** (Meriem)\
  The course group uploaded a revised dataset version (final_data, 30 Dec) in a new format. Compared by content without retraining: event labels and sensor durations identical for all 25 included sessions; activity segments differ only in S18 (2 overlapping segments missing) and S28 (4 segments missing); S03 and S04 are not included in the new version. Our analysis keeps the data frozen on 18 Dec\
  *Why:* No reported result is affected (S28 has 0 windows in our run; S18 only loses two overlapping segments). Switching after seeing the results would be a results-driven change

- **2026-12-19 – S30 (P24) counted as thigh_slipped (#34)** (Meriem)\
  thigh_slipped set to true for S30: same rule as P09/P22, found in the P24 check. Angle of the thigh sensor in the walking after running against the walking before running: P24 24.3°, P09 21.7°, P22 11.4°, P06 154.7° (P06 is cut from 650 s). The sensor shifted during running (about 917–934 s label-file time), after the stairs. All windows stay in the main analysis; only the sensitivity analysis without slipped thigh sensors changes (P24 is now left out there). Step 5 rerun, no retraining\
  *Why:* The same rule for every session. The shift is as small as in P09/P22 and far from P06. Found after seeing the final results

- **2026-12-18 – Influence analysis and P24 check (#34)** (Meriem)\
  Added after seeing the final results. Leave-one-person-out influence analysis on the existing per-person scores (no retraining): for each of the 24 persons, recompute the sex and activity-level gaps (median and mean) and the #23 sex and active_days coefficients without that person. Raw-data check of P24's stair segments (sensor signals and label times). P24 stays in all main results. Median remains the primary measure; mean is reported alongside\
  *Why:* P24 has the lowest macro-F1 (0.711) and seems to drive the mean gap and the active_days effect; checking every person avoids singling out one result-driven exclusion

- **2026-12-18 – Sensitivity analysis with four joints (#34)** (Meriem)\
  Main analysis stays with three joints (left wrist, torso, right thigh). As a sensitivity analysis, the final run is repeated with the right wrist added; sessions without a usable right-wrist recording are excluded in this run only. Reported: mean per-person macro-F1, drinking F1, and the sex and activity-level gaps with CI. Logged before running\
  *Why:* #16 showed a small accuracy gain with four joints but did not check group gaps; adding a sensor could help groups differently. Switching the main analysis after seeing #16 would be a results-driven choice and would remove participants (e.g. P04)

- **2026-12-18 – Final data set** (Meriem)\
  One additional woman (P24, S30, recorded 18 Dec, SC01) was measured and added. Data frozen on 18 Dec. Final data: 24 persons, 10 women / 14 men, 6458 windows\
  *Why:* No further participants could be recruited in time; the final run (#34) had not started yet, so including her changes no result already reported. Scenario is a covariate in the models, so the deviation is accounted for

- **2026-12-15 – Predicting sex and activity level from sensor data (#29)** (Meriem)\
  Same windows, features and 3 joints as the main pipeline, all 8 activities (drinking excluded). Random Forest, leave-one-person-out: train on all windows of the other persons, predict each window of the held-out person. Person prediction = majority vote over its windows (tie: mean predicted probability). Targets: sex, and active (active_days ≥ 5) vs less active, separately. Metric: person-level balanced accuracy (groups are unequal), plus window-level ROC AUC. Significance: permutation test, labels shuffled at person level, 1,000 permutations, seed 42. Also per activity: same analysis using only windows of one activity. Counter-check for sex: predict sex from height_cm alone (logistic regression, same LOSO) to see whether sensors add anything beyond body height. Logged before running. Deviation (runtime): permutation tests use 10-tree forests (1,000 permutations for sex and activity level, 200 per activity); the observed value for each p-value is computed with the same 10-tree forest. The 200-tree results are reported separately. Logged at the start of the run\
  *Why:* Prof feedback 11 Dec. If a model can recognise sex or activity level from movement, this information is in the signals and an activity model could treat groups differently; also relevant for privacy

- **2026-12-15 – Sub-question 2 (#23): sensitivity run without outlier cells** (Meriem)\
  Exploratory, added after seeing the residuals: person × activity cells with |standardised residual| > 3 in the main mixed model are dropped (currently P17 stairs_down, P04 stairs_up, P03 stairs_up) and the mixed models with and without height are refitted; saved as `subq2_sensitivity_no_outliers.csv`\
  *Why:* Three stair cells with F1 ≤ 0.23 give heavy lower tails; checks whether they drive the sex and height coefficients

- **2026-12-15 – Sub-question 2 (#23): cluster bootstrap for sex and height** (Meriem)\
  Robustness check for the Wald CIs, added after first results: persons resampled with replacement (2,000 resamples, numpy `default_rng(42)`), duplicated persons get separate random intercepts, session terms rebuilt in each resample (terms without variation dropped, identical "both" terms merged); each resample fits the mixed model with height (with sex × activity) with Powell and Nelder-Mead and counts as converged only if both reach the same optimum, otherwise it is counted as failed and left out; percentile 95 % CI of the sex and height coefficients over the converged resamples, reported with the number of failed resamples\
  *Why:* Wald CIs from 20 persons may be too narrow; Powell and Nelder-Mead only (without the default chain) keep the run at about 20 minutes

- **2026-12-15 – Sub-question 2 (#23): coding and fitting details** (Meriem)\
  P12 is the only person with sessions in both scenarios and both sensor sets, so the two "both" dummies are identical; they are merged into one term both_sessions (other VIF ≤ 2.4). Mixed models are fitted with Powell, Nelder-Mead and the statsmodels default chain; converged = at least two optimizers reach the same optimum, the best REML fit is used; the interaction is dropped only if this fails. Sessions per person = sessions with windows in the LOSO run (S28: 0 windows; S29 not in the current run)\
  *Why:* The logged model is not estimable with two identical dummies; the default optimizer stops short of the optimum (Powell and Nelder-Mead agree, same sex coefficient as the model without interaction)

- **2026-12-15 – Model for sub-question 2 (#23)** (Meriem)\
  Main: linear mixed-effects model on per-person per-activity F1 (8 activities, without drinking): F1 ~ sex × activity + active_days + height_cm + scenario + sensor_set + (1 | person), statsmodels mixedlm. Counter-check: person-level OLS macro_f1 ~ sex + active_days + height_cm, with and without height. Persons with sessions in both scenarios/sets coded as "both". Logged before running\
  *Why:* Uses all activities per person while accounting for repeated measures; adjusts for confounders found in #6 and #18 at the same time

- **2026-12-15 – trial_id corrected in labels of S26 and S28** (Meriem)\
  The labels files of S26 and S28 contained a wrong trial_id (S24 and S27); corrected in Teams and locally, only the trial_id column changed. Our loader uses the folder name, so results were not affected\
  *Why:* Consistent raw data for all groups and for the Zenodo release

- **2026-12-15 – Pinned course repo version** (Meriem)\
  All results use the synchronisation code of human_activity_recognition_zdd2026 at commit 2684eee (main, 2026-11-27). Before the final run (#34) we check whether the course repo changed and note the commit used\
  *Why:* Our loader imports synchronize_trial and shift_times_to_sync_flip from the course repo; changes there would change our windows without warning

- **2026-12-15 – P02 and P07 now assigned** (Meriem)\
  P02 (previously a test entry without data) and P07 (previously unused) are real participants measured on 2026-12-11 (S26, S27); P02 removed from excluded_participants. Replaces the entries of 2026-12-06 on P02 and P07\
  *Why:* No recordings existed under these IDs, so reusing them causes no mix-up

- **2026-12-15 – Several sessions per participant** (Meriem)\
  All valid sessions of a participant are used (P12: S12+S17, P17: S19+S29); LOSO groups by participant. S28 (P03) currently yields 0 windows: sync flip detection on left_wrist finds 679 s between the flips vs 618.9 s in the labels file (> 5 s tolerance), so left_wrist is set to NaN. P03 uses S03 only until this is resolved\
  *Why:* More data per person without leaking the person into training; same rule as for P12

- **2026-12-15 – Planned scenario for additional women** (Meriem, Vipu)\
  Additional women (target 5, by 17 Dec) are all measured in scenario SC02. Logged before measuring. Update 18 Dec: one additional woman (P24) was measured, in SC01\
  *Why:* More data in SC02 and more women; reduces the overlap of activity level with scenario

- **2026-12-13 – How balanced training is evaluated (#24)** (Vipu)\
  `scripts/compare_balancing.py`: unbalanced vs. balanced by windows (main) and by participants (counter-check), separately for sex and activity level (≥ 5), random forest, 5 seeds. Outcomes: median gap with 95 % bootstrap CI before and after, paired change of the gap and of the mean per-person macro-F1 (same persons, 95 % bootstrap CI). "Balancing reduces the gap" only if the gap moves towards 0 and the CI of the change excludes 0; per-activity gaps are exploratory\
  *Why:* Logged before the first run of this script so the criterion cannot follow the results; first balanced results by windows from `run_pipeline.py` already existed

- **2026-12-13 – Model comparison (#28): details of the runs** (Vipu)\
  Changes to the model list of 2026-12-11: HistGradientBoosting runs once instead of with 5 seeds; logistic regression uses `max_iter=5000` instead of the default 100. Added: paired comparison of every model with the random forest on the same persons (mean macro-F1 and change of both group gaps, 95 % bootstrap CIs)\
  *Why:* All 5 seeds of HistGradientBoosting gave identical scores (no early stopping or subsampling below 10,000 training windows), so one run gives the same result in a fifth of the time; the higher limit only makes sure that the solver converges; the paired comparison answers directly whether the results depend on the model. `max_iter` and the paired comparison were set before the first run on real data, the single run after it

- **2026-12-13 – Remaining baseline difference between machines** (Meriem, Vipu)\
  Same uv.lock, package versions and Python (3.12.16, pinned in `.python-version`); median and min differ by ≤ 0.003 between macOS arm64 and Windows x86_64 (mean, SD, max identical). On macOS, Python 3.12.13 and 3.12.16 give identical results\
  *Why:* Below the SD across seeds (0.010); likely floating-point differences between platforms. All final results are computed on one machine (Meriem's) for consistency

- **2026-12-11 – Right wrist and drinking: hypothesis supported, main model stays at 3 joints** (Vipu)\
  On the 18 persons with right_wrist (without P03, P04), same 4916 windows and 5 seeds (`scripts/compare_right_wrist.py`): adding right_wrist raises drinking recall from 0.695 to 0.836 and drinking F1 from 0.638 to 0.714; drinking predicted as sitting drops from 28.6 % to 15.8 %, sitting predicted as drinking rises slightly from 21.9 % to 24.4 %; mean per-person macro-F1 0.924 → 0.931 (median 0.930 → 0.940). The gain comes from the right-handed persons (drinking recall, mean over persons, 0.602 → 0.851, n = 16); the left-handed person is already high without right_wrist (0.875 → 0.867, n = 1, indicative only); one ambidextrous person with 4 drinking windows (0.250 → 0.650). The main model keeps 3 joints\
  *Why:* The missing right wrist explains a large part of the drinking errors, but a 4-joint main model would drop P03 and P04 (2 of 20 persons) from all group comparisons; drinking is not in the per-person macro-F1 anyway
  
- **2026-12-11 – Balancing for #24 by windows, persons as counter-check** (Vipu)\
  Main balanced run keeps all persons and downsamples windows so both groups contribute the same number of windows (`balance_on: windows`, as before); counter-check with `balance_on: participants` (drops random persons of the larger group); both for sex and activity level (≥ 5), 5 seeds\
  *Why:* With 20 persons, dropping whole persons removes up to 5 persons per fold (e.g. 7 vs 12 at activity ≥ 5); window balancing keeps every person in training

- **2026-12-11 – Model list for the model comparison (#28)** (Vipu)\
  Random forest (main), logistic regression, SVM (RBF), k-nearest neighbours (k = 5), HistGradientBoosting; 1D-CNN only if time allows. Same window features and LOSO for all; one StandardScaler fitted on each training fold for every model; scikit-learn defaults otherwise, `class_weight="balanced"` where the model supports it (all except kNN); 5 seeds for RF and HistGradientBoosting, one run for the deterministic models. Per model: mean per-person macro-F1, drinking F1, runtime, group gaps by sex and activity level (≥ 5) with `analyze_by_group.py`\
  *Why:* Logged before running so the choice of models and settings cannot follow the results

- **2026-12-11 – Prof feedback: two new questions** (Vipu)\
  (1) Compare several models: do accuracy and group gaps depend on the model? (#28) (2) Can sex and activity level be predicted from the sensor data? (#29)\
  *Why:* If the gaps are model-specific, the RF result alone is not enough; if group membership is in the signals, an activity model could treat groups differently (also a privacy question)

- **2026-12-10 – Main outcome stays primary** (Meriem)\
  The hard-activities outcome is reported as a secondary check only; the 8-activity macro-F1 remains the primary outcome\
  *Why:* The hard outcome is about twice as variable across persons (SD 0.095 vs 0.050), so it is less, not more, sensitive with 20 persons; it showed no hidden gap

- **2026-12-09 – Computing the second outcome** (Meriem)\
  Mean of per-activity F1 for sitting, stairs_up, stairs_down, walking from the existing LOSO runs (9-class model, 5 seeds), no retraining; same group methods as for the main outcome\
  *Why:* Compares the same model on a more sensitive outcome

- **2026-12-09 – Scenario as confounder for activity level** (Meriem)\
  At ≥ 5, all active persons recorded scenario SC01 (0 of 7 SC02 persons active), so activity level and scenario cannot be separated; scenario and sensor set will be covariates in #23\
  *Why:* Otherwise a scenario effect could be read as an activity-level effect

- **2026-12-09 – Comparison by activity level** (Meriem)\
  Comparison by activity level with the same method as by sex (`scripts/analyze_by_group.py`); differences as active − less_active; main threshold active_days ≥ 5, counter-check ≥ 4\
  *Why:* Positive = active persons are recognised better; one method for both groupings

- **2026-12-09 – Sex × activity-level subgroups** (Meriem)\
  Sex × activity-level subgroups: median and n only, no tests\
  *Why:* Only 2 active women at ≥ 5

- **2026-12-09 – Confounder checks for both groupings** (Meriem)\
  Confounder crosstabs and sensitivity analysis without slipped thigh sensor (sessions.csv) for sex and for activity level (≥ 5 and ≥ 4); sitting by scenario and sensor set only for sex\
  *Why:* Could explain group differences in both groupings; the sitting table was set up for the sitting gap by sex

- **2026-12-09 – Second outcome over harder activities** (Meriem)\
  Second outcome: per-person macro-F1 over the harder activities sitting, stairs_up, stairs_down, walking (defined before computing, not yet calculated)\
  *Why:* Easy activities (jumping_jacks, running, squats, wash_hands) are near F1 = 1 for everyone and hide group gaps (ceiling effect)

- **2026-12-09 – Median-based per-activity gaps** (Meriem)\
  Per-activity gaps use the median per group (as in analyze_by_sex.py); run_pipeline.py aligned on 2026-12-09 (#24, Vipu): `activity_gaps_<group>.csv` and the bar charts show medians (bars = IQR)\
  *Why:* Median is robust with small groups; one definition for all results

- **2026-12-09 – Sign convention men − women** (Meriem)\
  Sign convention men − women everywhere (active − less active for activity level); run_pipeline.py/fairness.py aligned on 2026-12-09 (#24, Vipu): `group_tests.csv` has group_a = male / active and a `median_diff` column\
  *Why:* Avoid contradicting results

- **2026-12-07 – Activity level threshold** (Meriem, Vipu)\
  Active = active_days ≥ 5; sensitivity check with ≥ 4; regression uses active_days as number\
  *Why:* 5 × 30 min = 150 min/week (WHO recommendation); decided before looking at F1 results

- **2026-12-07 – Group comparison method** (Meriem)\
  Compare groups with median, Mann-Whitney U, rank-biserial r and 95 % bootstrap CI (10,000 resamples within each group, seed 42); all differences as men − women\
  *Why:* Few persons per group, F1 not normally distributed; CI shows uncertainty

- **2026-12-07 – Baseline reproduced on a second machine** (Meriem)\
  Reproduced baseline on a second machine: mean, SD, max identical; median and min differ by ≤ 0.003; accepted\
  *Why:* Smaller than SD across seeds (0.010); package versions to be compared

- **2026-12-07 – Equivalence margin** (Meriem)\
  Equivalence margin ±0.03 macro-F1, tested with 90 % bootstrap CI (TOST logic)\
  *Why:* 3 × SD across seeds; a gap below 0.03 is not practically relevant. Note: set after the first comparison by sex, before this test was run

- **2026-12-07 – Confounder checks** (Meriem)\
  Check confounders scenario, sensor set, slipped thigh sensor, handedness; sensitivity analysis without sessions with slipped thigh sensor\
  *Why:* Could explain group differences, especially the sitting gap

- **2026-12-07 – Per-activity gaps exploratory** (Meriem)\
  Per-activity gaps are exploratory (8 comparisons, no correction)\
  *Why:* Avoid over-interpreting single gaps like sitting

- **2026-12-07 – Equivalence definition** (Meriem)\
  Equivalence = 90 % CI of median AND mean difference strictly inside ±0.03\
  *Why:* Avoids picking the more favourable statistic

- **2026-12-07 – Power simulation model** (Meriem)\
  Power simulations resample residuals around each group median, seed 42\
  *Why:* Keeps observed spread without the observed gap; values not capped at 1

- **2026-12-07 – Session metadata file** (Meriem)\
  Session factors in local data/metadata/sessions.csv; fake sessions_example.csv tracked\
  *Why:* Study metadata, like participants.csv

- **2026-12-07 – Persons as unit** (Meriem)\
  Count persons, not sessions; P12 = "both" where sessions differ\
  *Why:* Persons are the unit of comparison

- **2026-12-07 – Sensitivity without slipped thigh** (Meriem)\
  Sensitivity without slipped thigh (except P06), no retraining\
  *Why:* Tests whether these persons drive the result, not model distortion

- **2026-12-07 – sitting by session factor descriptive** (Meriem)\
  sitting by scenario and sensor set: descriptive medians only\
  *Why:* Too few persons per cell for tests

- **2026-12-07 – S15 not counted as thigh_slipped** (Meriem)\
  S15 excluded from thigh_slipped\
  *Why:* Sensors fell off only at the end, after the activities

- **2026-12-07 – 5 seeds, mean per person** (Meriem and Vipu)\
  Each LOSO run (baseline and balanced) is repeated with 5 seeds (`seeds: [0, 1, 2, 3, 4]`). Per person, macro-F1 is the mean over the seeds; all group comparisons use these per-person means. We report each person's SD across seeds and the SD of the per-person means across persons\
  *Why:* One seed mixes random-forest and downsampling noise into the per-person scores we compare between groups

- **2026-12-07 – drinking only as an overall class score** (Meriem and Vipu)\
  drinking stays in training and prediction, but the per-person macro-F1 is computed over the other 8 activities only (explicit label list), and only over those that still occur for the person after all exclusions; missing ones are listed in the output (`missing_activities`). drinking is reported only as one F1 over all persons, always with the note "little data" (`macro_f1_excluded_activities`)\
  *Why:* 8 of 20 persons have fewer than 5 drinking windows (P04: 1), so a per-person drinking F1 is noise from labelling luck in our main metric (#4, #7). See details below

- **2026-12-07 – right_thigh with all axes, P06 cut from 650 s** (Meriem and Vipu)\
  right_thigh: all axes; P06 windows from 650 s onward discarded (`norm_only_joints: []`, `excluded_time_ranges` with `end_s: null`)\
  *Why:* Norm-only features cost about 0.04 macro-F1 for everyone (0.880 vs 0.921, 19 persons, one seed). See details below

- **2026-12-06 – 3 joints, no right wrist** (Meriem)\
  Use 3 joints (no right wrist)\
  *Why:* Sensor 3 battery empty in S03/S04, otherwise P03 and P04 drop out

- **2026-12-06 – Excluded short activities** (Meriem)\
  Exclude throw_ball, catch_ball, shaking_hands, open_door\
  *Why:* Too few windows, make macro-F1 per person unstable

- **2026-12-06 – Drinking rule** (Meriem)\
  drinking inside sitting: shorter label wins\
  *Why:* Otherwise drinking windows are dropped as mixed

- **2026-12-06 – Excluded test person and sessions** (Meriem)\
  Exclude P02, S01, S02\
  *Why:* Test entry / test runs; P01 uses S18

- **2026-12-06 – P03 recording assignment** (Meriem)\
  Recording ..._P03_S03_SC01 is P03, P07 not assigned\
  *Why:* Checked against schedule and session table

- **2026-12-06 – P20/P21 folders renamed** (Meriem)\
  P20/P21 folders renamed to 20261201\
  *Why:* Folder date did not match file names

- **2026-12-05 – Course repo via adapter** (Meriem)\
  Use course repo via adapter, raw data not in this repo\
  *Why:* Course repo not installable; data is personal

- **2026-11-26 – Activity level measure** (Meriem, Vipu, approved by Prof)\
  Activity level as single item (Milton et al. 2011)\
  *Why:* Short, easy to collect afterwards

- **2026-11-26 – Research question** (Meriem, Vipu)\
  Research question: fairness by sex and activity level, Random Forest, LOSO\
  *Why:* Approved by Prof

## Open
- None. The window-level mixed-effects model was not used; decided on 15 Dec to use the mixed model on per-person per-activity F1 instead (see "Model for sub-question 2 (#23)")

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
