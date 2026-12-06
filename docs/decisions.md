# Decisions

| Date | Decision | Reason | Who |
|---|---|---|---|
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
- drinking has only 1–3 windows for some persons: keep, exclude, or macro-F1 only over activities with ≥ 5 windows? (#7)
- right_thigh slipped in many sessions: keep or drop? (after #4)
