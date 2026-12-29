# Poster texts: discussion, limitations, next steps, conclusion (#48)

Texts as on the final poster (course template, A1 portrait, version of 27 Dec 2026):
the Discussion box with the Limitations, the "Next steps" box and the take-home
message. Introduction, Methods, Dataset and figure captions are in
`docs/poster_texts.md`. All numbers come from the final run (#34).

## Discussion: No gap found, but no proof of fairness

- **SQ1:** Gaps up to 0.10 (sex) and 0.05 (activity level) remain possible. Largest
  per-activity gaps (exploratory): stairs down +0.087 by sex, sitting −0.073 by
  activity level.
- **SQ2:** Height and sex are too strongly linked (r = 0.70) to separate.
- **SQ3:** Balancing changes no gap measurably; balancing by persons costs a little
  macro-F1.
- **Extensions:** Sensor data did not predict sex detectably better than chance
  (0.64, p = 0.075); the strongest features are gravity-related, suggesting sensor
  orientation or body build rather than movement.
- **Why inconclusive?** One person shifts the mean gap (sensitivity check) by sex
  from +0.029 to +0.008.

### Limitations

- Small sample: only gaps of about 0.055–0.065 detectable with 80 % power.
- Only students aged 20–30.
- Activity level from one self-reported question.
- Sex, activity level, scenario and sensor set overlap.
- Few windows per person and activity (as few as 5).
- Per-activity gaps exploratory (8 uncorrected comparisons).

**Take-home:** no recognition gap by sex or activity level was detected, but
equivalence was not shown. Fairness checks need much larger samples.

## Next steps: How many people would we need?

**≈ 70** persons per group needed to show equal performance

- More diverse sample (age, fitness, health conditions).
- Validated activity measure (e.g. IPAQ) or accelerometer-based activity level.
- Balanced recording design: same scenario and sensor set for all groups.
- More repetitions per activity; test deep learning models (e.g. 1D-CNN).
