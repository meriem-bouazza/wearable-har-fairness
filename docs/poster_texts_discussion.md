# Poster texts: discussion, limitations, next steps, conclusion (#48)

Texts for the course poster template (A1 portrait): the Discussion box, the Limitations, the box titled
"Next steps" and a take-home message. Results and their figures come from #46, Introduction and Methods
from #47. All numbers come from the final run (#34); sources: README "Key results", `docs/data.md`
("Limitations in detail"), `results/poster/captions.md`. Word counts are given per box.

## Discussion (about 173 words)

**SQ1 – Gaps.** No gap was detected by sex or by activity level, but equivalence within ±0.03 was not
shown either. The 95 % CIs still allow gaps of up to about 0.10 (sex) and 0.05 (activity level). The
result is inconclusive, not evidence of equal recognition.

**SQ2 – Body height.** Height and sex are strongly correlated (r = 0.70), so their effects cannot be
separated. Adding height does not change the conclusion for sex.

**SQ3 – Balanced training.** Balancing changes neither gap detectably. Balancing by participants costs a
little accuracy (macro-F1 −0.007 for sex, −0.004 for activity level).

**Extensions.** No model changes the gaps detectably; sex is not detectably predictable from the sensor
data, while height alone predicts it well. The most informative features for sex were gravity-related (sensor orientation),
suggesting body build or sensor placement rather than movement itself.

**What this means.** With 24 persons, single individuals move the mean gaps: without P24, the mean gap by
sex falls from +0.029 to +0.008. About 70 persons per group would be needed to show equivalence. A study
of this size cannot show whether recognition works equally well for everyone.

## Limitations (about 79 words)

- Small sample (24 persons): only gaps of about 0.055–0.065 are detectable with 80 % power.
- Only students aged 20–30; results may not hold for other age groups.
- Activity level from one self-reported question (days with at least 30 minutes of activity).
- Sex, activity level, scenario and sensor set overlap and cannot be fully separated.
- Few windows per person and activity (as few as 5), so per-person scores are noisy.
- Per-activity gaps are exploratory (8 comparisons, not corrected for multiple testing).

## Next steps (about 60 words)

- Recruit a larger and more diverse sample: about 70 persons per group to test equivalence.
- Measure activity level with a validated questionnaire (e.g. IPAQ) or with accelerometer data.
- Use a balanced recording design: the same scenario and sensor set for all groups.
- Record more repetitions per activity for more windows per person, and test deep learning models
  (e.g. a 1D-CNN).

## Conclusion (24 words)

With 24 persons, no recognition gap by sex or activity level was detected, but equivalence was not
shown: fairness checks need much larger samples.
