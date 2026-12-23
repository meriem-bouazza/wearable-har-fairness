# Poster texts: motivation, research question, methods (#47)

Texts for the course template (A1 portrait). Discussion, limitations and conclusion
are in #48, figures in #46. All facts match `docs/decisions.md` and the final run (#34).
Word counts are given per box so the texts can be shortened in the template if needed.

## Motivation (about 70 words)

Wearable sensors recognise everyday activities and are used in health monitoring and
rehabilitation. Such models are usually judged by their average accuracy. An average
can hide groups of people for whom recognition works worse, for example because their
movements, body size or fitness differ from most of the training data. If a model
works less well for some groups, health decisions based on it can be less reliable
for exactly these people.

## Research question (about 60 words)

**Does wearable activity recognition work equally well for everyone?**

1. Does recognition accuracy differ between women and men, and between physically
   active and less active people? For which activities is the gap largest?
2. Are the differences explained by sex or activity level themselves, or by body
   height as a confounder?
3. Does balanced training reduce the differences?

## Data (about 50 words)

24 students aged 20–30 (10 women, 14 men), 27 recordings with acceleration and
gyroscope sensors on both wrists, torso and right thigh, two recording scenarios.
Details: see the dataset poster. Activity level was self-reported as a single item
(days with at least 30 minutes of activity in the last week); active = at least
5 days, following the WHO recommendation of 150 minutes per week.

## Preprocessing (about 45 words)

Synchronisation with the course pipeline (commit 2684eee); windowing, labelling and
exclusions are our own. 2 s windows with 50 % overlap at 50 Hz; only windows with a
single activity label are kept. Very short activities (throw and catch ball, shaking
hands, open door) are excluded.

## Pipeline (about 70 words)

- **Sensors:** left wrist, torso, right thigh (the right wrist failed in two
  recordings and is left out)
- **Features:** mean, SD, min, max, median, IQR, energy and dominant frequency per
  axis and vector magnitude (192 features)
- **Model:** random forest (200 trees, balanced class weights), 9 activities
- **Leave-one-person-out:** each person is tested by a model that never saw their
  data; repeated with 5 seeds

## Evaluation (about 90 words)

- **Per-person macro-F1** over 8 activities (drinking is left out: too few windows
  per person), averaged over the 5 seeds
- **Group gaps:** difference of the group medians (men − women, active − less
  active) with 95 % bootstrap CIs (10,000 resamples), Mann-Whitney U and
  rank-biserial r
- **Equivalence:** groups count as equivalent only if the 90 % CI of the median and
  mean difference lies within ±0.03 macro-F1
- **Power:** simulated smallest gap detectable with 80 % power, and the number of
  persons needed for equivalence
- **Sub-question 2:** mixed model on F1 per person and activity, with and without
  body height
- **Sub-question 3:** training sets balanced by windows (main) or by persons
- **Additional checks:** five classifiers; can sex and activity level be predicted
  from the sensor data?
