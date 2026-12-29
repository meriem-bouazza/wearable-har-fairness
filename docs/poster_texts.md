# Poster texts: introduction, methods, dataset (#47)

Texts as on the final poster (course template, A1 portrait, version of 27 Dec 2026). Results come from #46,
Discussion, limitations and next steps from #48 (`docs/poster_texts_discussion.md`).
All facts match `docs/decisions.md` and the final run (#34).

## Introduction: Average performance can hide who is left behind

Wearable sensors recognise everyday activities and are used in health monitoring and
rehabilitation [1]. Such models are usually judged by their average performance. An
average can hide groups of people for whom recognition works worse, as shown for
gender classification from face images [2]. In activity recognition, movements, body
size or fitness may differ from most of the training data. If a model works less well
for some groups, health decisions based on it are less reliable for exactly these
people.

**Research question:** Does wearable activity recognition work equally well for
everyone?

Sub-questions:

- **SQ1:** Does recognition performance (macro-F1) differ between women and men, and
  between physically active and less active people? For which activities is the gap
  largest?
- **SQ2:** Are the differences explained by sex or activity level themselves, or by
  body height?
- **SQ3:** Does balanced training reduce the differences?

## Methods: From body sensors to a fairness score

- **Data:** acc + gyro on left wrist, torso, right thigh (right wrist
  missing for 2 persons)
- **Preprocessing:** synchronisation with the course pipeline; windowing, labelling
  and exclusions are our own
- **Windows & features:** 2 s windows, 50 % overlap; 8 statistics per axis and
  magnitude (192 features)
- **Model:** random forest [3], 200 trees, balanced class weights, 5 seeds; tested
  leave-one-person-out
- **Fairness:** recognition score per person (macro-F1: how well all activities are
  recognised, 1 = perfect); trained on 9 activities, scored on 8 (drinking: too few
  windows); gap = difference of group medians with 95 % CI
- **Equal?** Only if the 90 % CIs of the median and mean gap lie within ±0.03, i.e.
  the gap is negligible [4]
- **SQ2/SQ3:** mixed model ± body height; balanced training

## Dataset: Recorded by the DAISY course

Shared course dataset recorded by a large group of DAISY students, not by us alone
(see dataset poster). 24 adults aged 20–30 (10 women, 14 men), 27 recordings
(3 persons recorded twice; 26 with usable windows), sensors on both wrists, torso and
right thigh, two scenarios with everyday activities. Activity level self-reported
(days with ≥ 30 min activity last week); active = at least 5 days (5 × 30 min =
150 min per week, the WHO minimum [5]).

Data were recorded using MbientLab MetaMotionS devices (Accelerometer at 50 Hz, ±8 g,
Gyroscope at 50 Hz, ±2000 °/s).

## References

1. Bulling A, Blanke U, Schiele B. ACM Computing Surveys 46(3):33, 2014.
   doi:10.1145/2499621
2. Buolamwini J, Gebru T. Gender Shades. PMLR 81:77–91, 2018.
   proceedings.mlr.press/v81/buolamwini18a.html
3. Breiman L. Random forests. Machine Learning 45(1):5–32, 2001.
   doi:10.1023/A:1010933404324
4. Lakens D. Equivalence tests. Soc Psychol Personal Sci 8(4):355–362, 2017.
   doi:10.1177/1948550617697177
5. Bull FC et al. WHO 2020 guidelines on physical activity. Br J Sports Med
   54(24):1451–1462, 2020. doi:10.1136/bjsports-2020-102955

## Figure captions

- **Results header:** Median recognition score per group (macro-F1, 1 = perfect)
- **A** Macro-F1 per person by group
- **B** Group gaps (median, 95 % CI). Hard activities: sitting, walking, stairs
  up/down. Other models: logistic regression, SVM, kNN, gradient boosting. Slipped:
  thigh sensor shifted during recording.
- **C** Persons needed to show equivalence (±0.03)
- **D** Sex effect with and without body height
- **E** Predicting sex: sensor data vs. height. Random forest with 10 trees
  (permutation test).

## Acknowledgements

Dataset: DAISY course group, winter term 2026/27. Supervision: Prof. Huber.
Course pipeline: commit 2684eee.
