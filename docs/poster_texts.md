# Poster texts: introduction, methods, dataset (#47)

Texts for the course poster template (A1 portrait, boxes: Introduction, Methods,
Results, Discussion, Next steps, Dataset, References). Results come from #46,
Discussion and Next steps from #48. All facts match `docs/decisions.md` and the final
run (#34). Word counts are given per box so the texts can be shortened if needed.

Note: in the template the box under "Methods" on the lower right is also titled
"Methods", but its prompt asks for next steps. Rename it to "Next steps".

## Introduction (about 120 words)

Wearable sensors recognise everyday activities and are used in health monitoring and
rehabilitation [1]. Such models are usually judged by their average accuracy. An
average can hide groups of people for whom recognition works worse, as shown for
face recognition [2]. In activity recognition, movements, body size or fitness may
differ from most of the training data. If a model works less well for some groups,
health decisions based on it are less reliable for exactly these people.

**Does wearable activity recognition work equally well for everyone?**

1. Does accuracy differ between women and men, and between physically active and
   less active people? For which activities is the gap largest?
2. Are the differences explained by sex or activity level themselves, or by body
   height?
3. Does balanced training reduce the differences?

## Methods (about 150 words)

- **Preprocessing:** synchronisation with the course pipeline (commit 2684eee);
  windowing, labelling and exclusions are our own. 2 s windows, 50 % overlap; only
  windows with one activity label. Very short activities (throw and catch ball,
  shaking hands, open door) are excluded.
- **Features and model:** left wrist, torso, right thigh; 8 statistics per axis and
  vector magnitude (192 features); random forest [3] with 200 trees and balanced
  class weights, 9 activities.
- **Leave-one-person-out:** each person is tested by a model that never saw their
  data, so the score reflects new users; 5 seeds.
- **Fairness measure:** macro-F1 per person over 8 activities. Group gap = difference
  of group medians with 95 % bootstrap CI, Mann-Whitney U, rank-biserial r.
- **Equivalence:** groups count as equal only if the 90 % CI lies within ±0.03 [4];
  power simulation for the smallest detectable gap.
- **Sub-questions:** mixed model with and without body height; training balanced by
  windows or persons.

## Dataset (about 60 words)

The dataset was recorded by a large group of DAISY students, not by us alone.
24 adults aged 20–30 (10 women, 14 men), 27 recordings, sensors on both wrists,
torso and right thigh, two scenarios with everyday activities. Activity level was
self-reported (days with at least 30 minutes of activity last week); active = at
least 5 days, in line with the WHO recommendation [5].

Keep the template line: "Data was recorded using MBientLab MetaMotionS devices
(Accelerometer at 50Hz, ±8g, Gyroscope at 50Hz, ±2000°)." Add the Zenodo link if it
exists by then.

## References

1. Bulling A, Blanke U, Schiele B. A tutorial on human activity recognition using
   body-worn inertial sensors. ACM Computing Surveys, 2014. DOI 10.1145/2499621
2. Buolamwini J, Gebru T. Gender Shades: Intersectional accuracy disparities in
   commercial gender classification. Proceedings of Machine Learning Research 81,
   2018.
3. Breiman L. Random forests. Machine Learning, 2001. DOI 10.1023/A:1010933404324
4. Lakens D. Equivalence tests: A practical primer for t tests, correlations, and
   meta-analyses. Social Psychological and Personality Science, 2017.
   DOI 10.1177/1948550617697177
5. Bull FC et al. World Health Organization 2020 guidelines on physical activity and
   sedentary behaviour. British Journal of Sports Medicine, 2020.
   DOI 10.1136/bjsports-2020-102955
