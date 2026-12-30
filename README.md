# wearable-har-fairness

We test whether wearable activity recognition works equally well for women and men,
and for physically active and less active people.

## Research question

**Does wearable activity recognition work equally well for everyone? Comparing
recognition accuracy by sex and physical activity level.**

1. Does macro-F1 differ between women and men, and between physically active and
   less active people? For which activities is the gap largest?
2. Are the differences explained by sex or activity level themselves, or by body
   height as a confounder?
3. Does balanced training reduce the differences?

## Key results

Final run of 18/19 Dec 2026 (#34): 24 persons (10 women / 14 men; 10 active / 14 less
active), 6458 windows, random forest, leave-one-subject-out, 5 seeds. The mean
per-person macro-F1 is 0.919 (median 0.941, range 0.711 to 0.980).

| Comparison | Medians (first / second group) | Median gap [95 % CI] | p | Rank-biserial r |
|---|---|---|---|---|
| Sex (men − women) | 0.935 / 0.944 | −0.009 [−0.037, 0.099] | 0.50 | +0.17 |
| Activity level (active − less active) | 0.931 / 0.944 | −0.014 [−0.039, 0.048] | 0.62 | +0.13 |

1. **Gaps:** no difference was detected, but equivalence within ±0.03 was not shown, so the result is inconclusive and does not prove equal performance. The median gaps and the mean gaps (+0.029 sex, +0.019 activity level) point in opposite directions: a few low scores pull down one group's mean without moving its median much (see "Influence of single persons" under [Limitations](#limitations)). The largest per-activity gaps are `stairs_down` by sex (+0.087) and `sitting` by activity level (−0.073); these are exploratory.
2. **Body height:** the sex coefficient of the mixed model is not detectable with height (+0.019 [−0.051, 0.090]) or without it (+0.006 [−0.046, 0.058]). Sex and height are strongly correlated (r = 0.70).
3. **Balanced training:** no detectable change of either gap. When balancing by windows, the gap changes by +0.006 [−0.013, 0.019] (sex) and −0.006 [−0.023, 0.012] (activity level). The mean macro-F1 is 0.912 to 0.917 with balancing and 0.919 without.

**Further questions:** none of the five models shows a detectable group gap. Predicting sex or activity level from the sensor data is not detectably better than chance (permutation test with a smaller random forest of 10 trees: p = 0.075 and 0.74). Body height alone predicts sex well (balanced accuracy 0.86, p = 0.002).

Reasons for all analysis choices: [docs/decisions.md](docs/decisions.md).

## Method overview

| Step | What happens |
|---|---|
| Load | Synchronise all sensors with the course repo's code and resample to 50 Hz |
| Windows | 2 s windows with 50 % overlap; only windows with one activity label |
| Features | 8 statistics per axis and vector magnitude of each sensor (left wrist, torso, right thigh) |
| Model | Random forest, leave-one-subject-out, 5 seeds |
| Evaluation | Macro-F1 per person over 8 activities (drinking left out: little data) |
| Group comparison | Median gaps with bootstrap CIs, Mann-Whitney U, rank-biserial r, equivalence ±0.03, power; mixed model for height; balanced training |

Modules, main metric, single scripts and output files: [docs/usage.md](docs/usage.md).
Raw data, exclusions, known data issues and metadata files: [docs/data.md](docs/data.md).
The analysis uses the course dataset as frozen on 18 Dec 2026; a later course version (30 Dec 2026) was not used (see docs/decisions.md).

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
git -C human_activity_recognition_zdd2026 checkout 2684eee   # version used for all results
cd wearable-har-fairness
uv sync              # creates .venv with Python 3.12 and all dependencies
uv run pytest        # quick check
```

The Python version is pinned in `.python-version` (3.12.16).

On OneDrive or another synced folder, set `UV_LINK_MODE=copy` if uv warns
about hardlinks. How our code uses the course repo: [docs/data.md](docs/data.md#how-the-course-repo-is-used).

## How to reproduce

You need the setup above, the raw recordings in the course repo's `data/raw/`, and
`participants.csv` and `sessions.csv` in `data/metadata/` (all described in
[docs/data.md](docs/data.md)). Then one command runs all analyses:

```bash
uv run python scripts/run_all.py
```

It first checks the course repo commit and the data (27 recordings, 24 persons,
10 women / 14 men) and moves old results to `results/archive/<timestamp>/`. The
final run took about 3 h 20 min. The numbers are collected in
`results/real/final_summary.md`; all outputs are also packed into
`results/final_results_<date>.zip`, and the console output goes to
`results/run_all_<timestamp>.log`.

If a step fails, the script prints how to resume, e.g. `--from-step 7`.
`--only-step 5` runs a single step on the existing results; the steps are listed
at the top of the script.

Two checks were added after the final run and are started separately. Both use the
outputs in `results/real/` or the raw data and train nothing:

```bash
uv run python scripts/influence_analysis.py   # group gaps without each person
uv run python scripts/check_p24_stairs.py     # raw stair signals of P24
```

All reported numbers come from one machine. On another platform, single values can
differ slightly (median and minimum by up to 0.003 in our comparison of macOS and
Windows).

## Project structure

```text
config.yaml                 # paths and parameters
src/har_fairness/           # config, load_data, windowing, features, models, train_eval, fairness, balanced, power, plots
scripts/run_all.py          # final run: all analyses in a fixed order
scripts/run_pipeline.py     # loading, windowing, main LOSO run
scripts/analyze_by_group.py # group comparison by sex or activity level
scripts/analyze_by_sex.py   # same as analyze_by_group.py --group sex
scripts/analyze_confounders.py     # height as confounder (sub-question 2)
scripts/predict_attributes.py      # predict sex and activity level from sensor data
scripts/influence_analysis.py      # group gaps without each person in turn
scripts/check_p24_stairs.py        # raw-data check of P24's stair segments
scripts/check_drinking_overlap.py  # drinking/sitting label overlap
scripts/compare_right_wrist.py     # 3 vs 4 joints on the persons with right_wrist
scripts/compare_models.py   # accuracy and group gaps of five models
scripts/compare_balancing.py  # group gaps before and after balanced training
notebooks/                  # exploration
tests/                      # pytest
docs/decisions.md           # decision log: what we decided, when and why
docs/data.md                # raw data, exclusions, known data issues, metadata files
docs/usage.md               # main metric, single scripts, options, output files
data/metadata/              # participants.csv, sessions.csv (local only) + fake examples
results/                    # generated outputs (not committed)
```

## Limitations

Full text: [docs/data.md](docs/data.md#limitations-in-detail).

- **Excluded activities:** throw/catch ball, shaking hands and open door (1–3 s) give
  almost no clean 2 s windows, so the model does not cover short gestures.
- **No right-wrist sensor:** three of four joints, which mainly affects `drinking`; with
  it, macro-F1 of 22 persons is 0.932 instead of 0.926 and no gap is detectable.
- **Groups too small to show equivalence:** only gaps from about 0.055 (sex) or 0.065
  (activity level) are detected with 80 % power; about 70 persons per group are needed.
- **Overlapping factors:** 8 of the 10 active persons are men and 8 of the 10 were
  recorded only in SC01, so sex, activity level and scenario cannot be separated cleanly.
- **Influence of single persons:** no single person makes a gap detectable, but without
  P24 (lowest macro-F1, 0.711) the mean gaps fall to +0.008 (sex) and +0.004 (activity).
- **Two kinds of spread:** the SD across persons (0.062) is much larger than the SD
  across seeds (mean 0.008), so gaps are compared against the spread across persons.
- **P06 has fewer windows:** 171 after the 650 s cut (only P24 has fewer).
- **drinking vs sitting:** 31 % of drinking windows are predicted as sitting and 18 % of
  sitting windows as drinking; this is not caused by overlapping labels.

## Authors

Meriem Bouazza and Vipusiny Vijayakumar, Digital Health Technical Project (Prof. Huber),
Hochschule Düsseldorf, winter term 2026/27. The dataset was recorded by the DAISY course
group (shared course repository).

AI tools (Claude) were used to assist with code, figure styling and poster layout. All analysis decisions, results and interpretations were checked by the authors.
