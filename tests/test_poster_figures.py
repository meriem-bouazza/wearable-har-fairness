"""Test for the poster figures (#46): the script runs on a small synthetic result set."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_poster_figures as mpf  # noqa: E402

N_FEMALE, N_MALE = 3, 5


def _summary(first: str, second: str, n_first: int, n_second: int, gap: float) -> pd.DataFrame:
    return pd.DataFrame({"row": [first, second, f"{second}_minus_{first}"], "n": [n_first, n_second, np.nan],
                         "median_diff": [np.nan, np.nan, gap], "median_diff_ci_low": [np.nan, np.nan, gap - 0.04],
                         "median_diff_ci_high": [np.nan, np.nan, gap + 0.05]})


def _write_results(root: Path) -> None:
    real, four = root / "real", root / "real" / "four_joints"
    for folder in (real, four, root / "balancing", root / "model_comparison"):
        folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    n = N_FEMALE + N_MALE
    pd.DataFrame({"participant_id": [f"P{i:02d}" for i in range(n)], "macro_f1": rng.uniform(0.8, 0.98, n),
                  "sex": ["female"] * N_FEMALE + ["male"] * N_MALE,
                  "activity_level": ["active", "less_active"] * (n // 2)}).to_csv(real / "per_person_f1.csv", index=False)
    for prefix, first, second, n_first, n_second in (("sex", "female", "male", N_FEMALE, N_MALE),
                                                     ("activity5", "less_active", "active", n // 2, n // 2)):
        for folder, name, k in ((real, f"{prefix}_summary.csv", 0), (real, f"hard_{prefix}_summary.csv", 0),
                                (four, f"{prefix}_summary.csv", 1)):
            _summary(first, second, n_first - k, n_second, 0.01).to_csv(folder / name, index=False)
        pd.DataFrame({"subset": ["all_persons", "without_thigh_slipped"], f"n_{first}": [n_first, n_first - 1],
                      f"n_{second}": [n_second, n_second - 1], f"median_diff_{second}_minus_{first}": [0.01, 0.02],
                      "median_diff_ci_low": [-0.03, -0.04], "median_diff_ci_high": [0.05, 0.06]}
                     ).to_csv(real / f"{prefix}_sensitivity.csv", index=False)
        delta = np.arange(0, 0.2, 0.01)
        pd.DataFrame({"delta": delta, "power": np.clip(delta * 12, 0, 1)}).to_csv(real / f"{prefix}_power_curve.csv",
                                                                                index=False)
        pd.DataFrame({"section": ["minimal_detectable_effect"], "quantity": ["delta_f1"], "value": [0.06]}
                     ).to_csv(real / f"{prefix}_equivalence_power.csv", index=False)
        grid = np.arange(10, 110, 10)
        pd.DataFrame({"n_per_group": grid, "power_both": grid / 100}).to_csv(real / f"{prefix}_equivalence_n_grid.csv",
                                                                         index=False)
    rows = []
    for grouping, n_first, n_second in (("sex", N_MALE, N_FEMALE), ("activity_level", n // 2, n // 2)):
        for training in ("unbalanced", "windows", "participants"):
            rows.append({"grouping": grouping, "training": training, "gap": 0.0, "gap_ci_low": -0.03,
                         "gap_ci_high": 0.04, "n_first": n_first, "n_second": n_second})
    pd.DataFrame(rows).to_csv(root / "balancing" / "balancing_comparison.csv", index=False)
    models = pd.DataFrame({"model": ["random_forest", "knn", "svm_rbf"],
                           "label": ["Random forest (main)", "kNN (k = 5)", "SVM (RBF)"], "n_persons": [n, n, n]})
    for col in ("gap_sex", "gap_activity"):
        models[col], models[f"{col}_ci_low"], models[f"{col}_ci_high"] = [0.01, -0.02, 0.03], -0.03, 0.05
    models.to_csv(root / "model_comparison" / "model_comparison.csv", index=False)
    pd.DataFrame({"target": ["sex", "sex"], "model": ["rf_perm_trees", "height_logreg"],
                  "balanced_accuracy": [0.6, 0.85], "p_balanced_accuracy": [0.2, 0.01]}
                 ).to_csv(real / "attr_metrics.csv", index=False)
    pd.DataFrame({"permutation": range(50), "balanced_accuracy": rng.uniform(0.2, 0.8, 50), "target": "sex",
                  "scope": "all"}).to_csv(real / "attr_permutation_null.csv", index=False)
    pd.DataFrame({"model": ["mixed"], "sex_with_height": [0.02], "ci_low_with_height": [-0.05],
                  "ci_high_with_height": [0.09], "sex_without_height": [0.01], "ci_low_without_height": [-0.04],
                  "ci_high_without_height": [0.06]}).to_csv(real / "subq2_height_comparison.csv", index=False)
    pd.DataFrame({"term": ["male"], "boot_ci_low": [-0.03], "boot_ci_high": [0.12]}
                 ).to_csv(real / "subq2_bootstrap.csv", index=False)


def test_all_figures_and_captions_are_written(tmp_path: Path) -> None:
    _write_results(tmp_path)
    out = tmp_path / "poster"
    paths = mpf.run(tmp_path, out)

    for name in mpf.PRINT_WIDTH_MM:
        assert (out / f"{name}.png").stat().st_size > 0
        assert (out / f"{name}.svg").stat().st_size > 0
    captions = (out / "captions.md").read_text(encoding="utf-8")
    assert f"{N_FEMALE + N_MALE} persons ({N_FEMALE} women / {N_MALE} men" in captions
    assert set(mpf.CAPTIONS) == set(mpf.PRINT_WIDTH_MM)
    assert all(len(caption.split()) <= 20 for caption in mpf.CAPTIONS.values())
    sizes = (out / "figure_sizes.md").read_text(encoding="utf-8")
    for name, width in mpf.PRINT_WIDTH_MM.items():
        assert f"| {name}.png / .svg | {width} |" in sizes
    assert len(paths) == 2 * len(mpf.PRINT_WIDTH_MM) + 2


def test_forest_rows_label_n_and_keep_the_planned_order(tmp_path: Path) -> None:
    _write_results(tmp_path)
    rows = mpf.gap_rows(tmp_path, "sex")
    labels = [r["label"] for r in rows]
    assert labels[:4] == ["Main analysis", "Hard activities only", "Balanced by windows", "Balanced by participants"]
    assert len(rows) == 7 and labels[4] == "Other models (range)"
    assert rows[4]["low"] == -0.02 and rows[4]["high"] == 0.03 and rows[4]["n_models"] == 2
    assert labels[-2:] == ["Four joints (+ right wrist)", "Without slipped thigh sensors"]
    assert rows[-2]["n"] == N_FEMALE + N_MALE - 1 and rows[-1]["n"] == N_FEMALE + N_MALE - 2
