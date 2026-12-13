"""Tests for the model comparison (#28)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from har_fairness.fairness import bootstrap_mean, paired_gap_change
from har_fairness.models import MODELS
from har_fairness.train_eval import run_loso

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_models  # noqa: E402


def toy_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    y = np.tile(np.repeat(["sitting", "walking"], 20), 4).astype(object)
    X = rng.normal(0, 0.3, (len(y), 3)) + (y == "walking")[:, None] * 3
    return X, y, np.repeat(["P01", "P02", "P03", "P04"], 40)


def test_model_list_matches_the_decision() -> None:
    assert list(MODELS) == ["random_forest", "logistic_regression", "svm_rbf", "knn", "hist_gradient_boosting"]
    assert {n for n, m in MODELS.items() if m.uses_seeds} == {"random_forest", "hist_gradient_boosting"}
    for name, spec in MODELS.items():
        params = spec.pipeline(0, 10)[-1].get_params()
        assert params.get("class_weight") == (None if name == "knn" else "balanced")


@pytest.mark.parametrize("name", list(MODELS))
def test_every_model_runs_in_loso(name: str) -> None:
    X, y, groups = toy_data()
    persons, _, predictions = run_loso(X, y, groups, model_fn=lambda: MODELS[name].pipeline(0, 10))
    assert len(persons) == 4
    assert np.mean(predictions == y) > 0.95


def test_scaler_is_fitted_on_the_training_persons_only() -> None:
    X, y, groups = toy_data()
    X[groups == "P04"] += 1000  # a leak would move the training mean
    fitted = []

    def model_fn():
        fitted.append(MODELS["knn"].pipeline(0, 10))
        return fitted[-1]

    run_loso(X, y, groups, model_fn=model_fn)
    np.testing.assert_allclose(fitted[3][0].mean_, X[groups != "P04"].mean(axis=0))


def test_bootstrap_mean_contains_the_mean() -> None:
    v = np.random.default_rng(1).normal(0.9, 0.05, 20)
    low, high = bootstrap_mean(v, n_boot=2000)
    assert low < v.mean() < high


def test_paired_gap_change_is_exact_for_a_constant_shift() -> None:
    rng = np.random.default_rng(2)
    a, b = rng.normal(0.9, 0.05, 11), rng.normal(0.9, 0.05, 9)
    change = paired_gap_change(a + 0.02, b - 0.01, a, b, n_boot=500)
    # Same persons in both models: a constant shift per group has no bootstrap spread.
    assert [change[k] for k in ("gap_change", "ci_low", "ci_high")] == pytest.approx([0.03] * 3)


def test_compare_to_reference_pairs_by_person() -> None:
    ref = pd.DataFrame({"participant_id": ["P01", "P02", "P03", "P04"], "macro_f1": [0.8, 0.9, 0.7, 0.95],
                        "sex": ["male", "female"] * 2, "activity_level": ["active", "active", "less_active", "less_active"]})
    new = ref.assign(macro_f1=ref["macro_f1"] + 0.01).iloc[::-1]  # other row order
    row = compare_models.compare_to_reference({"random_forest": ref, "knn": new}).iloc[0]
    assert row["macro_f1_diff"] == pytest.approx(0.01)
    assert row["macro_f1_diff_ci_low"] == pytest.approx(0.01)
    assert row["gap_sex_change"] == pytest.approx(0)
