"""Classifiers for the model comparison (#28, docs/decisions.md 2026-12-11).

Every model gets the same window features and its own StandardScaler, which is fitted on the
training persons of each fold only. scikit-learn defaults otherwise, with
``class_weight="balanced"`` where the model supports it (all except kNN).
"""

from collections.abc import Callable
from dataclasses import dataclass

from sklearn.base import ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Not a tuning parameter: the default of 100 iterations may stop before the solver converges.
LOGREG_MAX_ITER = 5000


@dataclass(frozen=True)
class ModelSpec:
    """One model: display name, factory ``(seed, n_estimators) -> classifier`` and whether it runs once per seed."""

    label: str
    build: Callable[[int, int], ClassifierMixin]
    uses_seeds: bool

    def pipeline(self, seed: int, n_estimators: int) -> Pipeline:
        """New, unfitted StandardScaler + classifier."""
        return make_pipeline(StandardScaler(), self.build(seed, n_estimators))


MODELS: dict[str, ModelSpec] = {
    "random_forest": ModelSpec(
        "Random forest (main)",
        lambda seed, n: RandomForestClassifier(n_estimators=n, random_state=seed, n_jobs=-1, class_weight="balanced"),
        uses_seeds=True,
    ),
    "logistic_regression": ModelSpec(
        "Logistic regression",
        lambda seed, n: LogisticRegression(max_iter=LOGREG_MAX_ITER, class_weight="balanced"),
        uses_seeds=False,
    ),
    "svm_rbf": ModelSpec("SVM (RBF)", lambda seed, n: SVC(kernel="rbf", class_weight="balanced"), uses_seeds=False),
    "knn": ModelSpec("kNN (k = 5)", lambda seed, n: KNeighborsClassifier(n_neighbors=5), uses_seeds=False),
    "hist_gradient_boosting": ModelSpec(
        "HistGradientBoosting",
        # Deterministic here: with at most 10,000 training windows scikit-learn neither stops early
        # nor subsamples for binning, so every seed gives the same result (checked with 5 seeds).
        lambda seed, n: HistGradientBoostingClassifier(random_state=seed, class_weight="balanced"),
        uses_seeds=False,
    ),
}
REFERENCE_MODEL = "random_forest"
